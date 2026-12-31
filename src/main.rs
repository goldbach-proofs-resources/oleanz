use clap::{Parser, Subcommand, ValueEnum};
use oleanz::{
    compress_segments, compress_segments_to_writer, decompress_segments,
    decompress_segments_to_writers, hex_bytes, inspect, inspect_header, inspect_pack,
    pack_modules_to_writer, unpack_modules, verify_with_opts, ArchiveMode, Backend,
    CompressOptions, DecompressOptions, Error, PackModuleInput, PackOptions, Result, SegmentInput,
    SegmentKind, TransformMode, DEFAULT_BUCKET_SIZE, DEFAULT_MAX_EXPANDED_BYTES, PACK_MAGIC,
    STREAM_NAMES,
};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Parser)]
#[command(
    name = "oleanz",
    version,
    about = "Bit-exact lossless compressor for Lean 4 .olean artifacts"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliMode {
    /// v0.4.0 default: canonical Pre-Order DFS + SPINE(k) + ptr_app_fn pred + binary range coder + Pcodec/bitSplit MPZ.
    S13,
    /// v0.3.0 compatible: fixed 1B MRU + curried spine predictor + varint-split + selective Gray MPZ.
    S12,
    /// v0.1/v0.2 compatible: role-split + 2-tier hot-4096 + per-role MRU-64.
    S11,
    /// v0.1/v0.2 compatible: role-split + 2-tier hot-4096 + absolute shared_id (no MRU, simpler).
    S4,
}

impl From<CliMode> for TransformMode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::S13 => TransformMode::S13,
            CliMode::S12 => TransformMode::S12,
            CliMode::S11 => TransformMode::S11,
            CliMode::S4 => TransformMode::S4,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliBackend {
    Zstd,
    Xz,
    None,
}

impl From<CliBackend> for Backend {
    fn from(b: CliBackend) -> Self {
        match b {
            CliBackend::Zstd => Backend::Zstd,
            CliBackend::Xz => Backend::Xz,
            CliBackend::None => Backend::None,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Compress one .olean (auto-bundling .server/.private when present), explicit files, or a directory.
    #[command(alias = "c")]
    Compress {
        /// Input file(s) or a single directory (with -r / auto-detected).
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Output archive file (or output directory when compressing a directory).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Do not auto-bundle sibling .olean.server and .olean.private files.
        #[arg(long)]
        single: bool,
        /// Read-only parent .olean context file(s) (must be supplied again on decompress).
        #[arg(long = "ref")]
        refs: Vec<PathBuf>,
        /// Transform mode.
        #[arg(long, value_enum, default_value_t = CliMode::S13)]
        mode: CliMode,
        /// Shorthand for --mode s4 (no MRU).
        #[arg(long)]
        fast: bool,
        /// Entropy/LZ backend.
        #[arg(long, value_enum, default_value_t = CliBackend::Zstd)]
        backend: CliBackend,
        /// Backend compression level (default: 4 for zstd, 6 for xz).
        #[arg(short, long)]
        level: Option<i32>,
        /// Overwrite existing output files.
        #[arg(short, long)]
        force: bool,
        /// Worker threads (single-file intra-file parallelism or directory batch workers).
        #[arg(short = 'j', long)]
        threads: Option<usize>,
        /// Suppress summary output.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Decompress an .oleanz archive (or directory of .oleanz archives) with SHA-256 verification.
    #[command(alias = "d")]
    Decompress {
        /// Input .oleanz file or directory.
        input: PathBuf,
        /// Output path: for a 3-part bundle, either the primary `Foo.olean` path or an existing directory.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Read-only parent .olean context file(s) required by archives created with --ref.
        #[arg(long = "ref")]
        refs: Vec<PathBuf>,
        /// Maximum expanded bytes allowed per archive (default: 16 GiB).
        #[arg(long, default_value_t = DEFAULT_MAX_EXPANDED_BYTES)]
        max_size: u64,
        /// Skip SHA-256 verification after decoding (not recommended).
        #[arg(long)]
        no_verify: bool,
        /// Overwrite existing output files.
        #[arg(short, long)]
        force: bool,
        /// Worker threads (single-file intra-file parallelism or directory batch workers).
        #[arg(short = 'j', long)]
        threads: Option<usize>,
        /// Suppress summary output.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Verify archive integrity by checking every segment's SHA-256.
    #[command(alias = "v")]
    Verify {
        /// Input .oleanz or .olnzpack file(s).
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Read-only parent .olean context file(s) for single-archive --ref verification.
        #[arg(long = "ref")]
        refs: Vec<PathBuf>,
        /// Maximum expanded bytes allowed per archive.
        #[arg(long, default_value_t = DEFAULT_MAX_EXPANDED_BYTES)]
        max_size: u64,
        /// Worker threads for intra-file parallel verification.
        #[arg(short = 'j', long)]
        threads: Option<usize>,
    },

    /// Print header metadata, segment SHA-256s, and per-stream compression breakdown.
    #[command(alias = "i")]
    Info {
        /// Input .oleanz file.
        input: PathBuf,
    },

    /// Benchmark oleanz (with full bit-exact round-trip verification) on a file or directory.
    #[command(alias = "b")]
    Bench {
        /// Input .olean file (auto-bundled) or directory containing .olean modules.
        input: PathBuf,
        /// Do not auto-bundle sibling .server/.private.
        #[arg(long)]
        single: bool,
        /// Read-only parent context file(s) (single-file mode only).
        #[arg(long = "ref")]
        refs: Vec<PathBuf>,
        /// Transform mode.
        #[arg(long, value_enum, default_value_t = CliMode::S13)]
        mode: CliMode,
        /// Shorthand for --mode s4.
        #[arg(long)]
        fast: bool,
        /// Backend.
        #[arg(long, value_enum, default_value_t = CliBackend::Zstd)]
        backend: CliBackend,
        /// Backend level (default: 4 for zstd, 6 for xz).
        #[arg(short, long)]
        level: Option<i32>,
        /// Also benchmark raw zstd -4 baseline for comparison.
        #[arg(long)]
        compare_raw_zstd: bool,
        /// Skip SHA-256 verification inside decompress timing (byte-equality is still checked outside timer).
        #[arg(long)]
        no_verify: bool,
        /// Worker threads for directory benchmark.
        #[arg(short = 'j', long)]
        threads: Option<usize>,
    },

    /// Pack a directory of .olean modules into a columnar stream-transposed .olnzpack archive.
    #[command(alias = "p")]
    Pack {
        /// Input directory containing .olean modules.
        input: PathBuf,
        /// Output .olnzpack archive file.
        #[arg(short, long)]
        output: PathBuf,
        /// Do not auto-bundle sibling .olean.server and .olean.private files.
        #[arg(long)]
        single: bool,
        /// Transform mode (s13 or s12).
        #[arg(long, value_enum, default_value_t = CliMode::S13)]
        mode: CliMode,
        /// Entropy/LZ backend.
        #[arg(long, value_enum, default_value_t = CliBackend::Zstd)]
        backend: CliBackend,
        /// Backend compression level (default: 9 for zstd, 6 for xz).
        #[arg(short, long)]
        level: Option<i32>,
        /// Modules per independently-extractable columnar bucket.
        #[arg(long, default_value_t = DEFAULT_BUCKET_SIZE)]
        bucket_size: usize,
        /// Overwrite existing output file.
        #[arg(short, long)]
        force: bool,
        /// Worker threads.
        #[arg(short = 'j', long)]
        threads: Option<usize>,
        /// Suppress summary output.
        #[arg(short, long)]
        quiet: bool,
    },

    /// Unpack a columnar .olnzpack archive (optionally filtered by module path prefix).
    #[command(alias = "u")]
    Unpack {
        /// Input .olnzpack archive file.
        input: PathBuf,
        /// Output root directory.
        #[arg(short, long)]
        output: PathBuf,
        /// Extract only modules whose relative path starts with this prefix (e.g. `Mathlib/Algebra/Group/`).
        #[arg(long)]
        filter: Option<String>,
        /// Maximum expanded bytes allowed (default: 16 GiB).
        #[arg(long, default_value_t = DEFAULT_MAX_EXPANDED_BYTES)]
        max_size: u64,
        /// Skip SHA-256 verification after decoding (not recommended).
        #[arg(long)]
        no_verify: bool,
        /// Overwrite existing output files.
        #[arg(short, long)]
        force: bool,
        /// Worker threads.
        #[arg(short = 'j', long)]
        threads: Option<usize>,
        /// Suppress summary output.
        #[arg(short, long)]
        quiet: bool,
    },
}

fn default_threads(req: Option<usize>) -> usize {
    req.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
    })
    .max(1)
}

fn single_file_threads(req: Option<usize>) -> usize {
    req.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8)
    })
    .max(1)
}

/// Zero-copy read-only file buffer: uses `mmap(PROT_READ, MAP_PRIVATE)` + `MADV_SEQUENTIAL`
/// on Unix for regular files >= 1 MiB to eliminate heap copies, falling back cleanly to
/// `fs::read` for small files, non-regular files, or non-Unix platforms.
enum InputBuf {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mmap {
        ptr: *mut libc::c_void,
        len: usize,
    },
}

// Read-only immutable byte backing is safe to share/send across worker threads.
unsafe impl Send for InputBuf {}
unsafe impl Sync for InputBuf {}

impl InputBuf {
    fn open(path: &Path) -> Result<Self> {
        #[cfg(unix)]
        {
            const MMAP_MIN_BYTES: u64 = 1024 * 1024;
            if let Ok(file) = File::open(path) {
                if let Ok(meta) = file.metadata() {
                    if meta.is_file() && meta.len() >= MMAP_MIN_BYTES {
                        if let Ok(len) = usize::try_from(meta.len()) {
                            use std::os::unix::io::AsRawFd;
                            let ptr = unsafe {
                                libc::mmap(
                                    std::ptr::null_mut(),
                                    len,
                                    libc::PROT_READ,
                                    libc::MAP_PRIVATE,
                                    file.as_raw_fd(),
                                    0,
                                )
                            };
                            if ptr != libc::MAP_FAILED {
                                unsafe {
                                    let _ = libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
                                }
                                return Ok(InputBuf::Mmap { ptr, len });
                            }
                        }
                    }
                }
            }
        }
        let data = fs::read(path).map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            ))
        })?;
        Ok(InputBuf::Owned(data))
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        self
    }
}

impl Deref for InputBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            InputBuf::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            InputBuf::Mmap { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr as *const u8, *len)
            },
        }
    }
}

#[cfg(unix)]
impl Drop for InputBuf {
    fn drop(&mut self) {
        if let InputBuf::Mmap { ptr, len } = *self {
            unsafe {
                let _ = libc::munmap(ptr, len);
            }
        }
    }
}

fn read_files(paths: &[PathBuf]) -> Result<Vec<InputBuf>> {
    paths.iter().map(|p| InputBuf::open(p)).collect()
}

fn discover_input_group(inputs: &[PathBuf], single: bool) -> Result<Vec<PathBuf>> {
    if inputs.len() > 1 || single {
        return Ok(inputs.to_vec());
    }
    let p = &inputs[0];
    let s = p.to_string_lossy();
    if s.ends_with(".olean") {
        let srv = PathBuf::from(format!("{s}.server"));
        let prv = PathBuf::from(format!("{s}.private"));
        let mut group = vec![p.clone()];
        if srv.is_file() {
            group.push(srv);
        }
        if prv.is_file() {
            group.push(prv);
        }
        Ok(group)
    } else {
        Ok(vec![p.clone()])
    }
}

fn write_atomic_with<T, F>(path: &Path, force: bool, f: F) -> Result<T>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<T>,
{
    if !force && path.exists() {
        return Err(Error::InvalidArgument(format!(
            "output already exists (pass --force to overwrite): {}",
            path.display()
        )));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("oleanz");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp = parent.join(format!(".{fname}.tmp.{pid}.{nanos}"));
    let res = (|| -> Result<T> {
        let file = File::create(&tmp)?;
        let mut bw = BufWriter::with_capacity(256 * 1024, file);
        let val = f(&mut bw)?;
        bw.flush()?;
        drop(bw);
        fs::rename(&tmp, path)?;
        Ok(val)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

fn decompress_archive_to_targets_atomic(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
    targets: &[PathBuf],
    force: bool,
) -> Result<u64> {
    if !force {
        for t in targets {
            if t.exists() {
                return Err(Error::InvalidArgument(format!(
                    "output already exists (pass --force to overwrite): {}",
                    t.display()
                )));
            }
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let mut tmps: Vec<PathBuf> = Vec::with_capacity(targets.len());
    let mut writers: Vec<BufWriter<File>> = Vec::with_capacity(targets.len());
    let res = (|| -> Result<u64> {
        for (idx, t) in targets.iter().enumerate() {
            if let Some(parent) = t.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let parent = t
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let fname = t
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("oleanz");
            let tmp = parent.join(format!(".{fname}.tmp.{pid}.{nanos}.{idx}"));
            let file = File::create(&tmp)?;
            tmps.push(tmp);
            writers.push(BufWriter::with_capacity(256 * 1024, file));
        }
        let segs = decompress_segments_to_writers(archive, refs, opts, writers)?;
        let exp: u64 = segs.iter().map(|s| s.orig_len).sum();
        // Rename companions (.private/.server) before primary .olean for atomic visibility.
        for (tmp, target) in tmps.iter().zip(targets.iter()).rev() {
            fs::rename(tmp, target)?;
        }
        Ok(exp)
    })();
    if res.is_err() {
        for tmp in &tmps {
            let _ = fs::remove_file(tmp);
        }
    }
    res
}

fn default_compress_output(first: &Path) -> PathBuf {
    let s = first.to_string_lossy();
    PathBuf::from(format!("{s}z"))
}

fn strip_oleanz_stem(name: &str) -> &str {
    if let Some(st) = name.strip_suffix(".oleanz") {
        st
    } else if let Some(st) = name.strip_suffix(".olean.serverz") {
        st
    } else if let Some(st) = name.strip_suffix(".olean.privatez") {
        st
    } else if let Some(st) = name.strip_suffix(".olean.private.oleanz") {
        st
    } else if let Some(st) = name.strip_suffix(".olean.server.oleanz") {
        st
    } else {
        name.strip_suffix(".z").unwrap_or(name)
    }
}

fn resolve_decompress_targets(
    input: &Path,
    output: Option<&Path>,
    kinds: &[SegmentKind],
) -> Result<Vec<PathBuf>> {
    if kinds.len() == 1 {
        let target = if let Some(out) = output {
            if out.is_dir() {
                let fname = input
                    .file_name()
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| Error::InvalidArgument("invalid input filename".into()))?;
                out.join(format!("{}{}", strip_oleanz_stem(fname), kinds[0].suffix()))
            } else {
                out.to_path_buf()
            }
        } else {
            let parent = input.parent().unwrap_or_else(|| Path::new(""));
            let fname = input
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::InvalidArgument("invalid input filename".into()))?;
            parent.join(format!("{}{}", strip_oleanz_stem(fname), kinds[0].suffix()))
        };
        return Ok(vec![target]);
    }

    // Multi-segment bundle (e.g. .olean + .olean.server + .olean.private).
    let base_stem_path = if let Some(out) = output {
        if out.is_dir() {
            let fname = input
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| Error::InvalidArgument("invalid input filename".into()))?;
            out.join(strip_oleanz_stem(fname))
        } else {
            let s = out.to_string_lossy();
            let trimmed = s.strip_suffix(".olean").unwrap_or(&s);
            PathBuf::from(trimmed)
        }
    } else {
        let parent = input.parent().unwrap_or_else(|| Path::new(""));
        let fname = input
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| Error::InvalidArgument("invalid input filename".into()))?;
        parent.join(strip_oleanz_stem(fname))
    };

    let base_str = base_stem_path.to_string_lossy();
    let mut targets = Vec::with_capacity(kinds.len());
    for (i, &k) in kinds.iter().enumerate() {
        let cand = match k {
            SegmentKind::Olean => PathBuf::from(format!("{base_str}.olean")),
            SegmentKind::Server => PathBuf::from(format!("{base_str}.olean.server")),
            SegmentKind::Private => PathBuf::from(format!("{base_str}.olean.private")),
            SegmentKind::Other => PathBuf::from(format!("{base_str}.part{i}.bin")),
        };
        if targets.contains(&cand) {
            targets.push(PathBuf::from(format!("{base_str}.part{i}{}", k.suffix())));
        } else {
            targets.push(cand);
        }
    }
    Ok(targets)
}

fn collect_olean_modules(root: &Path, single: bool) -> Result<Vec<(String, PathBuf, Vec<PathBuf>)>> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d)? {
            let p = entry?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                let s = p.to_string_lossy();
                if single {
                    if s.ends_with(".olean")
                        || s.ends_with(".olean.server")
                        || s.ends_with(".olean.private")
                    {
                        files.push(p);
                    }
                } else if s.ends_with(".olean") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    let mut out = Vec::with_capacity(files.len());
    for p in files {
        let rel = p.strip_prefix(root).unwrap_or(&p).to_path_buf();
        let pkg = rel
            .components()
            .next()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .unwrap_or_else(|| "other".into());
        let group = discover_input_group(&[p], single)?;
        out.push((pkg, rel, group));
    }
    Ok(out)
}

fn collect_archives(root: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d)? {
            let p = entry?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                let s = p.to_string_lossy();
                if s.ends_with(".oleanz") || s.ends_with(".serverz") || s.ends_with(".privatez") {
                    let rel = p.strip_prefix(root).unwrap_or(&p).to_path_buf();
                    out.push((rel, p));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

fn fmt_mib(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.cmd {
        Cmd::Compress {
            inputs,
            output,
            single,
            refs,
            mode,
            fast,
            backend,
            level,
            force,
            threads,
            quiet,
        } => {
            let backend: Backend = backend.into();
            let base_opts = CompressOptions {
                mode: if fast { TransformMode::S4 } else { mode.into() },
                backend,
                level: level.unwrap_or_else(|| backend.default_level()),
                threads: 1,
            };

            if inputs.len() == 1 && inputs[0].is_dir() {
                if !refs.is_empty() {
                    return Err(Error::InvalidArgument(
                        "--ref cannot be used in directory batch mode".into(),
                    ));
                }
                let root = &inputs[0];
                let out_root = output.ok_or_else(|| {
                    Error::InvalidArgument(
                        "--output <dir> is required when compressing a directory".into(),
                    )
                })?;
                let modules = collect_olean_modules(root, single)?;
                let nt = default_threads(threads);
                let idx = AtomicUsize::new(0);
                let totals = Mutex::new((0u64, 0u64, 0usize, 0usize));
                let first_err: Mutex<Option<Error>> = Mutex::new(None);
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        sc.spawn(|| loop {
                            if first_err.lock().unwrap().is_some() {
                                break;
                            }
                            let i = idx.fetch_add(1, Ordering::Relaxed);
                            if i >= modules.len() {
                                break;
                            }
                            let (_, rel, group) = &modules[i];
                            let res = (|| -> Result<(u64, u64, usize)> {
                                let bufs = read_files(group)?;
                                let segs: Vec<SegmentInput<'_>> = group
                                    .iter()
                                    .zip(bufs.iter())
                                    .map(|(p, b)| SegmentInput {
                                        kind: SegmentKind::from_filename(&p.to_string_lossy()),
                                        data: b.as_slice(),
                                    })
                                    .collect();
                                let raw_sz: u64 = bufs.iter().map(|b| b.len() as u64).sum();
                                let dst = out_root.join(format!("{}z", rel.to_string_lossy()));
                                let (arch_len, _, _) = write_atomic_with(&dst, force, |bw| {
                                    compress_segments_to_writer(&segs, &[], base_opts, bw)
                                })?;
                                Ok((raw_sz, arch_len, group.len()))
                            })();
                            match res {
                                Ok((r, c, nf)) => {
                                    let mut g = totals.lock().unwrap();
                                    g.0 += r;
                                    g.1 += c;
                                    g.2 += 1;
                                    g.3 += nf;
                                }
                                Err(e) => {
                                    let mut fe = first_err.lock().unwrap();
                                    if fe.is_none() {
                                        *fe = Some(e);
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });
                if let Some(e) = first_err.into_inner().unwrap() {
                    return Err(e);
                }
                let (raw_sz, comp_sz, nm, nf) = totals.into_inner().unwrap();
                if !quiet {
                    let ratio = if comp_sz > 0 {
                        raw_sz as f64 / comp_sz as f64
                    } else {
                        1.0
                    };
                    println!(
                        "Compressed {nm} archive(s) ({nf} files): {} -> {} ({ratio:.2}x) in {:.2}s ({nt} threads)",
                        fmt_mib(raw_sz),
                        fmt_mib(comp_sz),
                        t0.elapsed().as_secs_f64()
                    );
                }
                return Ok(());
            }

            let opts = CompressOptions {
                threads: single_file_threads(threads),
                ..base_opts
            };
            let group = discover_input_group(&inputs, single)?;
            let out_path = output.unwrap_or_else(|| default_compress_output(&group[0]));
            let t0 = Instant::now();
            let bufs = read_files(&group)?;
            let ref_bufs = read_files(&refs)?;
            let ref_slices: Vec<&[u8]> = ref_bufs.iter().map(|b| b.as_slice()).collect();
            let segs: Vec<SegmentInput<'_>> = group
                .iter()
                .zip(bufs.iter())
                .map(|(p, b)| SegmentInput {
                    kind: SegmentKind::from_filename(&p.to_string_lossy()),
                    data: b.as_slice(),
                })
                .collect();
            let raw_sz: u64 = bufs.iter().map(|b| b.len() as u64).sum();
            let (arch_len, used_mode, used_backend) = write_atomic_with(&out_path, force, |bw| {
                compress_segments_to_writer(&segs, &ref_slices, opts, bw)
            })?;
            if !quiet {
                let ratio = raw_sz as f64 / arch_len as f64;
                println!(
                    "{} ({} seg{}) -> {} [{} {}:{}]: {} -> {} ({ratio:.2}x) in {:.1} ms",
                    group[0].display(),
                    group.len(),
                    if group.len() == 1 { "" } else { "s" },
                    out_path.display(),
                    used_mode.name(),
                    used_backend.name(),
                    opts.level,
                    fmt_mib(raw_sz),
                    fmt_mib(arch_len),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
        }

        Cmd::Decompress {
            input,
            output,
            refs,
            max_size,
            no_verify,
            force,
            threads,
            quiet,
        } => {
            let base_opts = DecompressOptions {
                max_expanded_bytes: max_size,
                verify_checksum: !no_verify,
                threads: 1,
            };
            if input.is_dir() {
                if !refs.is_empty() {
                    return Err(Error::InvalidArgument(
                        "--ref cannot be used in directory batch mode".into(),
                    ));
                }
                let out_root = output.ok_or_else(|| {
                    Error::InvalidArgument(
                        "--output <dir> is required when decompressing a directory".into(),
                    )
                })?;
                let archives = collect_archives(&input)?;
                let nt = default_threads(threads);
                let idx = AtomicUsize::new(0);
                let totals = Mutex::new((0u64, 0u64, 0usize));
                let first_err: Mutex<Option<Error>> = Mutex::new(None);
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        sc.spawn(|| loop {
                            if first_err.lock().unwrap().is_some() {
                                break;
                            }
                            let i = idx.fetch_add(1, Ordering::Relaxed);
                            if i >= archives.len() {
                                break;
                            }
                            let (rel, path) = &archives[i];
                            let res = (|| -> Result<(u64, u64, usize)> {
                                let raw = InputBuf::open(path)?;
                                let hdr = inspect_header(&raw, base_opts.max_expanded_bytes)?;
                                let kinds: Vec<SegmentKind> =
                                    hdr.segments.iter().map(|s| s.kind).collect();
                                let out_dir = out_root
                                    .join(rel.parent().unwrap_or_else(|| Path::new("")));
                                fs::create_dir_all(&out_dir)?;
                                let targets =
                                    resolve_decompress_targets(path, Some(&out_dir), &kinds)?;
                                let exp = decompress_archive_to_targets_atomic(
                                    &raw,
                                    &[],
                                    base_opts,
                                    &targets,
                                    force,
                                )?;
                                Ok((raw.len() as u64, exp, kinds.len()))
                            })();
                            match res {
                                Ok((c, r, nf)) => {
                                    let mut g = totals.lock().unwrap();
                                    g.0 += c;
                                    g.1 += r;
                                    g.2 += nf;
                                }
                                Err(e) => {
                                    let mut fe = first_err.lock().unwrap();
                                    if fe.is_none() {
                                        *fe = Some(e);
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });
                if let Some(e) = first_err.into_inner().unwrap() {
                    return Err(e);
                }
                let (comp_sz, exp_sz, nf) = totals.into_inner().unwrap();
                if !quiet {
                    println!(
                        "Decompressed {} archive(s) ({nf} files): {} -> {} in {:.2}s ({nt} threads)",
                        archives.len(),
                        fmt_mib(comp_sz),
                        fmt_mib(exp_sz),
                        t0.elapsed().as_secs_f64()
                    );
                }
                return Ok(());
            }

            let opts = DecompressOptions {
                threads: single_file_threads(threads),
                ..base_opts
            };
            let t0 = Instant::now();
            let raw = InputBuf::open(&input)?;
            let ref_bufs = read_files(&refs)?;
            let ref_slices: Vec<&[u8]> = ref_bufs.iter().map(|b| b.as_slice()).collect();
            let hdr = inspect_header(&raw, opts.max_expanded_bytes)?;
            let kinds: Vec<SegmentKind> = hdr.segments.iter().map(|s| s.kind).collect();
            let targets = resolve_decompress_targets(&input, output.as_deref(), &kinds)?;
            let exp =
                decompress_archive_to_targets_atomic(&raw, &ref_slices, opts, &targets, force)?;
            if !quiet {
                println!(
                    "{} -> {} ({} file{}): {} -> {} in {:.1} ms{}",
                    input.display(),
                    targets[0].display(),
                    targets.len(),
                    if targets.len() == 1 { "" } else { "s" },
                    fmt_mib(raw.len() as u64),
                    fmt_mib(exp),
                    t0.elapsed().as_secs_f64() * 1000.0,
                    if no_verify { " (unverified)" } else { " (sha256 ok)" }
                );
            }
        }

        Cmd::Verify {
            inputs,
            refs,
            max_size,
            threads,
        } => {
            if inputs.len() > 1 && !refs.is_empty() {
                return Err(Error::InvalidArgument(
                    "--ref is only supported when verifying a single archive".into(),
                ));
            }
            let st = single_file_threads(threads);
            let ref_bufs = read_files(&refs)?;
            let ref_slices: Vec<&[u8]> = ref_bufs.iter().map(|b| b.as_slice()).collect();
            for p in &inputs {
                let raw = InputBuf::open(p)?;
                if raw.len() >= 4 && &raw[..4] == PACK_MAGIC {
                    if !refs.is_empty() {
                        return Err(Error::InvalidArgument(
                            "--ref is not supported for .olnzpack archives".into(),
                        ));
                    }
                    // verify_pack uses the default limit. Honor the per-archive CLI limit here.
                    let (idx, _) = unpack_modules(&raw, None, true, max_size, st)?;
                    println!(
                        "OK {} [pack {} {}] {} bucket(s), {} mod(s), {} file(s), {} -> {}",
                        p.display(),
                        idx.mode.name(),
                        idx.backend.name(),
                        idx.buckets.len(),
                        idx.total_modules,
                        idx.total_files,
                        fmt_mib(idx.archive_bytes),
                        fmt_mib(idx.total_orig_bytes)
                    );
                    continue;
                }
                let info = verify_with_opts(
                    &raw,
                    &ref_slices,
                    DecompressOptions {
                        max_expanded_bytes: max_size,
                        verify_checksum: true,
                        threads: st,
                    },
                )?;
                println!(
                    "OK {} [{} {}] {} seg(s), {} -> {}",
                    p.display(),
                    info.mode.name(),
                    info.backend.name(),
                    info.segments.len(),
                    fmt_mib(info.archive_bytes),
                    fmt_mib(info.total_orig_bytes)
                );
            }
        }

        Cmd::Info { input } => {
            let raw = InputBuf::open(&input)?;
            if raw.len() >= 4 && &raw[..4] == PACK_MAGIC {
                let idx = inspect_pack(&raw)?;
                let ratio = if idx.archive_bytes > 0 {
                    idx.total_orig_bytes as f64 / idx.archive_bytes as f64
                } else {
                    1.0
                };
                println!("file:       {}", input.display());
                println!("format:     OLZP v{}", idx.version);
                println!("mode:       {}", idx.mode.name());
                println!("backend:    {}", idx.backend.name());
                println!("buckets:    {}", idx.buckets.len());
                println!(
                    "modules:    {} ({} files)",
                    idx.total_modules, idx.total_files
                );
                println!(
                    "size:       {} ({} B) -> {} ({} B), ratio {ratio:.2}x",
                    fmt_mib(idx.total_orig_bytes),
                    idx.total_orig_bytes,
                    fmt_mib(idx.archive_bytes),
                    idx.archive_bytes
                );
                return Ok(());
            }
            let info = inspect(&raw)?;
            let ratio = info.total_orig_bytes as f64 / info.archive_bytes as f64;
            println!("file:       {}", input.display());
            println!("format:     OLNZ v{}", info.version);
            println!("mode:       {}", info.mode.name());
            println!("backend:    {}", info.backend.name());
            println!("exceptions: {}", info.has_exceptions);
            if info.mpz_adaptive {
                println!(
                    "mpz_codec:  adaptive (chunked pco/bitsplit/bitplane/gray/sel-gray/zero-skip/raw)"
                );
            }
            println!(
                "size:       {} ({} B) -> {} ({} B), ratio {ratio:.2}x",
                fmt_mib(info.total_orig_bytes),
                info.total_orig_bytes,
                fmt_mib(info.archive_bytes),
                info.archive_bytes
            );
            if !info.refs.is_empty() {
                println!("refs ({}):", info.refs.len());
                for (i, r) in info.refs.iter().enumerate() {
                    println!("  [{i}] {:>12} B  sha256={}", r.orig_len, hex_bytes(&r.sha256));
                }
            }
            println!("segments ({}):", info.segments.len());
            for (i, s) in info.segments.iter().enumerate() {
                println!(
                    "  [{i}] {:7} {:>12} B  sha256={}",
                    s.kind.name(),
                    s.orig_len,
                    hex_bytes(&s.sha256)
                );
            }
            if info.mode != ArchiveMode::RawFallback {
                println!("streams:");
                for st in &info.streams {
                    if st.orig_len == 0 {
                        continue;
                    }
                    let pct = 100.0 * st.comp_len as f64 / info.archive_bytes as f64;
                    let name = STREAM_NAMES.get(st.index).copied().unwrap_or("?");
                    println!(
                        "  {:2} {:16} orig={:>10}  comp={:>9} ({:5.1}%){}",
                        st.index,
                        name,
                        st.orig_len,
                        st.comp_len,
                        pct,
                        if st.stored_raw { " [raw]" } else { "" }
                    );
                }
            }
        }

        Cmd::Bench {
            input,
            single,
            refs,
            mode,
            fast,
            backend,
            level,
            compare_raw_zstd,
            no_verify,
            threads,
        } => {
            let backend: Backend = backend.into();
            let base_opts = CompressOptions {
                mode: if fast { TransformMode::S4 } else { mode.into() },
                backend,
                level: level.unwrap_or_else(|| backend.default_level()),
                threads: 1,
            };
            if input.is_file() {
                let st = single_file_threads(threads);
                let opts = CompressOptions {
                    threads: st,
                    ..base_opts
                };
                let group = discover_input_group(&[input], single)?;
                let bufs = read_files(&group)?;
                let ref_bufs = read_files(&refs)?;
                let ref_slices: Vec<&[u8]> = ref_bufs.iter().map(|b| b.as_slice()).collect();
                let segs: Vec<SegmentInput<'_>> = group
                    .iter()
                    .zip(bufs.iter())
                    .map(|(p, b)| SegmentInput {
                        kind: SegmentKind::from_filename(&p.to_string_lossy()),
                        data: b.as_slice(),
                    })
                    .collect();
                let raw_sz: u64 = bufs.iter().map(|b| b.len() as u64).sum();
                let tc = Instant::now();
                let arch = compress_segments(&segs, &ref_slices, opts)?;
                let tc_s = tc.elapsed().as_secs_f64();
                let td = Instant::now();
                let dec = decompress_segments(
                    &arch,
                    &ref_slices,
                    DecompressOptions {
                        verify_checksum: !no_verify,
                        threads: st,
                        ..DecompressOptions::default()
                    },
                )?;
                let td_s = td.elapsed().as_secs_f64();
                for (orig, d) in bufs.iter().zip(dec.iter()) {
                    if orig.as_slice() != d.data.as_slice() {
                        return Err(Error::CorruptData("round-trip byte mismatch"));
                    }
                }
                let info = inspect(&arch)?;
                let mb = raw_sz as f64 / 1_048_576.0;
                println!(
                    "{} ({} segs, {} ref, {}t): {} -> {} ({:.2}x) [{} {}:{}]  c={:.1} MB/s  d={:.1} MB/s  bit-exact=OK",
                    group[0].display(),
                    group.len(),
                    refs.len(),
                    st,
                    fmt_mib(raw_sz),
                    fmt_mib(arch.len() as u64),
                    raw_sz as f64 / arch.len() as f64,
                    info.mode.name(),
                    info.backend.name(),
                    opts.level,
                    mb / tc_s,
                    mb / td_s
                );
                if compare_raw_zstd {
                    let mut concat = Vec::with_capacity(raw_sz as usize);
                    for b in &bufs {
                        concat.extend_from_slice(b);
                    }
                    let tr = Instant::now();
                    let rz = zstd::bulk::compress(&concat, 4)
                        .map_err(|e| Error::Codec(e.to_string()))?;
                    let tr_s = tr.elapsed().as_secs_f64();
                    let trd = Instant::now();
                    let _ = zstd::bulk::decompress(&rz, concat.len())
                        .map_err(|e| Error::Codec(e.to_string()))?;
                    let trd_s = trd.elapsed().as_secs_f64();
                    println!(
                        "  raw zstd:4 baseline: {} ({:.2}x, oleanz is {:.2}x smaller)  c={:.1} MB/s  d={:.1} MB/s",
                        fmt_mib(rz.len() as u64),
                        raw_sz as f64 / rz.len() as f64,
                        rz.len() as f64 / arch.len() as f64,
                        mb / tr_s,
                        mb / trd_s
                    );
                }
                return Ok(());
            }
            let opts = base_opts;

            if !refs.is_empty() {
                return Err(Error::InvalidArgument(
                    "--ref is only supported for single-file bench".into(),
                ));
            }
            #[derive(Default, Clone)]
            struct Agg {
                mods: usize,
                files: usize,
                fallbacks: usize,
                raw: u64,
                comp: u64,
                raw_z4: u64,
                c_ns: u128,
                d_ns: u128,
                rz_c_ns: u128,
                rz_d_ns: u128,
            }
            let modules = collect_olean_modules(&input, single)?;
            let nt = default_threads(threads);
            let idx = AtomicUsize::new(0);
            let by_pkg: Mutex<BTreeMap<String, Agg>> = Mutex::new(BTreeMap::new());
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            let wall = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..nt {
                    sc.spawn(|| {
                        let mut local: BTreeMap<String, Agg> = BTreeMap::new();
                        let mut zc = if compare_raw_zstd {
                            Some(zstd::bulk::Compressor::new(4).unwrap())
                        } else {
                            None
                        };
                        let mut zd = if compare_raw_zstd {
                            Some(zstd::bulk::Decompressor::new().unwrap())
                        } else {
                            None
                        };
                        loop {
                            if first_err.lock().unwrap().is_some() {
                                break;
                            }
                            let i = idx.fetch_add(1, Ordering::Relaxed);
                            if i >= modules.len() {
                                break;
                            }
                            let (pkg, _, group) = &modules[i];
                            let res = (|| -> Result<Agg> {
                                let bufs = read_files(group)?;
                                let segs: Vec<SegmentInput<'_>> = group
                                    .iter()
                                    .zip(bufs.iter())
                                    .map(|(p, b)| SegmentInput {
                                        kind: SegmentKind::from_filename(&p.to_string_lossy()),
                                        data: b.as_slice(),
                                    })
                                    .collect();
                                let raw_sz: u64 = bufs.iter().map(|b| b.len() as u64).sum();
                                let tc = Instant::now();
                                let arch = compress_segments(&segs, &[], opts)?;
                                let c_ns = tc.elapsed().as_nanos();
                                let td = Instant::now();
                                let dec = decompress_segments(
                                    &arch,
                                    &[],
                                    DecompressOptions {
                                        verify_checksum: !no_verify,
                                        ..DecompressOptions::default()
                                    },
                                )?;
                                let d_ns = td.elapsed().as_nanos();
                                for (orig, d) in bufs.iter().zip(dec.iter()) {
                                    if orig.as_slice() != d.data.as_slice() {
                                        return Err(Error::CorruptData(
                                            "round-trip byte mismatch",
                                        ));
                                    }
                                }
                                let info = inspect(&arch)?;
                                let mut a = Agg {
                                    mods: 1,
                                    files: group.len(),
                                    fallbacks: usize::from(info.mode == ArchiveMode::RawFallback),
                                    raw: raw_sz,
                                    comp: arch.len() as u64,
                                    c_ns,
                                    d_ns,
                                    ..Agg::default()
                                };
                                if let (Some(c), Some(d)) = (zc.as_mut(), zd.as_mut()) {
                                    let mut concat = Vec::with_capacity(raw_sz as usize);
                                    for b in &bufs {
                                        concat.extend_from_slice(b);
                                    }
                                    let tr = Instant::now();
                                    let rz = c
                                        .compress(&concat)
                                        .map_err(|e| Error::Codec(e.to_string()))?;
                                    a.rz_c_ns = tr.elapsed().as_nanos();
                                    let trd = Instant::now();
                                    let mut tmp = Vec::with_capacity(concat.len());
                                    d.decompress_to_buffer(&rz, &mut tmp)
                                        .map_err(|e| Error::Codec(e.to_string()))?;
                                    a.rz_d_ns = trd.elapsed().as_nanos();
                                    a.raw_z4 = rz.len() as u64;
                                }
                                Ok(a)
                            })();
                            match res {
                                Ok(v) => {
                                    let a = local.entry(pkg.clone()).or_default();
                                    a.mods += v.mods;
                                    a.files += v.files;
                                    a.fallbacks += v.fallbacks;
                                    a.raw += v.raw;
                                    a.comp += v.comp;
                                    a.raw_z4 += v.raw_z4;
                                    a.c_ns += v.c_ns;
                                    a.d_ns += v.d_ns;
                                    a.rz_c_ns += v.rz_c_ns;
                                    a.rz_d_ns += v.rz_d_ns;
                                }
                                Err(e) => {
                                    let mut fe = first_err.lock().unwrap();
                                    if fe.is_none() {
                                        *fe = Some(e);
                                    }
                                    break;
                                }
                            }
                        }
                        let mut g = by_pkg.lock().unwrap();
                        for (k, v) in local {
                            let a = g.entry(k).or_default();
                            a.mods += v.mods;
                            a.files += v.files;
                            a.fallbacks += v.fallbacks;
                            a.raw += v.raw;
                            a.comp += v.comp;
                            a.raw_z4 += v.raw_z4;
                            a.c_ns += v.c_ns;
                            a.d_ns += v.d_ns;
                            a.rz_c_ns += v.rz_c_ns;
                            a.rz_d_ns += v.rz_d_ns;
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
            let g = by_pkg.into_inner().unwrap();
            let mut rows: Vec<(String, Agg)> = g.into_iter().collect();
            rows.sort_by_key(|a| std::cmp::Reverse(a.1.raw));
            let mut tot = Agg::default();
            let m = 1_048_576.0;
            println!(
                "Benchmark [{} {}:{}, single={single}, threads={nt}]:",
                opts.mode.name(),
                opts.backend.name(),
                opts.level
            );
            if compare_raw_zstd {
                println!(
                    "{:14} {:>5} {:>5} {:>4} {:>10} {:>10} {:>7} {:>10} {:>7} {:>7}",
                    "pkg", "mods", "files", "fb", "raw_MiB", "rz4_MiB", "rz4_x", "out_MiB", "ratio", "vs_rz4"
                );
            } else {
                println!(
                    "{:14} {:>5} {:>5} {:>4} {:>10} {:>10} {:>7}",
                    "pkg", "mods", "files", "fb", "raw_MiB", "out_MiB", "ratio"
                );
            }
            for (k, v) in &rows {
                tot.mods += v.mods;
                tot.files += v.files;
                tot.fallbacks += v.fallbacks;
                tot.raw += v.raw;
                tot.comp += v.comp;
                tot.raw_z4 += v.raw_z4;
                tot.c_ns += v.c_ns;
                tot.d_ns += v.d_ns;
                tot.rz_c_ns += v.rz_c_ns;
                tot.rz_d_ns += v.rz_d_ns;
                if v.raw < 1_000_000 {
                    continue;
                }
                if compare_raw_zstd {
                    println!(
                        "{:14} {:5} {:5} {:4} {:10.2} {:10.2} {:6.2}x {:10.2} {:6.2}x {:6.2}x",
                        k,
                        v.mods,
                        v.files,
                        v.fallbacks,
                        v.raw as f64 / m,
                        v.raw_z4 as f64 / m,
                        v.raw as f64 / v.raw_z4 as f64,
                        v.comp as f64 / m,
                        v.raw as f64 / v.comp as f64,
                        v.raw_z4 as f64 / v.comp as f64
                    );
                } else {
                    println!(
                        "{:14} {:5} {:5} {:4} {:10.2} {:10.2} {:6.2}x",
                        k,
                        v.mods,
                        v.files,
                        v.fallbacks,
                        v.raw as f64 / m,
                        v.comp as f64 / m,
                        v.raw as f64 / v.comp as f64
                    );
                }
            }
            if compare_raw_zstd {
                println!(
                    "{:14} {:5} {:5} {:4} {:10.2} {:10.2} {:6.2}x {:10.2} {:6.2}x {:6.2}x",
                    "TOTAL",
                    tot.mods,
                    tot.files,
                    tot.fallbacks,
                    tot.raw as f64 / m,
                    tot.raw_z4 as f64 / m,
                    tot.raw as f64 / tot.raw_z4 as f64,
                    tot.comp as f64 / m,
                    tot.raw as f64 / tot.comp as f64,
                    tot.raw_z4 as f64 / tot.comp as f64
                );
            } else {
                println!(
                    "{:14} {:5} {:5} {:4} {:10.2} {:10.2} {:6.2}x",
                    "TOTAL",
                    tot.mods,
                    tot.files,
                    tot.fallbacks,
                    tot.raw as f64 / m,
                    tot.comp as f64 / m,
                    tot.raw as f64 / tot.comp as f64
                );
            }
            let raw_mb = tot.raw as f64 / m;
            println!(
                "bytes: raw={} out={} bit-exact=OK (all {} files matched) wall={:.2}s",
                tot.raw,
                tot.comp,
                tot.files,
                wall.elapsed().as_secs_f64()
            );
            println!(
                "1-thread equiv MB/s: oleanz c={:.1} d={:.1}{}",
                raw_mb / (tot.c_ns as f64 / 1e9),
                raw_mb / (tot.d_ns as f64 / 1e9),
                if compare_raw_zstd {
                    format!(
                        " | raw zstd:4 c={:.1} d={:.1}",
                        raw_mb / (tot.rz_c_ns as f64 / 1e9),
                        raw_mb / (tot.rz_d_ns as f64 / 1e9)
                    )
                } else {
                    String::new()
                }
            );
        }

        Cmd::Pack {
            input,
            output,
            single,
            mode,
            backend,
            level,
            bucket_size,
            force,
            threads,
            quiet,
        } => {
            if !input.is_dir() {
                return Err(Error::InvalidArgument(format!(
                    "pack input must be a directory: {}",
                    input.display()
                )));
            }
            let backend: Backend = backend.into();
            let nt = default_threads(threads);
            let lvl = level.unwrap_or(match backend {
                Backend::Zstd => 9,
                Backend::Xz => 6,
                Backend::None => 0,
            });
            let opts = PackOptions {
                mode: mode.into(),
                backend,
                level: lvl,
                bucket_size: bucket_size.max(1),
                threads: nt,
            };
            let t0 = Instant::now();
            let discovered = collect_olean_modules(&input, single)?;
            let mut bufs_per_mod: Vec<(String, Vec<(SegmentKind, InputBuf)>)> =
                Vec::with_capacity(discovered.len());
            for (_pkg, rel, group) in &discovered {
                let rel_norm = rel.to_string_lossy().replace('\\', "/");
                let bufs = read_files(group)?;
                let segs = group
                    .iter()
                    .zip(bufs)
                    .map(|(p, b)| (SegmentKind::from_filename(&p.to_string_lossy()), b))
                    .collect();
                bufs_per_mod.push((rel_norm, segs));
            }
            let pack_inputs: Vec<PackModuleInput<'_>> = bufs_per_mod
                .iter()
                .map(|(rel_path, segs)| PackModuleInput {
                    rel_path: rel_path.clone(),
                    segments: segs
                        .iter()
                        .map(|(kind, b)| SegmentInput {
                            kind: *kind,
                            data: b.as_slice(),
                        })
                        .collect(),
                })
                .collect();
            let idx = write_atomic_with(&output, force, |bw| {
                pack_modules_to_writer(&pack_inputs, opts, bw)
            })?;
            if !quiet {
                let ratio = if idx.archive_bytes > 0 {
                    idx.total_orig_bytes as f64 / idx.archive_bytes as f64
                } else {
                    1.0
                };
                println!(
                    "Packed {} module(s) ({} files, {} bucket(s)) -> {} [{} {}:{}]: {} -> {} ({ratio:.2}x) in {:.2}s ({nt} threads)",
                    idx.total_modules,
                    idx.total_files,
                    idx.buckets.len(),
                    output.display(),
                    idx.mode.name(),
                    idx.backend.name(),
                    opts.level,
                    fmt_mib(idx.total_orig_bytes),
                    fmt_mib(idx.archive_bytes),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        Cmd::Unpack {
            input,
            output,
            filter,
            max_size,
            no_verify,
            force,
            threads,
            quiet,
        } => {
            let nt = default_threads(threads);
            let t0 = Instant::now();
            let raw = InputBuf::open(&input)?;
            let filter_norm = filter.as_deref().map(|s| s.replace('\\', "/"));
            let (_idx, modules) = unpack_modules(
                &raw,
                filter_norm.as_deref(),
                !no_verify,
                max_size,
                nt,
            )?;
            let mut total_bytes = 0u64;
            let mut total_files = 0usize;
            for m in &modules {
                let base_rel = PathBuf::from(&m.rel_path);
                let primary = output.join(&base_rel);
                if m.segments.len() == 1 {
                    let (_, ref data, _) = m.segments[0];
                    write_atomic_with(&primary, force, |bw| {
                        bw.write_all(data)?;
                        Ok(())
                    })?;
                    total_bytes += data.len() as u64;
                    total_files += 1;
                } else {
                    let base_str = primary.to_string_lossy();
                    let stem = base_str.strip_suffix(".olean").unwrap_or(&base_str);
                    // Write companion segments (.private/.server) before primary .olean.
                    let mut pairs: Vec<(PathBuf, &[u8])> = Vec::with_capacity(m.segments.len());
                    for (si, (kind, data, _)) in m.segments.iter().enumerate() {
                        let p = match kind {
                            SegmentKind::Olean => PathBuf::from(format!("{stem}.olean")),
                            SegmentKind::Server => PathBuf::from(format!("{stem}.olean.server")),
                            SegmentKind::Private => PathBuf::from(format!("{stem}.olean.private")),
                            SegmentKind::Other => PathBuf::from(format!("{stem}.part{si}.bin")),
                        };
                        pairs.push((p, data.as_slice()));
                    }
                    for (dst, data) in pairs.into_iter().rev() {
                        write_atomic_with(&dst, force, |bw| {
                            bw.write_all(data)?;
                            Ok(())
                        })?;
                        total_bytes += data.len() as u64;
                        total_files += 1;
                    }
                }
            }
            if !quiet {
                println!(
                    "Unpacked {} module(s) ({total_files} files, {}) into {} in {:.2}s ({nt} threads){}",
                    modules.len(),
                    fmt_mib(total_bytes),
                    output.display(),
                    t0.elapsed().as_secs_f64(),
                    if no_verify { " (unverified)" } else { " (sha256 ok)" }
                );
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
