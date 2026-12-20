//! `OLZP\x01` Columnar Stream-Transposed Solid Archive (`.olnzpack`) for
//! multi-module Lean 4 `.olean` repositories (e.g. Mathlib, Goldbach toolkits).
//!
//! Modules are sorted by path and grouped into independent buckets (default
//! 128 modules per bucket). Inside each bucket, every module's `S13` (or `S12`)
//! structural streams are transposed column-wise so `tokens`, `str_bytes`,
//! `ptr_app_fn`, `ptr_app_arg`, etc. share one unified LZ77/FSE window across
//! the bucket while retaining O(1) index lookup and selective bucket extraction
//! (`--filter <prefix>`). Every restored file is SHA-256 bit-exact verified.

use crate::backend::{Backend, CodecDecoder, CodecEncoder};
use crate::error::{Error, Result};
use crate::format::{sha256_bytes, SegmentInfo, SegmentInput, SegmentKind, DEFAULT_MAX_EXPANDED_BYTES};
use crate::io_bits::{put_uleb, Cursor};
use crate::transform::{self, TransformMode, NUM_STREAMS_S12, STREAM_MPZ};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const PACK_MAGIC: &[u8; 4] = b"OLZP";
pub const PACK_FOOTER_MAGIC: &[u8; 4] = b"PZLO";
pub const PACK_VERSION: u8 = 1;
pub const DEFAULT_BUCKET_SIZE: usize = 128;

const PACK_COLS: usize = NUM_STREAMS_S12 + 1; // 0..29 = transform streams, 29 = raw fallback
const COL_RAW_FALLBACK: usize = NUM_STREAMS_S12;
const FOOTER_LEN: usize = 24;

const MOD_FLAG_RAW_FALLBACK: u8 = 1 << 0;
const MOD_FLAG_HAS_EXCEPTIONS: u8 = 1 << 1;
const MOD_FLAG_MPZ_ADAPTIVE: u8 = 1 << 2;

#[derive(Clone, Copy, Debug)]
pub struct PackOptions {
    pub mode: TransformMode,
    pub backend: Backend,
    pub level: i32,
    pub bucket_size: usize,
    pub threads: usize,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 9,
            bucket_size: DEFAULT_BUCKET_SIZE,
            threads: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PackModuleInput<'a> {
    /// Forward-slash relative path of the primary file (e.g. `Mathlib/Algebra/Group/Basic.olean`).
    pub rel_path: String,
    pub segments: Vec<SegmentInput<'a>>,
}

#[derive(Clone, Debug)]
pub struct PackModuleMeta {
    pub rel_path: String,
    pub is_raw_fallback: bool,
    pub has_exceptions: bool,
    pub mpz_adaptive: bool,
    pub segments: Vec<SegmentInfo>,
    pub stream_lens: Vec<u64>,
}

#[derive(Clone, Debug)]
pub struct PackBucketMeta {
    pub offset: u64,
    pub comp_len: u64,
    pub modules: Vec<PackModuleMeta>,
}

#[derive(Clone, Debug)]
pub struct PackIndex {
    pub version: u8,
    pub mode: TransformMode,
    pub backend: Backend,
    pub buckets: Vec<PackBucketMeta>,
    pub total_modules: usize,
    pub total_files: usize,
    pub total_orig_bytes: u64,
    pub archive_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct UnpackedModule {
    pub rel_path: String,
    pub segments: Vec<(SegmentKind, Vec<u8>, [u8; 32])>,
}

pub fn validate_rel_path(path: &str) -> Result<()> {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') || path.contains('\0') {
        return Err(Error::CorruptData("invalid module path in pack"));
    }
    if path.len() >= 2 && path.as_bytes()[1] == b':' {
        return Err(Error::CorruptData("drive-qualified path in pack"));
    }
    for comp in path.split(['/', '\\']) {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(Error::CorruptData("unsafe path component in pack"));
        }
    }
    Ok(())
}

struct PreparedModule {
    rel_path: String,
    is_raw_fallback: bool,
    has_exceptions: bool,
    mpz_adaptive: bool,
    segments: Vec<SegmentInfo>,
    streams: Vec<Vec<u8>>, // either NUM_STREAMS_S12 streams, or 1 concat raw vec
}

fn transform_one_module(m: &PackModuleInput<'_>, mode: TransformMode, backend: Backend, level: i32) -> Result<PreparedModule> {
    validate_rel_path(&m.rel_path)?;
    if m.segments.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "module '{}' has no segments",
            m.rel_path
        )));
    }
    let seg_infos: Vec<SegmentInfo> = m
        .segments
        .iter()
        .map(|s| SegmentInfo {
            kind: s.kind,
            orig_len: s.data.len() as u64,
            sha256: sha256_bytes(s.data),
        })
        .collect();
    let slices: Vec<&[u8]> = m.segments.iter().map(|s| s.data).collect();
    // Transform with Backend::None for pure AST modules so column-wise compression across
    // the bucket sees raw limbs, EXCEPT if a module contains giant MPZ objects where
    // per-chunk adaptive MPZ (PCO/BitPlane/ZeroSkip) is dramatically better.
    let enc_opt = transform::encode(&slices, &[], mode, backend, level, 1)?;
    if let Some(enc) = enc_opt {
        Ok(PreparedModule {
            rel_path: m.rel_path.clone(),
            is_raw_fallback: false,
            has_exceptions: enc.has_exceptions,
            mpz_adaptive: enc.mpz_adaptive,
            segments: seg_infos,
            streams: enc.streams,
        })
    } else {
        let total: usize = slices.iter().map(|s| s.len()).sum();
        let mut concat = Vec::with_capacity(total);
        for s in slices {
            concat.extend_from_slice(s);
        }
        Ok(PreparedModule {
            rel_path: m.rel_path.clone(),
            is_raw_fallback: true,
            has_exceptions: false,
            mpz_adaptive: false,
            segments: seg_infos,
            streams: vec![concat],
        })
    }
}

type BucketBuildResult = (Vec<u8>, Vec<PackModuleMeta>);

fn compress_bucket(
    mods: Vec<PreparedModule>,
    mode: TransformMode,
    backend: Backend,
    level: i32,
) -> Result<BucketBuildResult> {
    let n_streams = mode.num_streams();
    let mut cols: Vec<Vec<u8>> = (0..PACK_COLS).map(|_| Vec::new()).collect();
    let mut mpz_adaptive_blob = Vec::new();
    let mut metas = Vec::with_capacity(mods.len());

    for pm in mods {
        if pm.is_raw_fallback {
            cols[COL_RAW_FALLBACK].extend_from_slice(&pm.streams[0]);
            metas.push(PackModuleMeta {
                rel_path: pm.rel_path,
                is_raw_fallback: true,
                has_exceptions: false,
                mpz_adaptive: false,
                segments: pm.segments,
                stream_lens: Vec::new(),
            });
        } else {
            let mut lens = Vec::with_capacity(n_streams);
            for (si, st) in pm.streams.into_iter().enumerate() {
                lens.push(st.len() as u64);
                if si == STREAM_MPZ && pm.mpz_adaptive {
                    mpz_adaptive_blob.extend_from_slice(&st);
                } else {
                    cols[si].extend_from_slice(&st);
                }
            }
            metas.push(PackModuleMeta {
                rel_path: pm.rel_path,
                is_raw_fallback: false,
                has_exceptions: pm.has_exceptions,
                mpz_adaptive: pm.mpz_adaptive,
                segments: pm.segments,
                stream_lens: lens,
            });
        }
    }

    let mut raw_mask = 0u32;
    let mut orig_lens = [0usize; PACK_COLS];
    let mut comp_cols: Vec<Vec<u8>> = Vec::with_capacity(PACK_COLS);
    let mut enc = if backend != Backend::None {
        Some(CodecEncoder::new(backend, level)?)
    } else {
        None
    };

    for (ci, col) in cols.into_iter().enumerate() {
        orig_lens[ci] = col.len();
        if col.is_empty() {
            comp_cols.push(Vec::new());
            continue;
        }
        if backend == Backend::None || col.len() <= 16 {
            raw_mask |= 1u32 << ci;
            comp_cols.push(col);
        } else {
            let c = enc.as_mut().unwrap().compress(&col)?;
            if c.len() < col.len() {
                comp_cols.push(c);
            } else {
                raw_mask |= 1u32 << ci;
                comp_cols.push(col);
            }
        }
    }

    let total_payload: usize = comp_cols.iter().map(|c| c.len()).sum::<usize>() + mpz_adaptive_blob.len();
    let mut out = Vec::with_capacity(256 + total_payload);
    out.extend_from_slice(&raw_mask.to_le_bytes());
    for &ol in &orig_lens {
        put_uleb(&mut out, ol as u64);
    }
    for c in &comp_cols {
        put_uleb(&mut out, c.len() as u64);
    }
    put_uleb(&mut out, mpz_adaptive_blob.len() as u64);
    for c in &comp_cols {
        out.extend_from_slice(c);
    }
    out.extend_from_slice(&mpz_adaptive_blob);

    Ok((out, metas))
}

/// Pack a slice of Lean modules into a columnar stream-transposed `.olnzpack` archive.
pub fn pack_modules_to_writer<W: Write>(
    modules: &[PackModuleInput<'_>],
    opts: PackOptions,
    writer: &mut W,
) -> Result<PackIndex> {
    if !matches!(opts.mode, TransformMode::S12 | TransformMode::S13) {
        return Err(Error::InvalidArgument(
            "pack requires s12 or s13 transform mode".into(),
        ));
    }
    let bucket_size = opts.bucket_size.max(1);
    let threads = opts.threads.max(1);
    let n_buckets = if modules.is_empty() {
        0
    } else {
        modules.len().div_ceil(bucket_size)
    };

    // Header
    let mut header = Vec::with_capacity(32);
    header.extend_from_slice(PACK_MAGIC);
    header.push(PACK_VERSION);
    header.push(opts.mode as u8);
    header.push(opts.backend as u8);
    header.push(0u8); // flags
    put_uleb(&mut header, n_buckets as u64);
    put_uleb(&mut header, modules.len() as u64);
    writer.write_all(&header)?;
    let mut written = header.len() as u64;

    // Build buckets in parallel (bounded concurrency per wave if many buckets).
    let bucket_slices: Vec<&[PackModuleInput<'_>]> = modules.chunks(bucket_size).collect();
    let mut bucket_metas: Vec<PackBucketMeta> = Vec::with_capacity(n_buckets);

    let wave_sz = (threads * 2).clamp(1, 16);
    let mut b_start = 0usize;
    while b_start < bucket_slices.len() {
        let b_end = (b_start + wave_sz).min(bucket_slices.len());
        let wave = &bucket_slices[b_start..b_end];
        let results: Vec<Mutex<Option<BucketBuildResult>>> =
            (0..wave.len()).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        let next = AtomicUsize::new(0);
        let nw = threads.min(wave.len());

        if nw <= 1 {
            for (wi, bmods) in wave.iter().enumerate() {
                let mut preps = Vec::with_capacity(bmods.len());
                for m in *bmods {
                    preps.push(transform_one_module(m, opts.mode, opts.backend, opts.level)?);
                }
                let res = compress_bucket(preps, opts.mode, opts.backend, opts.level)?;
                *results[wi].lock().unwrap() = Some(res);
            }
        } else {
            std::thread::scope(|sc| {
                let next_ref = &next;
                let res_ref = &results;
                let fe_ref = &first_err;
                for _ in 0..nw {
                    sc.spawn(move || loop {
                        if fe_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let wi = next_ref.fetch_add(1, Ordering::Relaxed);
                        if wi >= wave.len() {
                            break;
                        }
                        let r = (|| -> Result<(Vec<u8>, Vec<PackModuleMeta>)> {
                            let mut preps = Vec::with_capacity(wave[wi].len());
                            for m in wave[wi] {
                                preps.push(transform_one_module(
                                    m,
                                    opts.mode,
                                    opts.backend,
                                    opts.level,
                                )?);
                            }
                            compress_bucket(preps, opts.mode, opts.backend, opts.level)
                        })();
                        match r {
                            Ok(pair) => *res_ref[wi].lock().unwrap() = Some(pair),
                            Err(e) => {
                                let mut fe = fe_ref.lock().unwrap();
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
        }

        for slot in results {
            let (bytes, mods) = slot.into_inner().unwrap().unwrap();
            let offset = written;
            let comp_len = bytes.len() as u64;
            writer.write_all(&bytes)?;
            written += comp_len;
            bucket_metas.push(PackBucketMeta {
                offset,
                comp_len,
                modules: mods,
            });
        }
        b_start = b_end;
    }

    // Serialize index trailer
    let mut index_raw = Vec::new();
    let n_streams = opts.mode.num_streams();
    for bm in &bucket_metas {
        put_uleb(&mut index_raw, bm.offset);
        put_uleb(&mut index_raw, bm.comp_len);
        put_uleb(&mut index_raw, bm.modules.len() as u64);
        for m in &bm.modules {
            let pb = m.rel_path.as_bytes();
            put_uleb(&mut index_raw, pb.len() as u64);
            index_raw.extend_from_slice(pb);
            let mut mf = 0u8;
            if m.is_raw_fallback {
                mf |= MOD_FLAG_RAW_FALLBACK;
            }
            if m.has_exceptions {
                mf |= MOD_FLAG_HAS_EXCEPTIONS;
            }
            if m.mpz_adaptive {
                mf |= MOD_FLAG_MPZ_ADAPTIVE;
            }
            index_raw.push(mf);
            put_uleb(&mut index_raw, m.segments.len() as u64);
            for s in &m.segments {
                index_raw.push(s.kind as u8);
                put_uleb(&mut index_raw, s.orig_len);
                index_raw.extend_from_slice(&s.sha256);
            }
            if !m.is_raw_fallback {
                debug_assert_eq!(m.stream_lens.len(), n_streams);
                for &sl in &m.stream_lens {
                    put_uleb(&mut index_raw, sl);
                }
            }
        }
    }

    let index_offset = written;
    let index_orig_len = u32::try_from(index_raw.len())
        .map_err(|_| Error::CorruptData("pack index exceeds 4 GiB"))?;
    let index_comp = if !index_raw.is_empty() {
        let mut zenc = CodecEncoder::new(Backend::Zstd, 6)?;
        let c = zenc.compress(&index_raw)?;
        if c.len() < index_raw.len() {
            c
        } else {
            index_raw.clone()
        }
    } else {
        Vec::new()
    };
    let index_comp_len = u32::try_from(index_comp.len())
        .map_err(|_| Error::CorruptData("compressed pack index exceeds 4 GiB"))?;
    let idx_tag = sha256_bytes(&index_comp);
    writer.write_all(&index_comp)?;
    written += index_comp.len() as u64;

    // 24-byte footer
    let mut footer = [0u8; FOOTER_LEN];
    footer[0..8].copy_from_slice(&index_offset.to_le_bytes());
    footer[8..12].copy_from_slice(&index_orig_len.to_le_bytes());
    footer[12..16].copy_from_slice(&index_comp_len.to_le_bytes());
    footer[16..20].copy_from_slice(&idx_tag[..4]);
    footer[20..24].copy_from_slice(PACK_FOOTER_MAGIC);
    writer.write_all(&footer)?;
    written += FOOTER_LEN as u64;

    let mut total_files = 0usize;
    let mut total_orig_bytes = 0u64;
    for bm in &bucket_metas {
        for m in &bm.modules {
            total_files += m.segments.len();
            for s in &m.segments {
                total_orig_bytes = total_orig_bytes.saturating_add(s.orig_len);
            }
        }
    }

    Ok(PackIndex {
        version: PACK_VERSION,
        mode: opts.mode,
        backend: opts.backend,
        buckets: bucket_metas,
        total_modules: modules.len(),
        total_files,
        total_orig_bytes,
        archive_bytes: written,
    })
}

/// Inspect the header & index of an `.olnzpack` archive in O(index) without touching buckets.
pub fn inspect_pack(archive: &[u8]) -> Result<PackIndex> {
    if archive.len() < 8 + FOOTER_LEN {
        return Err(Error::UnexpectedEof("pack archive too small"));
    }
    let mut hc = Cursor::new(archive);
    if hc.read_exact(4, "pack magic")? != PACK_MAGIC {
        return Err(Error::InvalidMagic);
    }
    let version = hc.read_u8("pack version")?;
    if version != PACK_VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    let mode_byte = hc.read_u8("pack mode")?;
    let mode = match mode_byte {
        3 => TransformMode::S12,
        4 => TransformMode::S13,
        other => return Err(Error::UnsupportedMode(other)),
    };
    let backend = Backend::from_u8(hc.read_u8("pack backend")?)?;
    let flags = hc.read_u8("pack flags")?;
    if flags != 0 {
        return Err(Error::UnsupportedFlags(flags));
    }
    let n_buckets = hc.read_uleb_usize("pack n_buckets")?;
    let n_modules = hc.read_uleb_usize("pack n_modules")?;

    let footer = &archive[archive.len() - FOOTER_LEN..];
    if &footer[20..24] != PACK_FOOTER_MAGIC {
        return Err(Error::CorruptData("pack footer magic mismatch"));
    }
    let index_offset = u64::from_le_bytes(footer[0..8].try_into().unwrap()) as usize;
    let index_orig_len = u32::from_le_bytes(footer[8..12].try_into().unwrap()) as usize;
    let index_comp_len = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let expected_tag = &footer[16..20];

    if index_offset.checked_add(index_comp_len) != Some(archive.len() - FOOTER_LEN) {
        return Err(Error::CorruptData("pack index bounds mismatch"));
    }
    let index_comp = &archive[index_offset..index_offset + index_comp_len];
    let actual_tag = sha256_bytes(index_comp);
    if &actual_tag[..4] != expected_tag {
        return Err(Error::CorruptData("pack index checksum mismatch"));
    }
    let index_raw = if index_comp_len == index_orig_len {
        index_comp.to_vec()
    } else {
        let mut zdec = CodecDecoder::new(Backend::Zstd)?;
        zdec.decompress_exact(index_comp, index_orig_len)?
    };

    let mut ic = Cursor::new(&index_raw);
    let n_streams = mode.num_streams();
    let mut buckets = Vec::with_capacity(n_buckets.min(65536));
    let mut total_modules = 0usize;
    let mut total_files = 0usize;
    let mut total_orig_bytes = 0u64;

    for _ in 0..n_buckets {
        let offset = ic.read_uleb()?;
        let comp_len = ic.read_uleb()?;
        let end = offset
            .checked_add(comp_len)
            .ok_or(Error::CorruptData("bucket range overflow"))?;
        if end > index_offset as u64 {
            return Err(Error::CorruptData("bucket exceeds archive payload"));
        }
        let bm_cnt = ic.read_uleb_usize("bucket n_mods")?;
        let mut mods = Vec::with_capacity(bm_cnt.min(4096));
        for _ in 0..bm_cnt {
            let plen = ic.read_uleb_usize("mod path len")?;
            let pbytes = ic.read_exact(plen, "mod path")?;
            let rel_path = std::str::from_utf8(pbytes)
                .map_err(|_| Error::CorruptData("non-utf8 module path"))?
                .to_string();
            validate_rel_path(&rel_path)?;
            let mf = ic.read_u8("mod flags")?;
            if mf & !(MOD_FLAG_RAW_FALLBACK | MOD_FLAG_HAS_EXCEPTIONS | MOD_FLAG_MPZ_ADAPTIVE) != 0
            {
                return Err(Error::UnsupportedFlags(mf));
            }
            let is_raw_fallback = (mf & MOD_FLAG_RAW_FALLBACK) != 0;
            let has_exceptions = (mf & MOD_FLAG_HAS_EXCEPTIONS) != 0;
            let mpz_adaptive = (mf & MOD_FLAG_MPZ_ADAPTIVE) != 0;
            let n_segs = ic.read_uleb_usize("mod n_segs")?;
            if n_segs == 0 || n_segs > crate::format::MAX_SEGMENTS {
                return Err(Error::CorruptData("invalid module segment count"));
            }
            let mut segments = Vec::with_capacity(n_segs);
            for _ in 0..n_segs {
                let kind = SegmentKind::from_u8(ic.read_u8("seg kind")?)?;
                let orig_len = ic.read_uleb()?;
                let sha256 = ic.read_array::<32>("seg sha256")?;
                total_orig_bytes = total_orig_bytes
                    .checked_add(orig_len)
                    .ok_or(Error::CorruptData("pack total orig overflow"))?;
                segments.push(SegmentInfo {
                    kind,
                    orig_len,
                    sha256,
                });
            }
            total_files += segments.len();
            let stream_lens = if is_raw_fallback {
                Vec::new()
            } else {
                let mut sl = Vec::with_capacity(n_streams);
                for _ in 0..n_streams {
                    sl.push(ic.read_uleb()?);
                }
                sl
            };
            mods.push(PackModuleMeta {
                rel_path,
                is_raw_fallback,
                has_exceptions,
                mpz_adaptive,
                segments,
                stream_lens,
            });
            total_modules += 1;
        }
        buckets.push(PackBucketMeta {
            offset,
            comp_len,
            modules: mods,
        });
    }
    ic.finish()?;
    if total_modules != n_modules {
        return Err(Error::CorruptData("pack module count mismatch"));
    }

    Ok(PackIndex {
        version,
        mode,
        backend,
        buckets,
        total_modules,
        total_files,
        total_orig_bytes,
        archive_bytes: archive.len() as u64,
    })
}

/// Unpack one bucket, decoding only modules matching `filter_prefix` (or all if `None`).
pub fn unpack_bucket(
    archive: &[u8],
    index: &PackIndex,
    bucket_idx: usize,
    filter_prefix: Option<&str>,
    verify_checksum: bool,
    max_expanded_bytes: u64,
) -> Result<Vec<UnpackedModule>> {
    let bm = &index.buckets[bucket_idx];
    let bslice = &archive[bm.offset as usize..(bm.offset + bm.comp_len) as usize];
    let mut c = Cursor::new(bslice);
    let raw_mask = c.read_u32_le("bucket raw_mask")?;
    if (raw_mask >> PACK_COLS) != 0 {
        return Err(Error::CorruptData("reserved bucket raw_mask bits set"));
    }
    let mut ol = [0u64; PACK_COLS];
    let mut cl = [0u64; PACK_COLS];
    let mut sum_ol = 0u64;
    for item in &mut ol {
        *item = c.read_uleb()?;
        sum_ol = sum_ol
            .checked_add(*item)
            .ok_or(Error::CorruptData("bucket orig len overflow"))?;
        if sum_ol > max_expanded_bytes {
            return Err(Error::SizeLimitExceeded {
                actual: sum_ol,
                limit: max_expanded_bytes,
            });
        }
    }
    for item in &mut cl {
        *item = c.read_uleb()?;
    }
    let mpz_blob_len = c.read_uleb_usize("bucket mpz_blob_len")?;

    let mut comp_slices: [&[u8]; PACK_COLS] = [&[]; PACK_COLS];
    for i in 0..PACK_COLS {
        let len_u = usize::try_from(cl[i])
            .map_err(|_| Error::CorruptData("bucket col comp_len overflow"))?;
        comp_slices[i] = c.read_exact(len_u, "bucket col payload")?;
    }
    let mpz_blob = c.read_exact(mpz_blob_len, "bucket mpz_blob")?;
    c.finish()?;

    // Decompress all non-empty columns in this bucket.
    let mut owned: Vec<Vec<u8>> = (0..PACK_COLS).map(|_| Vec::new()).collect();
    let mut is_raw_arr = [false; PACK_COLS];
    let mut dec: Option<CodecDecoder> = None;
    for i in 0..PACK_COLS {
        let exp = usize::try_from(ol[i])
            .map_err(|_| Error::CorruptData("bucket col orig_len overflow"))?;
        let is_raw = ((raw_mask >> i) & 1) != 0;
        is_raw_arr[i] = is_raw;
        if exp == 0 {
            if is_raw || !comp_slices[i].is_empty() {
                return Err(Error::CorruptData("empty bucket column non-zero"));
            }
            continue;
        }
        if is_raw {
            if comp_slices[i].len() != exp {
                return Err(Error::CorruptData("raw bucket column length mismatch"));
            }
        } else {
            if dec.is_none() {
                dec = Some(CodecDecoder::new(index.backend)?);
            }
            owned[i] = dec.as_mut().unwrap().decompress_exact(comp_slices[i], exp)?;
        }
    }

    let col_refs: [&[u8]; PACK_COLS] = std::array::from_fn(|i| {
        if is_raw_arr[i] {
            comp_slices[i]
        } else {
            owned[i].as_slice()
        }
    });

    let n_streams = index.mode.num_streams();
    let mut col_pos = [0usize; PACK_COLS];
    let mut mpz_pos = 0usize;
    let mut out = Vec::new();

    for m in &bm.modules {
        let wanted = filter_prefix
            .map(|pfx| m.rel_path.starts_with(pfx))
            .unwrap_or(true);
        if m.is_raw_fallback {
            let total_seg: usize = m
                .segments
                .iter()
                .map(|s| usize::try_from(s.orig_len).unwrap_or(usize::MAX))
                .sum();
            let start = col_pos[COL_RAW_FALLBACK];
            let end = start
                .checked_add(total_seg)
                .ok_or(Error::CorruptData("raw fallback slice overflow"))?;
            if end > col_refs[COL_RAW_FALLBACK].len() {
                return Err(Error::UnexpectedEof("raw fallback module"));
            }
            col_pos[COL_RAW_FALLBACK] = end;
            if !wanted {
                continue;
            }
            let mut segs_out = Vec::with_capacity(m.segments.len());
            let mut p = start;
            for si in &m.segments {
                let sl = si.orig_len as usize;
                let data = col_refs[COL_RAW_FALLBACK][p..p + sl].to_vec();
                p += sl;
                if verify_checksum {
                    let actual = sha256_bytes(&data);
                    if actual != si.sha256 {
                        return Err(Error::ChecksumMismatch {
                            segment: segs_out.len(),
                            expected: si.sha256,
                            actual,
                        });
                    }
                }
                segs_out.push((si.kind, data, si.sha256));
            }
            out.push(UnpackedModule {
                rel_path: m.rel_path.clone(),
                segments: segs_out,
            });
        } else {
            let mut mod_slices: Vec<&[u8]> = Vec::with_capacity(n_streams);
            for (si, &sl_u64) in m.stream_lens.iter().enumerate() {
                let sl = usize::try_from(sl_u64)
                    .map_err(|_| Error::CorruptData("module stream len overflow"))?;
                if si == STREAM_MPZ && m.mpz_adaptive {
                    let end = mpz_pos
                        .checked_add(sl)
                        .ok_or(Error::CorruptData("mpz_blob slice overflow"))?;
                    if end > mpz_blob.len() {
                        return Err(Error::UnexpectedEof("mpz_blob module"));
                    }
                    mod_slices.push(&mpz_blob[mpz_pos..end]);
                    mpz_pos = end;
                } else {
                    let start = col_pos[si];
                    let end = start
                        .checked_add(sl)
                        .ok_or(Error::CorruptData("column slice overflow"))?;
                    if end > col_refs[si].len() {
                        return Err(Error::UnexpectedEof("bucket column module"));
                    }
                    mod_slices.push(&col_refs[si][start..end]);
                    col_pos[si] = end;
                }
            }
            if !wanted {
                continue;
            }
            let exp_lens: Vec<usize> = m
                .segments
                .iter()
                .map(|s| usize::try_from(s.orig_len).map_err(|_| Error::CorruptData("seg len")))
                .collect::<Result<Vec<_>>>()?;
            let decoded = transform::decode(
                &mod_slices,
                &exp_lens,
                &[],
                index.mode,
                m.has_exceptions,
                m.mpz_adaptive,
                index.backend,
                bm.comp_len as usize,
                1,
            )?;
            let mut segs_out = Vec::with_capacity(m.segments.len());
            for (idx, (data, si)) in decoded.into_iter().zip(m.segments.iter()).enumerate() {
                if verify_checksum {
                    let actual = sha256_bytes(&data);
                    if actual != si.sha256 {
                        return Err(Error::ChecksumMismatch {
                            segment: idx,
                            expected: si.sha256,
                            actual,
                        });
                    }
                }
                segs_out.push((si.kind, data, si.sha256));
            }
            out.push(UnpackedModule {
                rel_path: m.rel_path.clone(),
                segments: segs_out,
            });
        }
    }

    for i in 0..PACK_COLS {
        if col_pos[i] != col_refs[i].len() {
            return Err(Error::CorruptData("unconsumed bytes in bucket column"));
        }
    }
    if mpz_pos != mpz_blob.len() {
        return Err(Error::CorruptData("unconsumed bytes in bucket mpz_blob"));
    }

    Ok(out)
}

/// Unpack all modules matching `filter_prefix` (or all modules when `None`) in parallel.
pub fn unpack_modules(
    archive: &[u8],
    filter_prefix: Option<&str>,
    verify_checksum: bool,
    max_expanded_bytes: u64,
    threads: usize,
) -> Result<(PackIndex, Vec<UnpackedModule>)> {
    let index = inspect_pack(archive)?;
    if index.total_orig_bytes > max_expanded_bytes && filter_prefix.is_none() {
        return Err(Error::SizeLimitExceeded {
            actual: index.total_orig_bytes,
            limit: max_expanded_bytes,
        });
    }
    let matching_buckets: Vec<usize> = index
        .buckets
        .iter()
        .enumerate()
        .filter_map(|(bi, bm)| {
            let hit = match filter_prefix {
                None => true,
                Some(pfx) => bm.modules.iter().any(|m| m.rel_path.starts_with(pfx)),
            };
            hit.then_some(bi)
        })
        .collect();

    let nt = threads.max(1).min(matching_buckets.len().max(1));
    let mut results: Vec<Vec<UnpackedModule>> = (0..matching_buckets.len()).map(|_| Vec::new()).collect();
    if nt <= 1 {
        for (slot, &bi) in matching_buckets.iter().enumerate() {
            results[slot] = unpack_bucket(
                archive,
                &index,
                bi,
                filter_prefix,
                verify_checksum,
                max_expanded_bytes,
            )?;
        }
    } else {
        let slots: Vec<Mutex<Option<Vec<UnpackedModule>>>> =
            (0..matching_buckets.len()).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        std::thread::scope(|sc| {
            let mb = &matching_buckets;
            let sl = &slots;
            let nx = &next;
            let fe = &first_err;
            let idx_ref = &index;
            for _ in 0..nt {
                sc.spawn(move || loop {
                    if fe.lock().unwrap().is_some() {
                        break;
                    }
                    let i = nx.fetch_add(1, Ordering::Relaxed);
                    if i >= mb.len() {
                        break;
                    }
                    match unpack_bucket(
                        archive,
                        idx_ref,
                        mb[i],
                        filter_prefix,
                        verify_checksum,
                        max_expanded_bytes,
                    ) {
                        Ok(v) => *sl[i].lock().unwrap() = Some(v),
                        Err(e) => {
                            let mut g = fe.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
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
        for (slot, m) in slots.into_iter().enumerate() {
            results[slot] = m.into_inner().unwrap().unwrap();
        }
    }

    let mut all = Vec::new();
    for v in results {
        all.extend(v);
    }
    Ok((index, all))
}

/// Verify an `.olnzpack` archive by decoding all buckets and verifying every file's SHA-256.
pub fn verify_pack(archive: &[u8], threads: usize) -> Result<PackIndex> {
    let (index, _) = unpack_modules(archive, None, true, DEFAULT_MAX_EXPANDED_BYTES, threads)?;
    Ok(index)
}
