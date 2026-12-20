//! `OLNZ\x01` versioned archive framing with integrity verification,
//! intra-file parallelism, streaming decode/verify, and automatic raw fallback.

use crate::backend::{Backend, CodecDecoder, CodecEncoder};
use crate::error::{Error, Result};
use crate::io_bits::{put_uleb, Cursor};
use crate::transform::{
    self, SegmentSink, TransformMode, MAX_STREAMS, STREAM_MPZ, STREAM_SHARED_BITS,
};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const MAGIC: &[u8; 4] = b"OLNZ";
pub const VERSION: u8 = 1;
pub const MAX_SEGMENTS: usize = 64;
pub const MAX_REFS: usize = 16;
pub const DEFAULT_MAX_EXPANDED_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB

const FLAG_HAS_EXCEPTIONS: u8 = 1 << 0;
const FLAG_PER_STREAM: u8 = 1 << 1;
const FLAG_MPZ_ADAPTIVE: u8 = 1 << 2;
const KNOWN_FLAGS: u8 = FLAG_HAS_EXCEPTIONS | FLAG_PER_STREAM | FLAG_MPZ_ADAPTIVE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SegmentKind {
    Olean = 0,
    Server = 1,
    Private = 2,
    Other = 3,
}

impl SegmentKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(SegmentKind::Olean),
            1 => Ok(SegmentKind::Server),
            2 => Ok(SegmentKind::Private),
            3 => Ok(SegmentKind::Other),
            _ => Err(Error::CorruptData("unknown segment kind")),
        }
    }

    pub fn from_filename(name: &str) -> Self {
        if name.ends_with(".olean.private") {
            SegmentKind::Private
        } else if name.ends_with(".olean.server") {
            SegmentKind::Server
        } else if name.ends_with(".olean") {
            SegmentKind::Olean
        } else {
            SegmentKind::Other
        }
    }

    pub fn suffix(self) -> &'static str {
        match self {
            SegmentKind::Olean => ".olean",
            SegmentKind::Server => ".olean.server",
            SegmentKind::Private => ".olean.private",
            SegmentKind::Other => ".bin",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SegmentKind::Olean => "olean",
            SegmentKind::Server => "server",
            SegmentKind::Private => "private",
            SegmentKind::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveMode {
    RawFallback,
    S11,
    S4,
    S12,
    S13,
}

impl ArchiveMode {
    fn to_u8(self) -> u8 {
        match self {
            ArchiveMode::RawFallback => 0,
            ArchiveMode::S11 => 1,
            ArchiveMode::S4 => 2,
            ArchiveMode::S12 => 3,
            ArchiveMode::S13 => 4,
        }
    }

    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(ArchiveMode::RawFallback),
            1 => Ok(ArchiveMode::S11),
            2 => Ok(ArchiveMode::S4),
            3 => Ok(ArchiveMode::S12),
            4 => Ok(ArchiveMode::S13),
            _ => Err(Error::UnsupportedMode(v)),
        }
    }

    fn to_transform_mode(self) -> Option<TransformMode> {
        match self {
            ArchiveMode::RawFallback => None,
            ArchiveMode::S11 => Some(TransformMode::S11),
            ArchiveMode::S4 => Some(TransformMode::S4),
            ArchiveMode::S12 => Some(TransformMode::S12),
            ArchiveMode::S13 => Some(TransformMode::S13),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ArchiveMode::RawFallback => "raw-fallback",
            ArchiveMode::S11 => "s11",
            ArchiveMode::S4 => "s4",
            ArchiveMode::S12 => "s12",
            ArchiveMode::S13 => "s13",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SegmentInput<'a> {
    pub kind: SegmentKind,
    pub data: &'a [u8],
}

#[derive(Clone, Debug)]
pub struct DecodedSegment {
    pub kind: SegmentKind,
    pub data: Vec<u8>,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct SegmentInfo {
    pub kind: SegmentKind,
    pub orig_len: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct RefInfo {
    pub orig_len: u64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct StreamStat {
    pub index: usize,
    pub orig_len: u64,
    pub comp_len: u64,
    pub stored_raw: bool,
}

#[derive(Clone, Debug)]
pub struct ArchiveInfo {
    pub version: u8,
    pub mode: ArchiveMode,
    pub backend: Backend,
    pub has_exceptions: bool,
    pub per_stream: bool,
    pub mpz_adaptive: bool,
    pub refs: Vec<RefInfo>,
    pub segments: Vec<SegmentInfo>,
    pub total_orig_bytes: u64,
    pub archive_bytes: u64,
    pub streams: Vec<StreamStat>,
}

/// Lightweight parsed archive header (no stream decompression).
#[derive(Clone, Debug)]
pub struct ArchiveHeaderInfo {
    pub version: u8,
    pub mode: ArchiveMode,
    pub backend: Backend,
    pub has_exceptions: bool,
    pub mpz_adaptive: bool,
    pub refs: Vec<RefInfo>,
    pub segments: Vec<SegmentInfo>,
    pub total_orig_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct CompressOptions {
    pub mode: TransformMode,
    pub backend: Backend,
    pub level: i32,
    /// Intra-file worker threads (`0` or `1` = single-threaded).
    pub threads: usize,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: Backend::Zstd.default_level(),
            threads: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DecompressOptions {
    pub max_expanded_bytes: u64,
    pub verify_checksum: bool,
    /// Intra-file worker threads (`0` or `1` = single-threaded).
    pub threads: usize,
}

impl Default for DecompressOptions {
    fn default() -> Self {
        Self {
            max_expanded_bytes: DEFAULT_MAX_EXPANDED_BYTES,
            verify_checksum: true,
            threads: 1,
        }
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

/// Asymmetric zstd level boost for `S12` compact AST streams:
/// when default level (`4..=8`) is selected on `S12` + `Zstd`, compact non-MPZ
/// columnar streams (`<= 32 MiB`) compress at level `9` (negligible encode time,
/// zero decode penalty, ~6.6% smaller on large AST `.olean`s), while giant MPZ
/// chunks stay at `opts.level` (`4`). Explicit fast (`1..=3`) or ultra (`>= 9`)
/// levels are respected verbatim.
#[inline]
fn stream_compress_level(opts: CompressOptions, stream_idx: usize, stream_len: usize) -> i32 {
    if matches!(opts.mode, TransformMode::S12 | TransformMode::S13)
        && opts.backend == Backend::Zstd
        && stream_idx != STREAM_MPZ
        && (4..=8).contains(&opts.level)
        && stream_len <= 32 * 1024 * 1024
    {
        9
    } else {
        opts.level
    }
}

fn write_header(
    out: &mut Vec<u8>,
    mode: ArchiveMode,
    backend: Backend,
    flags: u8,
    refs: &[RefInfo],
    segs: &[SegmentInfo],
) {
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(mode.to_u8());
    out.push(backend as u8);
    out.push(flags);
    put_uleb(out, refs.len() as u64);
    for r in refs {
        put_uleb(out, r.orig_len);
        out.extend_from_slice(&r.sha256);
    }
    put_uleb(out, segs.len() as u64);
    for s in segs {
        out.push(s.kind as u8);
        put_uleb(out, s.orig_len);
        out.extend_from_slice(&s.sha256);
    }
    let hdr_tag = sha256_bytes(out);
    out.extend_from_slice(&hdr_tag[..4]);
}

enum PreparedArchive<'a> {
    Raw {
        prefix: Vec<u8>,
        payload_owned: Option<Vec<u8>>,
        payload_borrowed: &'a [u8],
        backend: Backend,
    },
    Streams {
        prefix: Vec<u8>,
        chunks: Vec<Vec<u8>>,
        mode: ArchiveMode,
        backend: Backend,
    },
}

impl<'a> PreparedArchive<'a> {
    fn total_len(&self) -> usize {
        match self {
            PreparedArchive::Raw {
                prefix,
                payload_owned,
                payload_borrowed,
                ..
            } => prefix.len() + payload_owned.as_deref().unwrap_or(payload_borrowed).len(),
            PreparedArchive::Streams { prefix, chunks, .. } => {
                prefix.len() + chunks.iter().map(|c| c.len()).sum::<usize>()
            }
        }
    }

    fn mode(&self) -> ArchiveMode {
        match self {
            PreparedArchive::Raw { .. } => ArchiveMode::RawFallback,
            PreparedArchive::Streams { mode, .. } => *mode,
        }
    }

    fn backend(&self) -> Backend {
        match self {
            PreparedArchive::Raw { backend, .. } | PreparedArchive::Streams { backend, .. } => {
                *backend
            }
        }
    }

    fn into_vec(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_len());
        match self {
            PreparedArchive::Raw {
                prefix,
                payload_owned,
                payload_borrowed,
                ..
            } => {
                out.extend_from_slice(&prefix);
                out.extend_from_slice(payload_owned.as_deref().unwrap_or(payload_borrowed));
            }
            PreparedArchive::Streams { prefix, chunks, .. } => {
                out.extend_from_slice(&prefix);
                for c in chunks {
                    out.extend_from_slice(&c);
                }
            }
        }
        out
    }

    fn write_all<W: Write>(self, writer: &mut W) -> Result<u64> {
        let len = self.total_len() as u64;
        match self {
            PreparedArchive::Raw {
                prefix,
                payload_owned,
                payload_borrowed,
                ..
            } => {
                writer.write_all(&prefix)?;
                writer.write_all(payload_owned.as_deref().unwrap_or(payload_borrowed))?;
            }
            PreparedArchive::Streams { prefix, chunks, .. } => {
                writer.write_all(&prefix)?;
                for c in chunks {
                    writer.write_all(&c)?;
                }
            }
        }
        Ok(len)
    }
}

fn prepare_raw_archive<'a>(
    segs: &[SegmentInput<'a>],
    seg_infos: &[SegmentInfo],
    ref_infos: &[RefInfo],
    backend: Backend,
    encoder: &mut CodecEncoder,
) -> Result<PreparedArchive<'a>> {
    let owned_concat: Option<Vec<u8>> = if segs.len() == 1 {
        None
    } else {
        let total: usize = segs.iter().map(|s| s.data.len()).sum();
        let mut concat = Vec::with_capacity(total);
        for s in segs {
            concat.extend_from_slice(s.data);
        }
        Some(concat)
    };
    let raw_slice: &[u8] = match &owned_concat {
        Some(v) => v.as_slice(),
        None => segs[0].data,
    };
    let (used_backend, payload_owned, payload_borrowed): (Backend, Option<Vec<u8>>, &'a [u8]) =
        if backend == Backend::None || raw_slice.is_empty() {
            if let Some(concat) = owned_concat {
                (Backend::None, Some(concat), &[])
            } else {
                (Backend::None, None, segs[0].data)
            }
        } else {
            let comp = encoder.compress(raw_slice)?;
            if comp.len() < raw_slice.len() {
                (backend, Some(comp), &[])
            } else if let Some(concat) = owned_concat {
                (Backend::None, Some(concat), &[])
            } else {
                (Backend::None, None, segs[0].data)
            }
        };
    let payload_len = payload_owned.as_deref().unwrap_or(payload_borrowed).len();
    let mut prefix = Vec::with_capacity(24 + seg_infos.len() * 42 + ref_infos.len() * 40);
    write_header(
        &mut prefix,
        ArchiveMode::RawFallback,
        used_backend,
        0,
        ref_infos,
        seg_infos,
    );
    put_uleb(&mut prefix, payload_len as u64);
    Ok(PreparedArchive::Raw {
        prefix,
        payload_owned,
        payload_borrowed,
        backend: used_backend,
    })
}

fn compute_hashes(segs: &[SegmentInput<'_>], refs: &[&[u8]]) -> (Vec<RefInfo>, Vec<SegmentInfo>) {
    let ref_infos: Vec<RefInfo> = refs
        .iter()
        .map(|&r| RefInfo {
            orig_len: r.len() as u64,
            sha256: sha256_bytes(r),
        })
        .collect();
    let seg_infos: Vec<SegmentInfo> = segs
        .iter()
        .map(|s| SegmentInfo {
            kind: s.kind,
            orig_len: s.data.len() as u64,
            sha256: sha256_bytes(s.data),
        })
        .collect();
    (ref_infos, seg_infos)
}

fn prepare_archive<'a>(
    segs: &[SegmentInput<'a>],
    refs: &[&[u8]],
    opts: CompressOptions,
) -> Result<PreparedArchive<'a>> {
    if segs.is_empty() {
        return Err(Error::InvalidArgument(
            "at least one segment is required".into(),
        ));
    }
    if segs.len() > MAX_SEGMENTS {
        return Err(Error::InvalidArgument(format!(
            "too many segments ({}, max {MAX_SEGMENTS})",
            segs.len()
        )));
    }
    if refs.len() > MAX_REFS {
        return Err(Error::InvalidArgument(format!(
            "too many reference segments ({}, max {MAX_REFS})",
            refs.len()
        )));
    }

    let threads = opts.threads.max(1);
    let total_raw: usize = segs.iter().map(|s| s.data.len()).sum();
    let raw_slices: Vec<&[u8]> = segs.iter().map(|s| s.data).collect();

    // Overlap SHA-256 computation with `transform::encode` on large inputs (>= 1 MiB).
    let ((ref_infos, seg_infos), transformed) = if threads > 1 && total_raw >= 1024 * 1024 {
        let mut hash_out = None;
        let mut tr_out = None;
        std::thread::scope(|sc| {
            let h_handle = sc.spawn(|| compute_hashes(segs, refs));
            tr_out = Some(transform::encode(
                &raw_slices,
                refs,
                opts.mode,
                opts.backend,
                opts.level,
                threads,
            ));
            hash_out = Some(h_handle.join().unwrap());
        });
        (hash_out.unwrap(), tr_out.unwrap()?)
    } else {
        let hashes = compute_hashes(segs, refs);
        let tr = transform::encode(
            &raw_slices,
            refs,
            opts.mode,
            opts.backend,
            opts.level,
            threads,
        )?;
        (hashes, tr)
    };

    let Some(enc) = transformed else {
        let mut encoder = CodecEncoder::new(opts.backend, opts.level)?;
        return prepare_raw_archive(segs, &seg_infos, &[], opts.backend, &mut encoder);
    };

    let has_exceptions = enc.has_exceptions;
    let mpz_adaptive = enc.mpz_adaptive;
    let n_streams = enc.streams.len();
    let mut raw_mask = 0u32;
    let mut orig_lens = [0usize; MAX_STREAMS];
    let mut comp_chunks: Vec<Vec<u8>> = enc.streams;
    let mut compress_jobs: Vec<usize> = Vec::with_capacity(n_streams);
    let mut total_comp_in = 0usize;

    for (i, s) in comp_chunks.iter().enumerate() {
        orig_lens[i] = s.len();
        if s.is_empty() {
            continue;
        }
        if (i == STREAM_MPZ && mpz_adaptive)
            || (opts.mode == TransformMode::S13 && i == STREAM_SHARED_BITS)
            || opts.backend == Backend::None
            || s.len() <= 16
        {
            raw_mask |= 1u32 << i;
        } else {
            compress_jobs.push(i);
            total_comp_in += s.len();
        }
    }

    if threads > 1 && compress_jobs.len() >= 2 && total_comp_in >= 256 * 1024 {
        // Longest-processing-time-first across columnar streams (e.g. ptr_app_arg + ptr_app_fn).
        compress_jobs.sort_unstable_by(|&a, &b| orig_lens[b].cmp(&orig_lens[a]));
        let nw = threads.min(compress_jobs.len()).min(8);
        let next = AtomicUsize::new(0);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        let results: Vec<Mutex<Option<Vec<u8>>>> =
            (0..n_streams).map(|_| Mutex::new(None)).collect();

        std::thread::scope(|sc| {
            let src_ref = &comp_chunks;
            let jobs_ref = &compress_jobs;
            let results_ref = &results;
            let first_err_ref = &first_err;
            let next_ref = &next;
            for _ in 0..nw {
                sc.spawn(move || {
                    let mut enc_base: Option<CodecEncoder> = None;
                    let mut enc_boost: Option<CodecEncoder> = None;
                    loop {
                        if first_err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs_ref.len() {
                            break;
                        }
                        let si = jobs_ref[ji];
                        let s = &src_ref[si];
                        let lvl = stream_compress_level(opts, si, s.len());
                        let enc_slot = if lvl == opts.level {
                            &mut enc_base
                        } else {
                            &mut enc_boost
                        };
                        if enc_slot.is_none() {
                            match CodecEncoder::new(opts.backend, lvl) {
                                Ok(e) => *enc_slot = Some(e),
                                Err(e) => {
                                    let mut fe = first_err_ref.lock().unwrap();
                                    if fe.is_none() {
                                        *fe = Some(e);
                                    }
                                    break;
                                }
                            }
                        }
                        match enc_slot.as_mut().unwrap().compress(s) {
                            Ok(c) => {
                                if c.len() < s.len() {
                                    *results_ref[si].lock().unwrap() = Some(c);
                                }
                            }
                            Err(e) => {
                                let mut fe = first_err_ref.lock().unwrap();
                                if fe.is_none() {
                                    *fe = Some(e);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        for &si in &compress_jobs {
            if let Some(c) = results[si].lock().unwrap().take() {
                comp_chunks[si] = c;
            } else {
                raw_mask |= 1u32 << si;
            }
        }
    } else if !compress_jobs.is_empty() {
        let mut enc_base: Option<CodecEncoder> = None;
        let mut enc_boost: Option<CodecEncoder> = None;
        for &si in &compress_jobs {
            let lvl = stream_compress_level(opts, si, comp_chunks[si].len());
            let enc_slot = if lvl == opts.level {
                &mut enc_base
            } else {
                &mut enc_boost
            };
            if enc_slot.is_none() {
                *enc_slot = Some(CodecEncoder::new(opts.backend, lvl)?);
            }
            let c = enc_slot.as_mut().unwrap().compress(&comp_chunks[si])?;
            if c.len() < comp_chunks[si].len() {
                comp_chunks[si] = c;
            } else {
                raw_mask |= 1u32 << si;
            }
        }
    }

    let mut flags = FLAG_PER_STREAM;
    if has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    if mpz_adaptive {
        flags |= FLAG_MPZ_ADAPTIVE;
    }
    let amode = match opts.mode {
        TransformMode::S11 => ArchiveMode::S11,
        TransformMode::S4 => ArchiveMode::S4,
        TransformMode::S12 => ArchiveMode::S12,
        TransformMode::S13 => ArchiveMode::S13,
    };
    let mut prefix = Vec::with_capacity(288 + ref_infos.len() * 42 + seg_infos.len() * 42);
    write_header(&mut prefix, amode, opts.backend, flags, &ref_infos, &seg_infos);
    prefix.push(n_streams as u8);
    prefix.extend_from_slice(&raw_mask.to_le_bytes());
    for &ol in &orig_lens[..n_streams] {
        put_uleb(&mut prefix, ol as u64);
    }
    for c in &comp_chunks {
        put_uleb(&mut prefix, c.len() as u64);
    }
    let prepared = PreparedArchive::Streams {
        prefix,
        chunks: comp_chunks,
        mode: amode,
        backend: opts.backend,
    };

    let out_len = prepared.total_len();
    let check_fallback = total_raw <= 16 * 1024
        || out_len >= total_raw
        || (!mpz_adaptive
            && total_raw <= 4 * 1024 * 1024
            && out_len.saturating_mul(2) >= total_raw);
    if check_fallback {
        let mut encoder = CodecEncoder::new(opts.backend, opts.level)?;
        let raw_arch = prepare_raw_archive(segs, &seg_infos, &[], opts.backend, &mut encoder)?;
        if raw_arch.total_len() <= out_len {
            return Ok(raw_arch);
        }
    }
    Ok(prepared)
}

pub fn compress_segments(
    segs: &[SegmentInput<'_>],
    refs: &[&[u8]],
    opts: CompressOptions,
) -> Result<Vec<u8>> {
    Ok(prepare_archive(segs, refs, opts)?.into_vec())
}

/// Compress segments directly into `writer` without allocating a second full-archive buffer in RAM.
/// Returns `(bytes_written, ArchiveMode, Backend)`.
pub fn compress_segments_to_writer<W: Write>(
    segs: &[SegmentInput<'_>],
    refs: &[&[u8]],
    opts: CompressOptions,
    writer: &mut W,
) -> Result<(u64, ArchiveMode, Backend)> {
    let prepared = prepare_archive(segs, refs, opts)?;
    let mode = prepared.mode();
    let backend = prepared.backend();
    let written = prepared.write_all(writer)?;
    Ok((written, mode, backend))
}

struct ParsedHeader {
    version: u8,
    mode: ArchiveMode,
    backend: Backend,
    flags: u8,
    refs: Vec<RefInfo>,
    segments: Vec<SegmentInfo>,
    total_orig_bytes: u64,
}

fn parse_header(
    archive: &[u8],
    c: &mut Cursor<'_>,
    max_expanded: Option<u64>,
) -> Result<ParsedHeader> {
    if c.remaining() < 8 {
        return Err(Error::UnexpectedEof("archive header"));
    }
    let magic = c.read_exact(4, "magic")?;
    if magic != MAGIC {
        return Err(Error::InvalidMagic);
    }
    let version = c.read_u8("version")?;
    if version != VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    let mode = ArchiveMode::from_u8(c.read_u8("mode")?)?;
    let backend = Backend::from_u8(c.read_u8("backend")?)?;
    let flags = c.read_u8("flags")?;
    if flags & !KNOWN_FLAGS != 0 {
        return Err(Error::UnsupportedFlags(flags));
    }
    let n_refs = c.read_uleb_usize("n_refs")?;
    if n_refs > MAX_REFS {
        return Err(Error::CorruptData("too many reference descriptors"));
    }
    let mut refs = Vec::with_capacity(n_refs);
    for _ in 0..n_refs {
        let orig_len = c.read_uleb()?;
        let sha256 = c.read_array::<32>("ref.sha256")?;
        refs.push(RefInfo { orig_len, sha256 });
    }
    let n_segs = c.read_uleb_usize("n_segs")?;
    if n_segs == 0 || n_segs > MAX_SEGMENTS {
        return Err(Error::CorruptData("invalid segment count"));
    }
    let mut segments = Vec::with_capacity(n_segs);
    let mut total_orig_bytes = 0u64;
    for _ in 0..n_segs {
        let kind = SegmentKind::from_u8(c.read_u8("seg.kind")?)?;
        let orig_len = c.read_uleb()?;
        let sha256 = c.read_array::<32>("seg.sha256")?;
        total_orig_bytes = total_orig_bytes
            .checked_add(orig_len)
            .ok_or(Error::CorruptData("total segment length overflow"))?;
        if let Some(limit) = max_expanded {
            if total_orig_bytes > limit {
                return Err(Error::SizeLimitExceeded {
                    actual: total_orig_bytes,
                    limit,
                });
            }
        }
        segments.push(SegmentInfo {
            kind,
            orig_len,
            sha256,
        });
    }
    let hdr_end = archive.len() - c.remaining();
    let expected_tag = c.read_array::<4>("header.checksum")?;
    let actual_tag = sha256_bytes(&archive[..hdr_end]);
    if expected_tag != actual_tag[..4] {
        return Err(Error::CorruptData("archive header checksum mismatch"));
    }
    Ok(ParsedHeader {
        version,
        mode,
        backend,
        flags,
        refs,
        segments,
        total_orig_bytes,
    })
}

/// Parse only the verified archive header (O(1), no payload scan or decompression).
pub fn inspect_header(archive: &[u8], max_expanded_bytes: u64) -> Result<ArchiveHeaderInfo> {
    let mut c = Cursor::new(archive);
    let hdr = parse_header(archive, &mut c, Some(max_expanded_bytes))?;
    Ok(ArchiveHeaderInfo {
        version: hdr.version,
        mode: hdr.mode,
        backend: hdr.backend,
        has_exceptions: hdr.flags & FLAG_HAS_EXCEPTIONS != 0,
        mpz_adaptive: hdr.flags & FLAG_MPZ_ADAPTIVE != 0,
        refs: hdr.refs,
        segments: hdr.segments,
        total_orig_bytes: hdr.total_orig_bytes,
    })
}

pub fn inspect(archive: &[u8]) -> Result<ArchiveInfo> {
    let mut c = Cursor::new(archive);
    let hdr = parse_header(archive, &mut c, None)?;
    let mut streams = Vec::new();
    match hdr.mode {
        ArchiveMode::RawFallback => {
            if hdr.flags != 0 {
                return Err(Error::UnsupportedFlags(hdr.flags));
            }
            let comp_len = c.read_uleb()?;
            let comp_usize = usize::try_from(comp_len)
                .map_err(|_| Error::CorruptData("comp_len overflow"))?;
            c.read_exact(comp_usize, "raw payload")?;
            c.finish()?;
            streams.push(StreamStat {
                index: 0,
                orig_len: hdr.total_orig_bytes,
                comp_len,
                stored_raw: hdr.backend == Backend::None,
            });
        }
        ArchiveMode::S11 | ArchiveMode::S4 | ArchiveMode::S12 | ArchiveMode::S13 => {
            let expected_ns = hdr.mode.to_transform_mode().unwrap().num_streams();
            if hdr.flags & FLAG_PER_STREAM == 0 {
                return Err(Error::CorruptData("missing FLAG_PER_STREAM"));
            }
            let ns = c.read_u8("n_streams")? as usize;
            if ns != expected_ns {
                return Err(Error::CorruptData("unexpected stream count"));
            }
            let raw_mask = c.read_u32_le("raw_stream_mask")?;
            if ns < 32 && (raw_mask >> ns) != 0 {
                return Err(Error::CorruptData("reserved raw_stream_mask bits set"));
            }
            let mut ol = [0u64; MAX_STREAMS];
            let mut cl = [0u64; MAX_STREAMS];
            for item in &mut ol[..ns] {
                *item = c.read_uleb()?;
            }
            for item in &mut cl[..ns] {
                *item = c.read_uleb()?;
            }
            for i in 0..ns {
                let is_raw = (raw_mask >> i) & 1 != 0;
                if ol[i] == 0 && (is_raw || cl[i] != 0) {
                    return Err(Error::CorruptData(
                        "empty stream must have raw=0 and comp_len=0",
                    ));
                }
                if is_raw && cl[i] != ol[i] {
                    return Err(Error::CorruptData("raw stream length mismatch"));
                }
                let len_u = usize::try_from(cl[i])
                    .map_err(|_| Error::CorruptData("stream comp_len overflow"))?;
                c.read_exact(len_u, "stream payload")?;
                streams.push(StreamStat {
                    index: i,
                    orig_len: ol[i],
                    comp_len: cl[i],
                    stored_raw: is_raw,
                });
            }
            c.finish()?;
        }
    }
    Ok(ArchiveInfo {
        version: hdr.version,
        mode: hdr.mode,
        backend: hdr.backend,
        has_exceptions: hdr.flags & FLAG_HAS_EXCEPTIONS != 0,
        per_stream: hdr.flags & FLAG_PER_STREAM != 0,
        mpz_adaptive: hdr.flags & FLAG_MPZ_ADAPTIVE != 0,
        refs: hdr.refs,
        segments: hdr.segments,
        total_orig_bytes: hdr.total_orig_bytes,
        archive_bytes: archive.len() as u64,
        streams,
    })
}

/// Streaming sink wrapping any `Write` + optional incremental `Sha256` hasher.
struct WriterHashSink<W: Write> {
    writer: W,
    hasher: Option<Sha256>,
    written: usize,
}

impl<W: Write> WriterHashSink<W> {
    fn new(writer: W, verify_checksum: bool) -> Self {
        Self {
            writer,
            hasher: if verify_checksum {
                Some(Sha256::new())
            } else {
                None
            },
            written: 0,
        }
    }

    fn finish(mut self) -> Result<Option<[u8; 32]>> {
        self.writer.flush()?;
        Ok(self.hasher.map(|h| h.finalize().into()))
    }
}

impl<W: Write> SegmentSink for WriterHashSink<W> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.written
    }

    #[inline(always)]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if let Some(ref mut h) = self.hasher {
            h.update(bytes);
        }
        self.writer.write_all(bytes)?;
        self.written += bytes.len();
        Ok(())
    }

    fn write_zeros(&mut self, mut n: usize) -> Result<()> {
        static ZEROS: [u8; 65536] = [0u8; 65536];
        while n > 0 {
            let k = n.min(ZEROS.len());
            self.write_bytes(&ZEROS[..k])?;
            n -= k;
        }
        Ok(())
    }
}

fn stream_reader_to_sinks<R: Read, S: SegmentSink>(
    mut reader: R,
    segs: &[SegmentInfo],
    sinks: &mut [S],
    backend_name: &str,
) -> Result<()> {
    let mut buf = vec![0u8; 256 * 1024];
    for (si, sink) in segs.iter().zip(sinks.iter_mut()) {
        let mut rem = usize::try_from(si.orig_len)
            .map_err(|_| Error::CorruptData("segment size overflow"))?;
        while rem > 0 {
            let want = rem.min(buf.len());
            let n = reader
                .read(&mut buf[..want])
                .map_err(|e| Error::Codec(format!("{backend_name} decompress: {e}")))?;
            if n == 0 {
                return Err(Error::CorruptData("decoded stream shorter than expected"));
            }
            sink.write_bytes(&buf[..n])?;
            rem -= n;
        }
    }
    let mut extra = [0u8; 1];
    let n = reader
        .read(&mut extra)
        .map_err(|e| Error::Codec(format!("{backend_name} decompress: {e}")))?;
    if n != 0 {
        return Err(Error::CorruptData("decoded stream longer than expected"));
    }
    Ok(())
}

fn decompress_into_sinks<S: SegmentSink>(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
    hdr: &ParsedHeader,
    c: &mut Cursor<'_>,
    sinks: &mut [S],
) -> Result<()> {
    if hdr.mode == ArchiveMode::RawFallback {
        if !hdr.refs.is_empty() {
            return Err(Error::CorruptData("raw-fallback cannot declare refs"));
        }
        if hdr.flags != 0 {
            return Err(Error::UnsupportedFlags(hdr.flags));
        }
        let comp_len = c.read_uleb_usize("raw comp_len")?;
        let comp_bytes = c.read_exact(comp_len, "raw payload")?;
        c.finish()?;
        match hdr.backend {
            Backend::None => {
                if comp_bytes.len() as u64 != hdr.total_orig_bytes {
                    return Err(Error::CorruptData("raw stream length mismatch"));
                }
                let mut pos = 0usize;
                for (si, sink) in hdr.segments.iter().zip(sinks.iter_mut()) {
                    let slen = usize::try_from(si.orig_len)
                        .map_err(|_| Error::CorruptData("segment size overflow"))?;
                    sink.write_bytes(&comp_bytes[pos..pos + slen])?;
                    pos += slen;
                }
            }
            Backend::Zstd => {
                let dec = zstd::stream::read::Decoder::new(comp_bytes)
                    .map_err(|e| Error::Codec(format!("zstd stream init: {e}")))?;
                stream_reader_to_sinks(dec, &hdr.segments, sinks, "zstd")?;
            }
            Backend::Xz => {
                #[cfg(feature = "xz")]
                {
                    let dec = xz2::read::XzDecoder::new(comp_bytes);
                    stream_reader_to_sinks(dec, &hdr.segments, sinks, "xz")?;
                }
                #[cfg(not(feature = "xz"))]
                {
                    let _ = (comp_bytes, sinks);
                    return Err(Error::BackendNotEnabled("xz"));
                }
            }
        }
        return Ok(());
    }

    // Validate supplied read-only reference segments strictly before decoding.
    if refs.len() != hdr.refs.len() {
        return Err(Error::InvalidArgument(format!(
            "archive requires {} --ref file(s), got {}",
            hdr.refs.len(),
            refs.len()
        )));
    }
    let mut ref_total = 0u64;
    for (i, (expected, &actual)) in hdr.refs.iter().zip(refs.iter()).enumerate() {
        if actual.len() as u64 != expected.orig_len {
            return Err(Error::RefMismatch {
                index: i,
                reason: "length differs from archive header",
            });
        }
        if sha256_bytes(actual) != expected.sha256 {
            return Err(Error::RefMismatch {
                index: i,
                reason: "SHA-256 differs from archive header",
            });
        }
        ref_total = ref_total.saturating_add(expected.orig_len);
    }

    let tmode = hdr.mode.to_transform_mode().unwrap();
    let expected_ns = tmode.num_streams();
    if hdr.flags & FLAG_PER_STREAM == 0 {
        return Err(Error::CorruptData("missing FLAG_PER_STREAM"));
    }
    let ns = c.read_u8("n_streams")? as usize;
    if ns != expected_ns {
        return Err(Error::CorruptData("unexpected stream count"));
    }
    let raw_mask = c.read_u32_le("raw_stream_mask")?;
    if ns < 32 && (raw_mask >> ns) != 0 {
        return Err(Error::CorruptData("reserved raw_stream_mask bits set"));
    }
    let mut ol = [0u64; MAX_STREAMS];
    let mut cl = [0u64; MAX_STREAMS];
    let stream_budget = opts.max_expanded_bytes.min(
        hdr.total_orig_bytes
            .saturating_mul(4)
            .saturating_add(ref_total)
            .saturating_add(16 * 1024 * 1024),
    );
    let mut sum_ol = 0u64;
    for item in &mut ol[..ns] {
        *item = c.read_uleb()?;
        sum_ol = sum_ol
            .checked_add(*item)
            .ok_or(Error::CorruptData("stream length sum overflow"))?;
        if sum_ol > stream_budget {
            return Err(Error::SizeLimitExceeded {
                actual: sum_ol,
                limit: stream_budget,
            });
        }
    }
    for item in &mut cl[..ns] {
        *item = c.read_uleb()?;
    }
    let mut slices: [&[u8]; MAX_STREAMS] = [&[]; MAX_STREAMS];
    for i in 0..ns {
        let len_u = usize::try_from(cl[i])
            .map_err(|_| Error::CorruptData("stream comp_len overflow"))?;
        slices[i] = c.read_exact(len_u, "stream payload")?;
    }
    c.finish()?;

    let mpz_adaptive = hdr.flags & FLAG_MPZ_ADAPTIVE != 0;
    if mpz_adaptive && ol[STREAM_MPZ] > 0 && ((raw_mask >> STREAM_MPZ) & 1 == 0) {
        return Err(Error::CorruptData(
            "adaptive mpz stream must be marked raw in outer mask",
        ));
    }

    let mut owned_streams: Vec<Vec<u8>> = (0..ns).map(|_| Vec::new()).collect();
    let mut is_raw_arr = [false; MAX_STREAMS];
    let mut dec_jobs: Vec<(usize, usize)> = Vec::with_capacity(ns);
    let mut total_comp_bytes = 0usize;

    for i in 0..ns {
        let exp = usize::try_from(ol[i]).map_err(|_| Error::CorruptData("stream len overflow"))?;
        let is_raw = (raw_mask >> i) & 1 != 0;
        is_raw_arr[i] = is_raw;
        if exp == 0 && (is_raw || !slices[i].is_empty()) {
            return Err(Error::CorruptData(
                "empty stream must have raw=0 and comp_len=0",
            ));
        }
        if is_raw {
            if slices[i].len() != exp {
                return Err(Error::CorruptData("raw stream length mismatch"));
            }
        } else if exp > 0 {
            dec_jobs.push((i, exp));
            total_comp_bytes += slices[i].len();
        }
    }

    let threads = opts.threads.max(1);
    if threads > 1 && dec_jobs.len() >= 2 && total_comp_bytes >= 128 * 1024 {
        dec_jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let nw = threads.min(dec_jobs.len()).min(8);
        let next = AtomicUsize::new(0);
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        let results: Vec<Mutex<Option<Vec<u8>>>> =
            (0..ns).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|sc| {
            let slices_ref = &slices[..ns];
            let jobs_ref = &dec_jobs;
            let results_ref = &results;
            let first_err_ref = &first_err;
            let next_ref = &next;
            let backend = hdr.backend;
            for _ in 0..nw {
                sc.spawn(move || {
                    let mut dec = match CodecDecoder::new(backend) {
                        Ok(d) => d,
                        Err(e) => {
                            let mut fe = first_err_ref.lock().unwrap();
                            if fe.is_none() {
                                *fe = Some(e);
                            }
                            return;
                        }
                    };
                    loop {
                        if first_err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let ji = next_ref.fetch_add(1, Ordering::Relaxed);
                        if ji >= jobs_ref.len() {
                            break;
                        }
                        let (si, exp) = jobs_ref[ji];
                        match dec.decompress_exact(slices_ref[si], exp) {
                            Ok(v) => {
                                *results_ref[si].lock().unwrap() = Some(v);
                            }
                            Err(e) => {
                                let mut fe = first_err_ref.lock().unwrap();
                                if fe.is_none() {
                                    *fe = Some(e);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });
        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        for &(si, _) in &dec_jobs {
            owned_streams[si] = results[si].lock().unwrap().take().unwrap();
        }
    } else if !dec_jobs.is_empty() {
        let mut dec = CodecDecoder::new(hdr.backend)?;
        for &(si, exp) in &dec_jobs {
            owned_streams[si] = dec.decompress_exact(slices[si], exp)?;
        }
    }

    let stream_refs: Vec<&[u8]> = (0..ns)
        .map(|i| {
            if is_raw_arr[i] {
                slices[i]
            } else {
                owned_streams[i].as_slice()
            }
        })
        .collect();

    let expected_lens: Vec<usize> = hdr
        .segments
        .iter()
        .map(|s| usize::try_from(s.orig_len).map_err(|_| Error::CorruptData("seg len overflow")))
        .collect::<Result<Vec<_>>>()?;
    let has_exc = hdr.flags & FLAG_HAS_EXCEPTIONS != 0;
    let _ = archive;
    transform::decode_to_sinks(
        &stream_refs,
        &expected_lens,
        refs,
        tmode,
        has_exc,
        mpz_adaptive,
        hdr.backend,
        threads,
        sinks,
    )
}

/// Stream-decompress an archive directly into caller-provided writers (one per segment),
/// computing and verifying each segment's SHA-256 incrementally without holding decoded
/// giant segments in heap RAM!
pub fn decompress_segments_to_writers<W: Write>(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
    writers: Vec<W>,
) -> Result<Vec<SegmentInfo>> {
    let mut c = Cursor::new(archive);
    let hdr = parse_header(archive, &mut c, Some(opts.max_expanded_bytes))?;
    if writers.len() != hdr.segments.len() {
        return Err(Error::InvalidArgument(format!(
            "archive has {} segment(s), got {} writer(s)",
            hdr.segments.len(),
            writers.len()
        )));
    }
    let mut sinks: Vec<WriterHashSink<W>> = writers
        .into_iter()
        .map(|w| WriterHashSink::new(w, opts.verify_checksum))
        .collect();
    decompress_into_sinks(archive, refs, opts, &hdr, &mut c, &mut sinks)?;
    for (i, (sink, si)) in sinks.into_iter().zip(hdr.segments.iter()).enumerate() {
        let hash = sink.finish()?;
        if let Some(actual) = hash {
            if actual != si.sha256 {
                return Err(Error::ChecksumMismatch {
                    segment: i,
                    expected: si.sha256,
                    actual,
                });
            }
        }
    }
    Ok(hdr.segments)
}

pub fn decompress_segments(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
) -> Result<Vec<DecodedSegment>> {
    let mut c = Cursor::new(archive);
    let hdr = parse_header(archive, &mut c, Some(opts.max_expanded_bytes))?;

    let mut sinks: Vec<transform::VecSink> = hdr
        .segments
        .iter()
        .map(|si| {
            let exp_len = usize::try_from(si.orig_len).unwrap_or(0);
            let trust_cap = archive.len().saturating_mul(32);
            let init_cap = exp_len.min(trust_cap.max(1024 * 1024));
            transform::VecSink::with_capacity(init_cap)
        })
        .collect();
    decompress_into_sinks(archive, refs, opts, &hdr, &mut c, &mut sinks)?;

    let decoded: Vec<Vec<u8>> = sinks.into_iter().map(|s| s.0).collect();
    let threads = opts.threads.max(1);
    if opts.verify_checksum {
        if threads > 1 && decoded.len() > 1 {
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            std::thread::scope(|sc| {
                for (i, (data, si)) in decoded.iter().zip(hdr.segments.iter()).enumerate() {
                    let fe_ref = &first_err;
                    sc.spawn(move || {
                        let actual = sha256_bytes(data);
                        if actual != si.sha256 {
                            let mut fe = fe_ref.lock().unwrap();
                            if fe.is_none() {
                                *fe = Some(Error::ChecksumMismatch {
                                    segment: i,
                                    expected: si.sha256,
                                    actual,
                                });
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for (i, (data, si)) in decoded.iter().zip(hdr.segments.iter()).enumerate() {
                let actual = sha256_bytes(data);
                if actual != si.sha256 {
                    return Err(Error::ChecksumMismatch {
                        segment: i,
                        expected: si.sha256,
                        actual,
                    });
                }
            }
        }
    }

    let out = decoded
        .into_iter()
        .zip(hdr.segments)
        .map(|(data, si)| DecodedSegment {
            kind: si.kind,
            data,
            sha256: si.sha256,
        })
        .collect();
    Ok(out)
}

/// Streaming archive verification (decodes to `io::sink()` + incremental SHA-256 with bounded RAM).
pub fn verify_with_opts(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
) -> Result<ArchiveInfo> {
    let info = inspect(archive)?;
    let sinks: Vec<io::Sink> = (0..info.segments.len()).map(|_| io::sink()).collect();
    let _ = decompress_segments_to_writers(
        archive,
        refs,
        DecompressOptions {
            verify_checksum: true,
            ..opts
        },
        sinks,
    )?;
    Ok(info)
}

pub fn verify(archive: &[u8], refs: &[&[u8]], max_expanded_bytes: u64) -> Result<ArchiveInfo> {
    verify_with_opts(
        archive,
        refs,
        DecompressOptions {
            max_expanded_bytes,
            verify_checksum: true,
            threads: 1,
        },
    )
}
