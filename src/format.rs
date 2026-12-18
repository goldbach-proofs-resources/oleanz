//! `OLNZ\x01` versioned archive framing with integrity verification and
//! automatic raw fallback.

use crate::backend::{Backend, CodecDecoder, CodecEncoder};
use crate::error::{Error, Result};
use crate::io_bits::{put_uleb, Cursor};
use crate::transform::{self, TransformMode, NUM_STREAMS};
use sha2::{Digest, Sha256};

pub const MAGIC: &[u8; 4] = b"OLNZ";
pub const VERSION: u8 = 1;
pub const MAX_SEGMENTS: usize = 64;
pub const MAX_REFS: usize = 16;
pub const DEFAULT_MAX_EXPANDED_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB

const FLAG_HAS_EXCEPTIONS: u8 = 1 << 0;
const FLAG_PER_STREAM: u8 = 1 << 1;
const KNOWN_FLAGS: u8 = FLAG_HAS_EXCEPTIONS | FLAG_PER_STREAM;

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
}

impl ArchiveMode {
    fn to_u8(self) -> u8 {
        match self {
            ArchiveMode::RawFallback => 0,
            ArchiveMode::S11 => 1,
            ArchiveMode::S4 => 2,
        }
    }

    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(ArchiveMode::RawFallback),
            1 => Ok(ArchiveMode::S11),
            2 => Ok(ArchiveMode::S4),
            _ => Err(Error::UnsupportedMode(v)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ArchiveMode::RawFallback => "raw-fallback",
            ArchiveMode::S11 => "s11",
            ArchiveMode::S4 => "s4",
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
    pub refs: Vec<RefInfo>,
    pub segments: Vec<SegmentInfo>,
    pub total_orig_bytes: u64,
    pub archive_bytes: u64,
    pub streams: Vec<StreamStat>,
}

#[derive(Clone, Copy, Debug)]
pub struct CompressOptions {
    pub mode: TransformMode,
    pub backend: Backend,
    pub level: i32,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            mode: TransformMode::S11,
            backend: Backend::Zstd,
            level: Backend::Zstd.default_level(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DecompressOptions {
    pub max_expanded_bytes: u64,
    pub verify_checksum: bool,
}

impl Default for DecompressOptions {
    fn default() -> Self {
        Self {
            max_expanded_bytes: DEFAULT_MAX_EXPANDED_BYTES,
            verify_checksum: true,
        }
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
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

fn build_raw_archive(
    segs: &[SegmentInput<'_>],
    seg_infos: &[SegmentInfo],
    ref_infos: &[RefInfo],
    backend: Backend,
    encoder: &mut CodecEncoder,
) -> Result<Vec<u8>> {
    let total: usize = segs.iter().map(|s| s.data.len()).sum();
    let mut concat = Vec::with_capacity(total);
    for s in segs {
        concat.extend_from_slice(s.data);
    }
    let (used_backend, payload) = if backend == Backend::None || concat.is_empty() {
        (Backend::None, concat)
    } else {
        let comp = encoder.compress(&concat)?;
        if comp.len() < concat.len() {
            (backend, comp)
        } else {
            (Backend::None, concat)
        }
    };
    let mut out = Vec::with_capacity(16 + seg_infos.len() * 42 + ref_infos.len() * 40 + payload.len());
    write_header(&mut out, ArchiveMode::RawFallback, used_backend, 0, ref_infos, seg_infos);
    put_uleb(&mut out, payload.len() as u64);
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn compress_segments(
    segs: &[SegmentInput<'_>],
    refs: &[&[u8]],
    opts: CompressOptions,
) -> Result<Vec<u8>> {
    if segs.is_empty() {
        return Err(Error::InvalidArgument("at least one segment is required".into()));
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
    let total_raw: usize = segs.iter().map(|s| s.data.len()).sum();

    let mut encoder = CodecEncoder::new(opts.backend, opts.level)?;
    let raw_slices: Vec<&[u8]> = segs.iter().map(|s| s.data).collect();

    let transformed = transform::encode(&raw_slices, refs, opts.mode)?;
    let Some(enc) = transformed else {
        // Unsupported/non-standard-framed input: raw fallback requires no refs on decode.
        return build_raw_archive(segs, &seg_infos, &[], opts.backend, &mut encoder);
    };

    let mut raw_mask = 0u32;
    let mut comp_chunks: Vec<Vec<u8>> = Vec::with_capacity(NUM_STREAMS);
    for (i, s) in enc.streams.iter().enumerate() {
        if s.is_empty() {
            comp_chunks.push(Vec::new());
            continue;
        }
        if opts.backend == Backend::None || s.len() <= 16 {
            raw_mask |= 1u32 << i;
            comp_chunks.push(s.clone());
        } else {
            let c = encoder.compress(s)?;
            if c.len() < s.len() {
                comp_chunks.push(c);
            } else {
                raw_mask |= 1u32 << i;
                comp_chunks.push(s.clone());
            }
        }
    }

    let mut flags = FLAG_PER_STREAM;
    if enc.has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    let amode = match opts.mode {
        TransformMode::S11 => ArchiveMode::S11,
        TransformMode::S4 => ArchiveMode::S4,
    };
    let payload_sum: usize = comp_chunks.iter().map(|c| c.len()).sum();
    let mut out = Vec::with_capacity(256 + ref_infos.len() * 42 + seg_infos.len() * 42 + payload_sum);
    write_header(&mut out, amode, opts.backend, flags, &ref_infos, &seg_infos);
    out.push(NUM_STREAMS as u8);
    out.extend_from_slice(&raw_mask.to_le_bytes());
    for s in &enc.streams {
        put_uleb(&mut out, s.len() as u64);
    }
    for c in &comp_chunks {
        put_uleb(&mut out, c.len() as u64);
    }
    for c in &comp_chunks {
        out.extend_from_slice(c);
    }

    // For tiny files or poor ratios (< 2x), check whether raw fallback is smaller.
    if total_raw <= 16 * 1024 || out.len().saturating_mul(2) >= total_raw {
        let raw_arch = build_raw_archive(segs, &seg_infos, &[], opts.backend, &mut encoder)?;
        if raw_arch.len() <= out.len() {
            return Ok(raw_arch);
        }
    }
    Ok(out)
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

fn parse_header(archive: &[u8], c: &mut Cursor<'_>, max_expanded: Option<u64>) -> Result<ParsedHeader> {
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
            let comp_usize =
                usize::try_from(comp_len).map_err(|_| Error::CorruptData("comp_len overflow"))?;
            c.read_exact(comp_usize, "raw payload")?;
            c.finish()?;
            streams.push(StreamStat {
                index: 0,
                orig_len: hdr.total_orig_bytes,
                comp_len,
                stored_raw: hdr.backend == Backend::None,
            });
        }
        ArchiveMode::S11 | ArchiveMode::S4 => {
            if hdr.flags & FLAG_PER_STREAM == 0 {
                return Err(Error::CorruptData("missing FLAG_PER_STREAM"));
            }
            let ns = c.read_u8("n_streams")? as usize;
            if ns != NUM_STREAMS {
                return Err(Error::CorruptData("unexpected stream count"));
            }
            let raw_mask = c.read_u32_le("raw_stream_mask")?;
    if raw_mask >> NUM_STREAMS != 0 {
        return Err(Error::CorruptData("reserved raw_stream_mask bits set"));
    }
            let mut ol = [0u64; NUM_STREAMS];
            let mut cl = [0u64; NUM_STREAMS];
            for item in &mut ol {
                *item = c.read_uleb()?;
            }
            for item in &mut cl {
                *item = c.read_uleb()?;
            }
            for i in 0..NUM_STREAMS {
                let is_raw = (raw_mask >> i) & 1 != 0;
                if ol[i] == 0 && (is_raw || cl[i] != 0) {
                    return Err(Error::CorruptData("empty stream must have raw=0 and comp_len=0"));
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
        refs: hdr.refs,
        segments: hdr.segments,
        total_orig_bytes: hdr.total_orig_bytes,
        archive_bytes: archive.len() as u64,
        streams,
    })
}

pub fn decompress_segments(
    archive: &[u8],
    refs: &[&[u8]],
    opts: DecompressOptions,
) -> Result<Vec<DecodedSegment>> {
    let mut c = Cursor::new(archive);
    let hdr = parse_header(archive, &mut c, Some(opts.max_expanded_bytes))?;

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
        let total_usize = usize::try_from(hdr.total_orig_bytes)
            .map_err(|_| Error::CorruptData("total size overflow"))?;
        let mut dec = CodecDecoder::new(hdr.backend)?;
        let concat = dec.decompress_exact(comp_bytes, total_usize)?;
        let mut out = Vec::with_capacity(hdr.segments.len());
        let mut pos = 0usize;
        for (i, si) in hdr.segments.iter().enumerate() {
            let slen = usize::try_from(si.orig_len)
                .map_err(|_| Error::CorruptData("segment size overflow"))?;
            let data = concat[pos..pos + slen].to_vec();
            pos += slen;
            if opts.verify_checksum {
                let actual = sha256_bytes(&data);
                if actual != si.sha256 {
                    return Err(Error::ChecksumMismatch {
                        segment: i,
                        expected: si.sha256,
                        actual,
                    });
                }
            }
            out.push(DecodedSegment {
                kind: si.kind,
                data,
                sha256: si.sha256,
            });
        }
        return Ok(out);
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

    if hdr.flags & FLAG_PER_STREAM == 0 {
        return Err(Error::CorruptData("missing FLAG_PER_STREAM"));
    }
    let ns = c.read_u8("n_streams")? as usize;
    if ns != NUM_STREAMS {
        return Err(Error::CorruptData("unexpected stream count"));
    }
    let raw_mask = c.read_u32_le("raw_stream_mask")?;
    if raw_mask >> NUM_STREAMS != 0 {
        return Err(Error::CorruptData("reserved raw_stream_mask bits set"));
    }
    let mut ol = [0u64; NUM_STREAMS];
    let mut cl = [0u64; NUM_STREAMS];
    // Cap total uncompressed auxiliary streams relative to declared segment + ref sizes.
    let stream_budget = opts.max_expanded_bytes.min(
        hdr.total_orig_bytes
            .saturating_mul(4)
            .saturating_add(ref_total)
            .saturating_add(16 * 1024 * 1024),
    );
    let mut sum_ol = 0u64;
    for item in &mut ol {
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
    for item in &mut cl {
        *item = c.read_uleb()?;
    }
    let mut slices: [&[u8]; NUM_STREAMS] = [&[]; NUM_STREAMS];
    for i in 0..NUM_STREAMS {
        let len_u =
            usize::try_from(cl[i]).map_err(|_| Error::CorruptData("stream comp_len overflow"))?;
        slices[i] = c.read_exact(len_u, "stream payload")?;
    }
    c.finish()?;

    let mut dec = CodecDecoder::new(hdr.backend)?;
    let mut streams: [Vec<u8>; NUM_STREAMS] = std::array::from_fn(|_| Vec::new());
    for i in 0..NUM_STREAMS {
        let exp = usize::try_from(ol[i]).map_err(|_| Error::CorruptData("stream len overflow"))?;
        let is_raw = (raw_mask >> i) & 1 != 0;
        if exp == 0 && (is_raw || !slices[i].is_empty()) {
            return Err(Error::CorruptData("empty stream must have raw=0 and comp_len=0"));
        }
        if is_raw {
            if slices[i].len() != exp {
                return Err(Error::CorruptData("raw stream length mismatch"));
            }
            streams[i] = slices[i].to_vec();
        } else {
            streams[i] = dec.decompress_exact(slices[i], exp)?;
        }
    }

    let expected_lens: Vec<usize> = hdr
        .segments
        .iter()
        .map(|s| usize::try_from(s.orig_len).map_err(|_| Error::CorruptData("seg len overflow")))
        .collect::<Result<Vec<_>>>()?;
    let tmode = match hdr.mode {
        ArchiveMode::S11 => TransformMode::S11,
        ArchiveMode::S4 => TransformMode::S4,
        ArchiveMode::RawFallback => unreachable!(),
    };
    let has_exc = hdr.flags & FLAG_HAS_EXCEPTIONS != 0;
    let decoded = transform::decode(&streams, &expected_lens, refs, tmode, has_exc)?;

    let mut out = Vec::with_capacity(decoded.len());
    for (i, (data, si)) in decoded.into_iter().zip(hdr.segments.iter()).enumerate() {
        if opts.verify_checksum {
            let actual = sha256_bytes(&data);
            if actual != si.sha256 {
                return Err(Error::ChecksumMismatch {
                    segment: i,
                    expected: si.sha256,
                    actual,
                });
            }
        }
        out.push(DecodedSegment {
            kind: si.kind,
            data,
            sha256: si.sha256,
        });
    }
    Ok(out)
}

pub fn verify(archive: &[u8], refs: &[&[u8]], max_expanded_bytes: u64) -> Result<ArchiveInfo> {
    let info = inspect(archive)?;
    let _ = decompress_segments(
        archive,
        refs,
        DecompressOptions {
            max_expanded_bytes,
            verify_checksum: true,
        },
    )?;
    Ok(info)
}
