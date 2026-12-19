//! Adaptive, bounded-memory per-chunk codec for Lean 4 `TAG_MPZ` limb streams.
//!
//! Large `.olean` artifacts in computational Lean proofs often serialize huge
//! `Nat` (`mpz`) objects representing:
//!   1. Sparse / zero-padded bit-tables (50–99.9% zero blocks),
//!   2. Unsigned Kronecker-packed polynomials or fixed-bit-width tables with
//!      non-byte-aligned widths (e.g. 24, 25, 26, 30, 96 bits per slot), where
//!      guard/bias bits drift across byte boundaries and defeat byte-oriented
//!      compressors like `zstd`,
//!   3. Signed / two's-complement Kronecker-packed polynomials where positive
//!      (`000...`) and negative (`111...`) sign-extension bits appear 50/50
//!      marginally (`raw_H ≈ 1.0`) but collapse to pure zeros under adjacent-plane
//!      Gray-XOR (`plane[r] ^= plane[r + 1]`),
//!   4. High-entropy arithmetic products at the Shannon limit (`H ≈ 1.0 bit/bit`).
//!
//! This module encodes/decodes each `mpz` object in fixed 512 KiB chunks using:
//!   - A fast (<0.2 ms) per-chunk bit-slot & adjacent-bit-XOR entropy detector,
//!   - Cache-tiled (64-byte L1 line) zero-expansion SWAR bit-plane transpose
//!     (`BitPlane(B)` and `GrayBitPlane(B)`),
//!   - Instant zero-chunk elision (`AllZero`) and high-entropy zero-copy
//!     passthrough (`Raw`).
//! Peak working memory is bounded to ~1.5 MiB regardless of total `mpz` size.

use crate::backend::{Backend, CodecDecoder, CodecEncoder};
use crate::error::{Error, Result};
use crate::io_bits::{get_uleb, put_uleb, take_slice, take_u8};

pub const MPZ_ADAPTIVE_CHUNK_BYTES: usize = 512 * 1024;
/// Minimum single-MPZ limb size to apply chunked adaptive framing (smaller MPZs
/// inside an adaptive stream use a 1-byte `MODE_RAW` header + verbatim limbs).
pub const MPZ_SMALL_RAW_THRESHOLD: usize = 4096;
/// Minimum total/max MPZ bytes in a segment bundle before activating `FLAG_MPZ_ADAPTIVE`.
pub const MPZ_ADAPTIVE_MIN_TOTAL_BYTES: u64 = 64 * 1024;
pub const MPZ_ADAPTIVE_MIN_SINGLE_BYTES: usize = 32 * 1024;

const MODE_RAW: u8 = 0;
const MODE_ALL_ZERO: u8 = 1;
const MODE_BACKEND_PLAIN: u8 = 2;
const MODE_BACKEND_BITPLANE: u8 = 3;
const MODE_BACKEND_GRAY_BITPLANE: u8 = 4;

pub const MIN_BITPLANE_WIDTH: usize = 2;
pub const MAX_BITPLANE_WIDTH: usize = 128;

/// L1-friendly cache-line tile width (64 blocks = 64 contiguous bytes per plane).
const TILE_BLOCKS: usize = 64;

/// Candidate bit-widths scanned by the fast per-chunk detector.
const CANDIDATE_WIDTHS: &[usize] = &[
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 72, 80, 96, 120, 128,
];

/// Classic Hacker's Delight 8×8 bit-matrix transpose on a `u64` holding 8 rows of
/// 8 bits (`row k` in byte `k`). Self-inverse (`transpose_8x8(transpose_8x8(x)) == x`).
#[inline(always)]
fn transpose_8x8(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x = x ^ t ^ (t << 28);
    x
}

/// Read a little-endian `u64` from `buf` starting at `off`, zero-padding any
/// bytes past `buf.len()`.
#[inline(always)]
fn read_u64_padded(buf: &[u8], off: usize) -> u64 {
    if off + 8 <= buf.len() {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    } else if off < buf.len() {
        let mut tmp = [0u8; 8];
        let rem = buf.len() - off;
        tmp[..rem].copy_from_slice(&buf[off..]);
        u64::from_le_bytes(tmp)
    } else {
        0
    }
}

/// Extract `width` bits (`width <= 64`) starting at bit offset `bit_off` inside `block`.
#[inline(always)]
fn extract_bits_u64(block: &[u8], bit_off: usize, width: usize) -> u64 {
    let byte_off = bit_off >> 3;
    let shift = bit_off & 7;
    let mut lo = read_u64_padded(block, byte_off) >> shift;
    if shift != 0 && shift + width > 64 {
        let hi_byte = block.get(byte_off + 8).copied().unwrap_or(0) as u64;
        lo |= hi_byte << (64 - shift);
    }
    if width == 64 {
        lo
    } else {
        lo & ((1u64 << width) - 1)
    }
}

/// OR `width` bits (`width <= 64`) from `val` into `block` starting at bit offset `bit_off`.
/// Caller must ensure `block` is zero-initialized before packing all 8 words.
#[inline(always)]
fn deposit_bits_u64(block: &mut [u8], bit_off: usize, width: usize, val: u64) {
    let byte_off = bit_off >> 3;
    let shift = bit_off & 7;
    let masked = if width == 64 {
        val
    } else {
        val & ((1u64 << width) - 1)
    };
    let shifted = masked << shift;
    if byte_off + 8 <= block.len() {
        let cur = u64::from_le_bytes(block[byte_off..byte_off + 8].try_into().unwrap());
        block[byte_off..byte_off + 8].copy_from_slice(&(cur | shifted).to_le_bytes());
    } else {
        let bytes = shifted.to_le_bytes();
        let n_lo = block.len() - byte_off;
        for j in 0..n_lo {
            block[byte_off + j] |= bytes[j];
        }
    }
    if shift != 0 && shift + width > 64 {
        if let Some(dst) = block.get_mut(byte_off + 8) {
            *dst |= (masked >> (64 - shift)) as u8;
        }
    }
}

/// Cache-tiled zero-expansion forward bit-plane transpose for `2 <= width <= 128`.
///
/// Groups of 8 words of `width` bits occupy exactly `width` bytes. For `n_blocks = src.len() / width`,
/// output contains `width` contiguous bit-planes of `n_blocks` bytes each, followed by verbatim
/// `src.len() % width` tail bytes. Tiling in 64-block cache lines prevents L1 4K-aliasing misses
/// when `width` is large (e.g. 32, 64, 128).
pub fn bitplane_forward(src: &[u8], width: usize, out: &mut Vec<u8>) {
    debug_assert!((MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width));
    out.clear();
    out.resize(src.len(), 0);
    let n_blocks = src.len() / width;
    let main_len = n_blocks * width;
    if n_blocks == 0 {
        out.copy_from_slice(src);
        return;
    }

    // L1-resident tile buffer (8 KiB max): tile[plane][0..TILE_BLOCKS]
    let mut tile = [[0u8; TILE_BLOCKS]; MAX_BITPLANE_WIDTH];

    if width <= 64 {
        let n_groups = (width + 7) >> 3;
        let mut bi0 = 0usize;
        while bi0 < n_blocks {
            let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
            for ti in 0..tlen {
                let blk = &src[(bi0 + ti) * width..(bi0 + ti + 1) * width];
                let mut words = [0u64; 8];
                for k in 0..8 {
                    words[k] = extract_bits_u64(blk, k * width, width);
                }
                for g in 0..n_groups {
                    let shift = g * 8;
                    let packed = u64::from_le_bytes([
                        (words[0] >> shift) as u8,
                        (words[1] >> shift) as u8,
                        (words[2] >> shift) as u8,
                        (words[3] >> shift) as u8,
                        (words[4] >> shift) as u8,
                        (words[5] >> shift) as u8,
                        (words[6] >> shift) as u8,
                        (words[7] >> shift) as u8,
                    ]);
                    let tr = transpose_8x8(packed).to_le_bytes();
                    let planes_in_group = (width - shift).min(8);
                    for m in 0..planes_in_group {
                        tile[shift + m][ti] = tr[m];
                    }
                }
            }
            for r in 0..width {
                let dst_off = r * n_blocks + bi0;
                out[dst_off..dst_off + tlen].copy_from_slice(&tile[r][..tlen]);
            }
            bi0 += tlen;
        }
    } else {
        let hi_w = width - 64;
        let hi_groups = (hi_w + 7) >> 3;
        let mut bi0 = 0usize;
        while bi0 < n_blocks {
            let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
            for ti in 0..tlen {
                let blk = &src[(bi0 + ti) * width..(bi0 + ti + 1) * width];
                let mut lo = [0u64; 8];
                let mut hi = [0u64; 8];
                for k in 0..8 {
                    let off = k * width;
                    lo[k] = extract_bits_u64(blk, off, 64);
                    hi[k] = extract_bits_u64(blk, off + 64, hi_w);
                }
                for g in 0..8 {
                    let shift = g * 8;
                    let packed = u64::from_le_bytes([
                        (lo[0] >> shift) as u8,
                        (lo[1] >> shift) as u8,
                        (lo[2] >> shift) as u8,
                        (lo[3] >> shift) as u8,
                        (lo[4] >> shift) as u8,
                        (lo[5] >> shift) as u8,
                        (lo[6] >> shift) as u8,
                        (lo[7] >> shift) as u8,
                    ]);
                    let tr = transpose_8x8(packed).to_le_bytes();
                    for m in 0..8 {
                        tile[shift + m][ti] = tr[m];
                    }
                }
                for g in 0..hi_groups {
                    let shift = g * 8;
                    let packed = u64::from_le_bytes([
                        (hi[0] >> shift) as u8,
                        (hi[1] >> shift) as u8,
                        (hi[2] >> shift) as u8,
                        (hi[3] >> shift) as u8,
                        (hi[4] >> shift) as u8,
                        (hi[5] >> shift) as u8,
                        (hi[6] >> shift) as u8,
                        (hi[7] >> shift) as u8,
                    ]);
                    let tr = transpose_8x8(packed).to_le_bytes();
                    let planes_in_group = (hi_w - shift).min(8);
                    for m in 0..planes_in_group {
                        tile[64 + shift + m][ti] = tr[m];
                    }
                }
            }
            for r in 0..width {
                let dst_off = r * n_blocks + bi0;
                out[dst_off..dst_off + tlen].copy_from_slice(&tile[r][..tlen]);
            }
            bi0 += tlen;
        }
    }

    if main_len < src.len() {
        out[main_len..].copy_from_slice(&src[main_len..]);
    }
}

/// Apply reversible adjacent-plane Gray XOR (`plane[r] ^= plane[r + 1]` for `r in 0..width-1`)
/// in-place on the output of [`bitplane_forward`]. Turns both positive (`000...`) and negative
/// (`111...`) two's-complement sign-extension planes into pure `0x00` planes regardless of phase!
pub fn gray_xor_planes_forward(planes: &mut [u8], width: usize) {
    let n_blocks = planes.len() / width;
    if n_blocks == 0 || width < 2 {
        return;
    }
    for r in 0..(width - 1) {
        let (left, right) = planes.split_at_mut((r + 1) * n_blocks);
        let dst = &mut left[r * n_blocks..(r + 1) * n_blocks];
        let nxt = &right[..n_blocks];
        for (a, &b) in dst.iter_mut().zip(nxt.iter()) {
            *a ^= b;
        }
    }
}

/// Exact inverse of [`gray_xor_planes_forward`] in-place (`r` descending from `width-2` to `0`).
pub fn gray_xor_planes_inverse(planes: &mut [u8], width: usize) {
    let n_blocks = planes.len() / width;
    if n_blocks == 0 || width < 2 {
        return;
    }
    for r in (0..(width - 1)).rev() {
        let (left, right) = planes.split_at_mut((r + 1) * n_blocks);
        let dst = &mut left[r * n_blocks..(r + 1) * n_blocks];
        let nxt = &right[..n_blocks];
        for (a, &b) in dst.iter_mut().zip(nxt.iter()) {
            *a ^= b;
        }
    }
}

/// Cache-tiled exact inverse of [`bitplane_forward`], appending `src.len()` restored bytes to `out`.
pub fn bitplane_inverse_append(src: &[u8], width: usize, out: &mut Vec<u8>) {
    debug_assert!((MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width));
    let base = out.len();
    out.resize(base + src.len(), 0);
    let dst = &mut out[base..];
    let n_blocks = src.len() / width;
    let main_len = n_blocks * width;
    if n_blocks == 0 {
        dst.copy_from_slice(src);
        return;
    }

    let mut tile = [[0u8; TILE_BLOCKS]; MAX_BITPLANE_WIDTH];

    if width <= 64 {
        let n_groups = (width + 7) >> 3;
        let mut bi0 = 0usize;
        while bi0 < n_blocks {
            let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
            for r in 0..width {
                let src_off = r * n_blocks + bi0;
                tile[r][..tlen].copy_from_slice(&src[src_off..src_off + tlen]);
            }
            for ti in 0..tlen {
                let mut words = [0u64; 8];
                for g in 0..n_groups {
                    let shift = g * 8;
                    let planes_in_group = (width - shift).min(8);
                    let mut rows = [0u8; 8];
                    for m in 0..planes_in_group {
                        rows[m] = tile[shift + m][ti];
                    }
                    let tr = transpose_8x8(u64::from_le_bytes(rows)).to_le_bytes();
                    for k in 0..8 {
                        words[k] |= (tr[k] as u64) << shift;
                    }
                }
                let blk = &mut dst[(bi0 + ti) * width..(bi0 + ti + 1) * width];
                for k in 0..8 {
                    deposit_bits_u64(blk, k * width, width, words[k]);
                }
            }
            bi0 += tlen;
        }
    } else {
        let hi_w = width - 64;
        let hi_groups = (hi_w + 7) >> 3;
        let mut bi0 = 0usize;
        while bi0 < n_blocks {
            let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
            for r in 0..width {
                let src_off = r * n_blocks + bi0;
                tile[r][..tlen].copy_from_slice(&src[src_off..src_off + tlen]);
            }
            for ti in 0..tlen {
                let mut lo = [0u64; 8];
                let mut hi = [0u64; 8];
                for g in 0..8 {
                    let shift = g * 8;
                    let rows = [
                        tile[shift][ti],
                        tile[shift + 1][ti],
                        tile[shift + 2][ti],
                        tile[shift + 3][ti],
                        tile[shift + 4][ti],
                        tile[shift + 5][ti],
                        tile[shift + 6][ti],
                        tile[shift + 7][ti],
                    ];
                    let tr = transpose_8x8(u64::from_le_bytes(rows)).to_le_bytes();
                    for k in 0..8 {
                        lo[k] |= (tr[k] as u64) << shift;
                    }
                }
                for g in 0..hi_groups {
                    let shift = g * 8;
                    let planes_in_group = (hi_w - shift).min(8);
                    let mut rows = [0u8; 8];
                    for m in 0..planes_in_group {
                        rows[m] = tile[64 + shift + m][ti];
                    }
                    let tr = transpose_8x8(u64::from_le_bytes(rows)).to_le_bytes();
                    for k in 0..8 {
                        hi[k] |= (tr[k] as u64) << shift;
                    }
                }
                let blk = &mut dst[(bi0 + ti) * width..(bi0 + ti + 1) * width];
                for k in 0..8 {
                    let off = k * width;
                    deposit_bits_u64(blk, off, 64, lo[k]);
                    deposit_bits_u64(blk, off + 64, hi_w, hi[k]);
                }
            }
            bi0 += tlen;
        }
    }

    if main_len < src.len() {
        dst[main_len..].copy_from_slice(&src[main_len..]);
    }
}

#[inline(always)]
fn h2(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        0.0
    } else {
        -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
    }
}

/// Fast byte-level Shannon entropy in `[0.0, 8.0]` on a small probe slice.
fn byte_entropy(probe: &[u8]) -> f64 {
    if probe.is_empty() {
        return 0.0;
    }
    let mut hist = [0u32; 256];
    for &b in probe {
        hist[b as usize] += 1;
    }
    let n = probe.len() as f64;
    let mut h = 0.0;
    for &c in &hist {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Scan `chunk` in 4 KiB blocks for all-zero short-circuit and densest 16 KiB probe.
fn find_dense_probe(chunk: &[u8], win_len: usize) -> (&[u8], bool, usize) {
    let mut total_nonzero = 0usize;
    const BLK: usize = 4096;
    let mut best_off = 0usize;
    let mut best_nz = 0usize;
    let mut off = 0usize;
    while off < chunk.len() {
        let end = (off + BLK).min(chunk.len());
        let nz = chunk[off..end].iter().filter(|&&b| b != 0).count();
        total_nonzero += nz;
        if nz > best_nz {
            best_nz = nz;
            best_off = off;
        }
        off = end;
    }
    if total_nonzero == 0 {
        return (&[], true, 0);
    }
    let wlen = win_len.min(chunk.len());
    let start = best_off.min(chunk.len() - wlen);
    (&chunk[start..start + wlen], false, total_nonzero)
}

#[derive(Clone, Copy, Debug)]
struct BitPlaneCandidate {
    width: usize,
    prefer_gray: bool,
}

/// Scan `probe` (up to 1024 bytes = 8192 bits) for BOTH raw bit-slot periodicity
/// (unsigned/biased Kronecker packing) AND adjacent-bit-XOR periodicity
/// (signed two's-complement Kronecker packing where `000...` and `111...` sign
/// extensions look 50/50 marginally but vanish under adjacent XOR!).
fn detect_bitplane_candidate(probe: &[u8]) -> Option<BitPlaneCandidate> {
    let nbytes = probe.len().min(1024);
    if nbytes < 256 {
        return None;
    }
    let sample = &probe[..nbytes];
    let nb = nbytes * 8;
    let mut raw_bits = [0u8; 8192];
    let mut dif_bits = [0u8; 8192];
    let mut raw_ones = 0u32;
    let mut dif_ones = 0u32;
    let mut prev_bit = 0u8;
    for (i, &byte) in sample.iter().enumerate() {
        raw_ones += byte.count_ones();
        let base = i * 8;
        for k in 0..8 {
            let b = (byte >> k) & 1;
            raw_bits[base + k] = b;
            let d = b ^ prev_bit;
            dif_bits[base + k] = d;
            dif_ones += d as u32;
            prev_bit = b;
        }
    }
    let base_raw = h2(raw_ones as f64 / nb as f64);
    let base_dif = h2(dif_ones as f64 / nb as f64);
    if base_raw < 0.05 && base_dif < 0.05 {
        return None;
    }

    let mut min_raw = base_raw;
    let mut min_dif = base_dif;
    let mut raw_scores = [(0usize, 1.0f64); CANDIDATE_WIDTHS.len()];
    let mut dif_scores = [(0usize, 1.0f64); CANDIDATE_WIDTHS.len()];

    for (ci, &w) in CANDIDATE_WIDTHS.iter().enumerate() {
        let full_words = nb / w;
        if full_words < 16 {
            raw_scores[ci] = (w, base_raw);
            dif_scores[ci] = (w, base_dif);
            continue;
        }
        let mut r_cnt = [0u16; MAX_BITPLANE_WIDTH];
        let mut d_cnt = [0u16; MAX_BITPLANE_WIDTH];
        let used_bits = full_words * w;
        let mut pos = 0usize;
        while pos < used_bits {
            let rrow = &raw_bits[pos..pos + w];
            let drow = &dif_bits[pos..pos + w];
            for r in 0..w {
                r_cnt[r] += rrow[r] as u16;
                d_cnt[r] += drow[r] as u16;
            }
            pos += w;
        }
        let inv_fw = 1.0 / full_words as f64;
        let mut sum_r = 0.0;
        let mut sum_d = 0.0;
        for r in 0..w {
            sum_r += h2(r_cnt[r] as f64 * inv_fw);
            sum_d += h2(d_cnt[r] as f64 * inv_fw);
        }
        let mr = sum_r / w as f64;
        let md = sum_d / w as f64;
        raw_scores[ci] = (w, mr);
        dif_scores[ci] = (w, md);
        if mr < min_raw {
            min_raw = mr;
        }
        if md < min_dif {
            min_dif = md;
        }
    }

    let raw_gain = base_raw - min_raw;
    let dif_gain = base_dif - min_dif;
    let raw_ok = min_raw < 0.88 && raw_gain >= 0.09;
    let dif_ok = min_dif < 0.88 && dif_gain >= 0.09;

    if !raw_ok && !dif_ok {
        return None;
    }

    // Prefer Gray when diff-bit entropy drop clearly beats raw-bit drop (signed two's-complement!).
    let prefer_gray = dif_ok && (!raw_ok || min_dif + 0.04 < min_raw);
    if prefer_gray {
        for &(w, h) in &dif_scores {
            if h <= min_dif + 0.018 {
                return Some(BitPlaneCandidate {
                    width: w,
                    prefer_gray: true,
                });
            }
        }
    } else {
        for &(w, h) in &raw_scores {
            if h <= min_raw + 0.018 {
                return Some(BitPlaneCandidate {
                    width: w,
                    prefer_gray: false,
                });
            }
        }
    }
    None
}

pub struct MpzEncoder {
    backend: Backend,
    level: i32,
    zstd_main: Option<zstd::bulk::Compressor<'static>>,
    zstd_probe: Option<zstd::bulk::Compressor<'static>>,
    scratch_transform: Vec<u8>,
    scratch_probe_tr: Vec<u8>,
    scratch_comp: Vec<u8>,
    scratch_probe_c: Vec<u8>,
}

impl MpzEncoder {
    pub fn new(backend: Backend, level: i32) -> Result<Self> {
        let (zstd_main, zstd_probe) = if backend == Backend::Zstd {
            let lvl = level.clamp(1, 22);
            let main = zstd::bulk::Compressor::new(lvl)
                .map_err(|e| Error::Codec(format!("zstd mpz init: {e}")))?;
            let probe = zstd::bulk::Compressor::new(1)
                .map_err(|e| Error::Codec(format!("zstd probe init: {e}")))?;
            (Some(main), Some(probe))
        } else {
            (None, None)
        };
        Ok(Self {
            backend,
            level,
            zstd_main,
            zstd_probe,
            scratch_transform: Vec::new(),
            scratch_probe_tr: Vec::new(),
            scratch_comp: Vec::new(),
            scratch_probe_c: Vec::new(),
        })
    }

    fn compress_into_buf(&mut self, data: &[u8], dst: &mut Vec<u8>) -> Result<()> {
        dst.clear();
        match self.backend {
            Backend::None => {
                dst.extend_from_slice(data);
                Ok(())
            }
            Backend::Zstd => {
                let bound = zstd::zstd_safe::compress_bound(data.len());
                if dst.capacity() < bound {
                    dst.reserve(bound);
                }
                let n = self
                    .zstd_main
                    .as_mut()
                    .expect("zstd main compressor initialized")
                    .compress_to_buffer(data, dst)
                    .map_err(|e| Error::Codec(format!("zstd mpz compress: {e}")))?;
                debug_assert_eq!(dst.len(), n);
                Ok(())
            }
            Backend::Xz => {
                let mut enc = CodecEncoder::new(Backend::Xz, self.level)?;
                let c = enc.compress(data)?;
                dst.extend_from_slice(&c);
                Ok(())
            }
        }
    }

    fn probe_zstd1_len(&mut self, data: &[u8]) -> Result<usize> {
        if let Some(ref mut zp) = self.zstd_probe {
            self.scratch_probe_c.clear();
            let bound = zstd::zstd_safe::compress_bound(data.len());
            if self.scratch_probe_c.capacity() < bound {
                self.scratch_probe_c.reserve(bound);
            }
            let n = zp
                .compress_to_buffer(data, &mut self.scratch_probe_c)
                .map_err(|e| Error::Codec(format!("zstd probe compress: {e}")))?;
            Ok(n)
        } else {
            Ok(data.len())
        }
    }

    /// Encode one Lean `TAG_MPZ` object (`meta8` + `limbs`) directly into `out`
    /// without creating an intermediate uncompressed whole-file `mpz` buffer.
    pub fn encode_mpz(&mut self, out: &mut Vec<u8>, meta8: &[u8], limbs: &[u8]) -> Result<()> {
        out.extend_from_slice(meta8);
        if limbs.is_empty() {
            return Ok(());
        }
        if limbs.len() < MPZ_SMALL_RAW_THRESHOLD || self.backend == Backend::None {
            out.push(MODE_RAW);
            out.extend_from_slice(limbs);
            return Ok(());
        }

        let mut off = 0usize;
        while off < limbs.len() {
            let end = (off + MPZ_ADAPTIVE_CHUNK_BYTES).min(limbs.len());
            let chunk = &limbs[off..end];
            self.encode_chunk(out, chunk)?;
            off = end;
        }
        Ok(())
    }

    fn encode_chunk(&mut self, out: &mut Vec<u8>, chunk: &[u8]) -> Result<()> {
        // 1. Scan 4 KiB blocks for all-zero short-circuit and densest 16 KiB probe.
        let (probe, all_zero, total_nonzero) = find_dense_probe(chunk, 16 * 1024);
        if all_zero {
            out.push(MODE_ALL_ZERO);
            return Ok(());
        }

        // 2. Detect unsigned OR signed (Gray-XOR) periodic fixed bit-width structure.
        if let Some(cand) = detect_bitplane_candidate(probe) {
            let width = cand.width;
            // Quick probe bake-off on the 16 KiB dense slice (~0.1 ms) comparing
            // plain vs BitPlane(width) vs GrayBitPlane(width) so we pick the true winner!
            let chosen_mode: Option<u8> = if self.backend == Backend::Zstd && chunk.len() >= 32 * 1024 {
                let p_plain = self.probe_zstd1_len(probe)?;
                let mut probe_tr = std::mem::take(&mut self.scratch_probe_tr);
                bitplane_forward(probe, width, &mut probe_tr);
                let p_bp = self.probe_zstd1_len(&probe_tr)?;
                gray_xor_planes_forward(&mut probe_tr, width);
                let p_gray = self.probe_zstd1_len(&probe_tr)?;
                self.scratch_probe_tr = probe_tr;

                let (best_len, best_mode) = if p_gray < p_bp {
                    (p_gray, MODE_BACKEND_GRAY_BITPLANE)
                } else {
                    (p_bp, MODE_BACKEND_BITPLANE)
                };
                if best_len + (p_plain / 50) < p_plain {
                    Some(best_mode)
                } else {
                    None
                }
            } else {
                Some(if cand.prefer_gray {
                    MODE_BACKEND_GRAY_BITPLANE
                } else {
                    MODE_BACKEND_BITPLANE
                })
            };

            if let Some(mode) = chosen_mode {
                let mut tr_buf = std::mem::take(&mut self.scratch_transform);
                bitplane_forward(chunk, width, &mut tr_buf);
                if mode == MODE_BACKEND_GRAY_BITPLANE {
                    gray_xor_planes_forward(&mut tr_buf, width);
                }
                let mut comp_buf = std::mem::take(&mut self.scratch_comp);
                let res = self.compress_into_buf(&tr_buf, &mut comp_buf);
                self.scratch_transform = tr_buf;
                res?;
                if comp_buf.len() + 4 < chunk.len() {
                    out.push(mode);
                    out.push(width as u8);
                    put_uleb(out, comp_buf.len() as u64);
                    out.extend_from_slice(&comp_buf);
                    self.scratch_comp = comp_buf;
                    return Ok(());
                }
                self.scratch_comp = comp_buf;
            }
        }

        // 3. Fast high-entropy short-circuit (zero-copy RAW passthrough):
        if self.backend == Backend::Zstd && total_nonzero * 100 >= chunk.len() * 97 {
            let h_byte = byte_entropy(&probe[..probe.len().min(4096)]);
            if h_byte > 7.82 {
                let p_len = self.probe_zstd1_len(probe)?;
                if p_len * 100 >= probe.len() * 98 {
                    out.push(MODE_RAW);
                    out.extend_from_slice(chunk);
                    return Ok(());
                }
            }
        }

        // 4. Default: compress chunk with backend; fall back to RAW if non-shrinking.
        let mut comp_buf = std::mem::take(&mut self.scratch_comp);
        let res = self.compress_into_buf(chunk, &mut comp_buf);
        if let Err(e) = res {
            self.scratch_comp = comp_buf;
            return Err(e);
        }
        if comp_buf.len() + 3 < chunk.len() {
            out.push(MODE_BACKEND_PLAIN);
            put_uleb(out, comp_buf.len() as u64);
            out.extend_from_slice(&comp_buf);
        } else {
            out.push(MODE_RAW);
            out.extend_from_slice(chunk);
        }
        self.scratch_comp = comp_buf;
        Ok(())
    }
}

pub struct MpzDecoder {
    dec: CodecDecoder,
    scratch: Vec<u8>,
}

impl MpzDecoder {
    pub fn new(backend: Backend) -> Result<Self> {
        Ok(Self {
            dec: CodecDecoder::new(backend)?,
            scratch: Vec::new(),
        })
    }

    /// Decode one adaptive `TAG_MPZ`'s limbs (`limb_bytes` bytes) from `src[*pos..]`
    /// directly into `out`, using at most `MPZ_ADAPTIVE_CHUNK_BYTES` scratch memory.
    pub fn decode_limbs_into(
        &mut self,
        src: &[u8],
        pos: &mut usize,
        limb_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if limb_bytes == 0 {
            return Ok(());
        }
        if limb_bytes < MPZ_SMALL_RAW_THRESHOLD {
            let mode = take_u8(src, pos, "mpz.small_mode")?;
            if mode != MODE_RAW {
                return Err(Error::CorruptData("small adaptive mpz must use raw mode"));
            }
            let raw = take_slice(src, pos, limb_bytes, "mpz.small_raw")?;
            out.extend_from_slice(raw);
            return Ok(());
        }

        let mut remaining = limb_bytes;
        while remaining > 0 {
            let chunk_len = remaining.min(MPZ_ADAPTIVE_CHUNK_BYTES);
            let mode = take_u8(src, pos, "mpz.chunk_mode")?;
            match mode {
                MODE_RAW => {
                    let raw = take_slice(src, pos, chunk_len, "mpz.chunk_raw")?;
                    out.extend_from_slice(raw);
                }
                MODE_ALL_ZERO => {
                    out.resize(out.len() + chunk_len, 0);
                }
                MODE_BACKEND_PLAIN => {
                    let clen = usize::try_from(get_uleb(src, pos)?)
                        .map_err(|_| Error::CorruptData("mpz chunk comp_len overflow"))?;
                    let comp = take_slice(src, pos, clen, "mpz.chunk_plain")?;
                    self.dec.decompress_exact_append(comp, chunk_len, out)?;
                }
                MODE_BACKEND_BITPLANE | MODE_BACKEND_GRAY_BITPLANE => {
                    let width = take_u8(src, pos, "mpz.bitplane_width")? as usize;
                    if !(MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width) {
                        return Err(Error::CorruptData("invalid mpz bit-plane width"));
                    }
                    let clen = usize::try_from(get_uleb(src, pos)?)
                        .map_err(|_| Error::CorruptData("mpz bitplane comp_len overflow"))?;
                    let comp = take_slice(src, pos, clen, "mpz.chunk_bitplane")?;
                    self.scratch.clear();
                    self.dec
                        .decompress_exact_append(comp, chunk_len, &mut self.scratch)?;
                    if mode == MODE_BACKEND_GRAY_BITPLANE {
                        gray_xor_planes_inverse(&mut self.scratch, width);
                    }
                    bitplane_inverse_append(&self.scratch, width, out);
                }
                _ => return Err(Error::CorruptData("unknown mpz adaptive chunk mode")),
            }
            remaining -= chunk_len;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_8x8_is_exact_involution() {
        let mut x = 0x0123_4567_89ab_cdefu64;
        for _ in 0..1000 {
            let t = transpose_8x8(x);
            assert_eq!(transpose_8x8(t), x);
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        }
    }

    #[test]
    fn bitplane_and_gray_roundtrip_all_widths_and_edge_lengths() {
        let mut rng = 0xdead_beef_1234_5678u64;
        let mut next_byte = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 56) as u8
        };
        let mut fwd = Vec::new();
        let mut inv = Vec::new();
        for width in MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH {
            for &len in &[0, 1, 7, width - 1, width, width + 1, width * 65 + 5, 1024] {
                let src: Vec<u8> = (0..len).map(|_| next_byte()).collect();
                bitplane_forward(&src, width, &mut fwd);
                assert_eq!(fwd.len(), src.len());
                // Also test Gray-XOR forward + inverse roundtrip
                gray_xor_planes_forward(&mut fwd, width);
                gray_xor_planes_inverse(&mut fwd, width);
                inv.clear();
                bitplane_inverse_append(&fwd, width, &mut inv);
                assert_eq!(inv, src, "mismatch for width={width} len={len}");
            }
        }
    }

    #[test]
    fn adaptive_mpz_detects_unsigned_and_signed_kronecker() {
        // 1. Unsigned 26-bit Kronecker (16 payload bits + 10 guard 0-bits)
        let width = 26usize;
        let n_words = (256 * 1024 * 8) / width;
        let mut limbs = vec![0u8; ((n_words * width + 7) / 8 + 7) & !7];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for i in 0..n_words {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let val = (rng >> 48) & 0xffff;
            deposit_bits_u64(&mut limbs, i * width, width, val);
        }
        let mut enc = MpzEncoder::new(Backend::Zstd, 4).unwrap();
        let mut stream = Vec::new();
        enc.encode_mpz(&mut stream, &[0u8; 8], &limbs).unwrap();
        let plain_zstd = zstd::bulk::compress(&limbs, 4).unwrap();
        assert!(
            stream.len() < plain_zstd.len() * 85 / 100,
            "unsigned 26b: expected {} < 85% of {}",
            stream.len(),
            plain_zstd.len()
        );
        let mut dec = MpzDecoder::new(Backend::Zstd).unwrap();
        let mut pos = 8;
        let mut restored = Vec::new();
        dec.decode_limbs_into(&stream, &mut pos, limbs.len(), &mut restored)
            .unwrap();
        assert_eq!(pos, stream.len());
        assert_eq!(restored, limbs);

        // 2. Signed 24-bit two's-complement Kronecker with variable magnitudes (real-world polynomial
        //    distribution: small-to-medium positive/negative coeffs so adjacent upper planes are ~90%
        //    correlated rather than 100% identical -> Gray-XOR strictly beats plain BitPlane!)
        let swidth = 24usize;
        let sn = (256 * 1024 * 8) / swidth;
        let mut slimbs = vec![0u8; ((sn * swidth + 7) / 8 + 7) & !7];
        for i in 0..sn {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits_used = 10 + ((rng >> 44) % 9) as usize; // 10..=18 bits of magnitude
            let mag = (rng >> (64 - bits_used)) & ((1u64 << bits_used) - 1);
            let neg = (rng >> 43) & 1 != 0;
            let val = if neg {
                (1u64 << swidth).wrapping_sub(mag + 1) & ((1u64 << swidth) - 1)
            } else {
                mag
            };
            deposit_bits_u64(&mut slimbs, i * swidth, swidth, val);
        }
        let mut sstream = Vec::new();
        enc.encode_mpz(&mut sstream, &[0u8; 8], &slimbs).unwrap();
        assert_eq!(
            sstream[8], MODE_BACKEND_GRAY_BITPLANE,
            "expected variable-magnitude signed 24b to pick GRAY_BITPLANE"
        );
        let splain = zstd::bulk::compress(&slimbs, 4).unwrap();
        assert!(
            sstream.len() < splain.len() * 92 / 100,
            "signed 24b: expected {} < 92% of {}",
            sstream.len(),
            splain.len()
        );
        let mut pos2 = 8;
        let mut srestored = Vec::new();
        dec.decode_limbs_into(&sstream, &mut pos2, slimbs.len(), &mut srestored)
            .unwrap();
        assert_eq!(pos2, sstream.len());
        assert_eq!(srestored, slimbs);
    }

    #[test]
    fn adaptive_mpz_raw_passthrough_and_all_zero_roundtrip() {
        let mut enc = MpzEncoder::new(Backend::Zstd, 4).unwrap();
        let mut dec = MpzDecoder::new(Backend::Zstd).unwrap();

        let zeros = vec![0u8; 1024 * 1024];
        let mut s_z = Vec::new();
        enc.encode_mpz(&mut s_z, &[0u8; 8], &zeros).unwrap();
        assert!(s_z.len() <= 16);
        let mut pos = 8;
        let mut out_z = Vec::new();
        dec.decode_limbs_into(&s_z, &mut pos, zeros.len(), &mut out_z).unwrap();
        assert_eq!(pos, s_z.len());
        assert_eq!(out_z, zeros);

        let mut rng = 0xcafe_babe_dead_f00du64;
        let rand: Vec<u8> = (0..600 * 1024)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng as u8
            })
            .collect();
        let mut s_r = Vec::new();
        enc.encode_mpz(&mut s_r, &[0u8; 8], &rand).unwrap();
        assert_eq!(s_r[8], MODE_RAW);
        let mut pos = 8;
        let mut out_r = Vec::new();
        dec.decode_limbs_into(&s_r, &mut pos, rand.len(), &mut out_r).unwrap();
        assert_eq!(pos, s_r.len());
        assert_eq!(out_r, rand);
    }
}
