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
//!
//! Peak working memory is bounded to ~1.5 MiB regardless of total `mpz` size.

use crate::backend::{Backend, CodecDecoder, CodecEncoder};
use crate::error::{Error, Result};
use crate::io_bits::{get_uleb, put_uleb, take_slice, take_u8};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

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
const MODE_BACKEND_SEL_GRAY_BITPLANE: u8 = 5;
const MODE_PCO: u8 = 6;
const MODE_BACKEND_BITSPLIT: u8 = 7;

const PCO_KIND_U64: u8 = 0;
const PCO_KIND_I64: u8 = 1;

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

/// AVX2 4-block parallel 8×8 bit-plane forward transpose (`width <= 64`).
/// Uses `_mm256_movemask_epi8` + `_mm256_add_epi8` (4.4×–5.8× faster than scalar SWAR).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn bitplane_forward_avx2(src: &[u8], width: usize, out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n_blocks = src.len() / width;
    let main_len = n_blocks * width;
    let mut tile = [[0u8; TILE_BLOCKS]; 64];
    let n_groups = (width + 7) >> 3;
    let mut bi0 = 0usize;
    while bi0 < n_blocks {
        let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
        let mut ti = 0usize;
        if width == 24 {
            while ti + 4 <= tlen {
                let mut b0 = [0u8; 32];
                let mut b1 = [0u8; 32];
                let mut b2 = [0u8; 32];
                for j in 0..4 {
                    let blk = &src[(bi0 + ti + j) * 24..(bi0 + ti + j + 1) * 24];
                    for k in 0..8 {
                        b0[j * 8 + k] = blk[k * 3];
                        b1[j * 8 + k] = blk[k * 3 + 1];
                        b2[j * 8 + k] = blk[k * 3 + 2];
                    }
                }
                for (lane, arr) in [(0usize, &b0), (8usize, &b1), (16usize, &b2)] {
                    let mut v = _mm256_loadu_si256(arr.as_ptr() as *const __m256i);
                    for bit in (0..8).rev() {
                        let m = (_mm256_movemask_epi8(v) as u32).to_le_bytes();
                        tile[lane + bit][ti..ti + 4].copy_from_slice(&m);
                        v = _mm256_add_epi8(v, v);
                    }
                }
                ti += 4;
            }
        } else {
            while ti + 4 <= tlen {
                let mut words = [[0u64; 8]; 4];
                for j in 0..4 {
                    let blk = &src[(bi0 + ti + j) * width..(bi0 + ti + j + 1) * width];
                    for k in 0..8 {
                        words[j][k] = extract_bits_u64(blk, k * width, width);
                    }
                }
                for g in 0..n_groups {
                    let shift = g * 8;
                    let mut arr = [0u8; 32];
                    for j in 0..4 {
                        for k in 0..8 {
                            arr[j * 8 + k] = (words[j][k] >> shift) as u8;
                        }
                    }
                    let mut v = _mm256_loadu_si256(arr.as_ptr() as *const __m256i);
                    let lim = (width - shift).min(8);
                    for bit in (0..8).rev() {
                        if bit < lim {
                            let m = (_mm256_movemask_epi8(v) as u32).to_le_bytes();
                            tile[shift + bit][ti..ti + 4].copy_from_slice(&m);
                        }
                        v = _mm256_add_epi8(v, v);
                    }
                }
                ti += 4;
            }
        }
        while ti < tlen {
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
                let lim = (width - shift).min(8);
                for m in 0..lim {
                    tile[shift + m][ti] = tr[m];
                }
            }
            ti += 1;
        }
        for r in 0..width {
            let dst_off = r * n_blocks + bi0;
            out[dst_off..dst_off + tlen].copy_from_slice(&tile[r][..tlen]);
        }
        bi0 += tlen;
    }
    if main_len < src.len() {
        out[main_len..].copy_from_slice(&src[main_len..]);
    }
}

/// Cache-tiled zero-expansion forward bit-plane transpose for `2 <= width <= 128`.
///
/// Groups of 8 words of `width` bits occupy exactly `width` bytes. For `n_blocks = src.len() / width`,
/// output contains `width` contiguous bit-planes of `n_blocks` bytes each, followed by verbatim
/// `src.len() % width` tail bytes. Tiling in 64-block cache lines prevents L1 4K-aliasing misses
/// when `width` is large (e.g. 32, 64, 128). Dispatches to AVX2 at runtime when available.
#[allow(clippy::needless_range_loop)]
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

    #[cfg(target_arch = "x86_64")]
    if width <= 64 && n_blocks >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe {
            bitplane_forward_avx2(src, width, out);
        }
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

#[inline(always)]
fn sel_gray_mask_bytes(width: usize) -> usize {
    width.saturating_sub(1).div_ceil(8)
}

/// Apply selective adjacent-plane Gray XOR (`plane[r] ^= plane[r + 1]` iff bit `r` of `mask` is 1)
/// in-place on the output of [`bitplane_forward`].
pub fn sel_gray_xor_planes_forward(planes: &mut [u8], width: usize, mask: &[u8]) {
    let n_blocks = planes.len() / width;
    if n_blocks == 0 || width < 2 {
        return;
    }
    for r in 0..(width - 1) {
        if (mask[r >> 3] >> (r & 7)) & 1 == 0 {
            continue;
        }
        let (left, right) = planes.split_at_mut((r + 1) * n_blocks);
        let dst = &mut left[r * n_blocks..(r + 1) * n_blocks];
        let nxt = &right[..n_blocks];
        for (a, &b) in dst.iter_mut().zip(nxt.iter()) {
            *a ^= b;
        }
    }
}

/// Exact inverse of [`sel_gray_xor_planes_forward`] in-place (`r` descending from `width-2` to `0`).
pub fn sel_gray_xor_planes_inverse(planes: &mut [u8], width: usize, mask: &[u8]) {
    let n_blocks = planes.len() / width;
    if n_blocks == 0 || width < 2 {
        return;
    }
    for r in (0..(width - 1)).rev() {
        if (mask[r >> 3] >> (r & 7)) & 1 == 0 {
            continue;
        }
        let (left, right) = planes.split_at_mut((r + 1) * n_blocks);
        let dst = &mut left[r * n_blocks..(r + 1) * n_blocks];
        let nxt = &right[..n_blocks];
        for (a, &b) in dst.iter_mut().zip(nxt.iter()) {
            *a ^= b;
        }
    }
}

/// Choose per-plane Gray-XOR mask on a bit-plane-transposed buffer (samples up to 64 KiB
/// evenly distributed across the full 512 KiB chunk so the mask never overfits a single 16 KiB slice).
/// Returns `(mask, mask_len, all_zero, all_one, mean_h_raw, mean_h_gray, mean_h_sel)`.
fn compute_sel_gray_mask(
    planes: &[u8],
    width: usize,
) -> ([u8; 16], usize, bool, bool, f64, f64, f64) {
    let mut mask = [0u8; 16];
    let mlen = sel_gray_mask_bytes(width);
    let n_blocks = planes.len() / width;
    if n_blocks == 0 || width < 2 {
        return (mask, mlen, true, false, 1.0, 1.0, 1.0);
    }
    // Sample evenly across the entire chunk (step chosen so total inspected bytes <= ~64 KiB).
    let max_per_plane = (64 * 1024 / width).max(64);
    let step = (n_blocks / max_per_plane).max(1);
    let sampled_bytes = n_blocks.div_ceil(step);
    let plane_bits = (sampled_bytes * 8) as f64;

    let mut set_count = 0usize;
    let mut sum_raw = 0.0f64;
    let mut sum_gray = 0.0f64;
    let mut sum_sel = 0.0f64;
    for r in 0..(width - 1) {
        let p0 = &planes[r * n_blocks..(r + 1) * n_blocks];
        let p1 = &planes[(r + 1) * n_blocks..(r + 2) * n_blocks];
        let mut ones_raw = 0u32;
        let mut ones_xor = 0u32;
        if step == 1 {
            for (&a, &b) in p0.iter().zip(p1.iter()) {
                ones_raw += a.count_ones();
                ones_xor += (a ^ b).count_ones();
            }
        } else {
            let mut i = 0usize;
            while i < n_blocks {
                let a = p0[i];
                let b = p1[i];
                ones_raw += a.count_ones();
                ones_xor += (a ^ b).count_ones();
                i += step;
            }
        }
        let h_raw = h2(ones_raw as f64 / plane_bits);
        let h_xor = h2(ones_xor as f64 / plane_bits);
        sum_raw += h_raw;
        sum_gray += h_xor;
        if h_xor + 0.025 < h_raw {
            mask[r >> 3] |= 1u8 << (r & 7);
            set_count += 1;
            sum_sel += h_xor;
        } else {
            sum_sel += h_raw;
        }
    }
    let denom = (width - 1) as f64;
    (
        mask,
        mlen,
        set_count == 0,
        set_count == width - 1,
        sum_raw / denom,
        sum_gray / denom,
        sum_sel / denom,
    )
}

#[inline(always)]
fn raw_plane_mask_bytes(width: usize) -> usize {
    width.div_ceil(8)
}

/// AVX2 4-block parallel 8×8 bit-plane inverse transpose (`width <= 64`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn bitplane_inverse_into_avx2(src: &[u8], width: usize, dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n_blocks = src.len() / width;
    let main_len = n_blocks * width;
    dst[..main_len].fill(0);
    let mut tile = [[0u8; TILE_BLOCKS]; 64];
    let n_groups = (width + 7) >> 3;
    let mut bi0 = 0usize;
    while bi0 < n_blocks {
        let tlen = (n_blocks - bi0).min(TILE_BLOCKS);
        for r in 0..width {
            let src_off = r * n_blocks + bi0;
            tile[r][..tlen].copy_from_slice(&src[src_off..src_off + tlen]);
        }
        let mut ti = 0usize;
        while ti + 4 <= tlen {
            let mut words = [[0u64; 8]; 4];
            for g in 0..n_groups {
                let shift = g * 8;
                let lim = (width - shift).min(8);
                let mut arr = [0u8; 32];
                for m in 0..lim {
                    let row = &tile[shift + m][ti..ti + 4];
                    arr[m] = row[0];
                    arr[8 + m] = row[1];
                    arr[16 + m] = row[2];
                    arr[24 + m] = row[3];
                }
                let mut v = _mm256_loadu_si256(arr.as_ptr() as *const __m256i);
                for k in (0..8).rev() {
                    let m = (_mm256_movemask_epi8(v) as u32).to_le_bytes();
                    for j in 0..4 {
                        words[j][k] |= (m[j] as u64) << shift;
                    }
                    v = _mm256_add_epi8(v, v);
                }
            }
            if width == 24 {
                for j in 0..4 {
                    let blk = &mut dst[(bi0 + ti + j) * 24..(bi0 + ti + j + 1) * 24];
                    for k in 0..8 {
                        let b = words[j][k].to_le_bytes();
                        blk[k * 3] = b[0];
                        blk[k * 3 + 1] = b[1];
                        blk[k * 3 + 2] = b[2];
                    }
                }
            } else {
                for j in 0..4 {
                    let blk = &mut dst[(bi0 + ti + j) * width..(bi0 + ti + j + 1) * width];
                    for k in 0..8 {
                        deposit_bits_u64(blk, k * width, width, words[j][k]);
                    }
                }
            }
            ti += 4;
        }
        while ti < tlen {
            let mut words = [0u64; 8];
            for g in 0..n_groups {
                let shift = g * 8;
                let lim = (width - shift).min(8);
                let mut rows = [0u8; 8];
                for m in 0..lim {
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
            ti += 1;
        }
        bi0 += tlen;
    }
    if main_len < src.len() {
        dst[main_len..].copy_from_slice(&src[main_len..]);
    }
}

/// Cache-tiled exact inverse of [`bitplane_forward`], writing `src.len()` restored bytes into `dst`.
#[allow(clippy::needless_range_loop)]
pub fn bitplane_inverse_into(src: &[u8], width: usize, dst: &mut [u8]) {
    debug_assert!((MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width));
    debug_assert_eq!(src.len(), dst.len());
    let n_blocks = src.len() / width;
    let main_len = n_blocks * width;
    if n_blocks == 0 {
        dst.copy_from_slice(src);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if width <= 64 && n_blocks >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe {
            bitplane_inverse_into_avx2(src, width, dst);
        }
        return;
    }
    dst[..main_len].fill(0);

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

/// Cache-tiled exact inverse of [`bitplane_forward`], appending `src.len()` restored bytes to `out`.
pub fn bitplane_inverse_append(src: &[u8], width: usize, out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + src.len(), 0);
    bitplane_inverse_into(src, width, &mut out[base..]);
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

/// Compute per-plane marginal entropies on a bit-plane buffer (even sampling <= 64 KiB)
/// to decide OpenZL `bitSplit` raw bypass (`H >= 0.985`). Returns `(raw_mask, r_mlen, raw_count)`.
fn compute_bitsplit_raw_mask(planes: &[u8], width: usize) -> ([u8; 16], usize, usize) {
    let mut mask = [0u8; 16];
    let r_mlen = raw_plane_mask_bytes(width);
    let n_blocks = planes.len() / width;
    if n_blocks == 0 {
        return (mask, r_mlen, 0);
    }
    let max_per_plane = (64 * 1024 / width).max(64);
    let step = (n_blocks / max_per_plane).max(1);
    let sampled_bytes = n_blocks.div_ceil(step);
    let plane_bits = (sampled_bytes * 8) as f64;
    let mut raw_count = 0usize;
    for r in 0..width {
        let p = &planes[r * n_blocks..(r + 1) * n_blocks];
        let mut ones = 0u32;
        if step == 1 {
            for &a in p {
                ones += a.count_ones();
            }
        } else {
            let mut i = 0usize;
            while i < n_blocks {
                ones += p[i].count_ones();
                i += step;
            }
        }
        if h2(ones as f64 / plane_bits) >= 0.985 {
            mask[r >> 3] |= 1u8 << (r & 7);
            raw_count += 1;
        }
    }
    (mask, r_mlen, raw_count)
}

fn unpack_words_u64(src: &[u8], width: usize, out: &mut Vec<u64>) {
    let n_words = (src.len() * 8) / width;
    out.clear();
    out.reserve(n_words);
    for i in 0..n_words {
        out.push(extract_bits_u64(src, i * width, width));
    }
}

fn unpack_words_i64(src: &[u8], width: usize, out: &mut Vec<i64>) {
    let n_words = (src.len() * 8) / width;
    out.clear();
    out.reserve(n_words);
    let sign_bit = 1u64 << (width - 1);
    let ext_mask = if width == 64 {
        0u64
    } else {
        !((1u64 << width) - 1)
    };
    for i in 0..n_words {
        let v = extract_bits_u64(src, i * width, width);
        let sv = if (v & sign_bit) != 0 {
            (v | ext_mask) as i64
        } else {
            v as i64
        };
        out.push(sv);
    }
}

fn pco_compress_chunk(
    chunk: &[u8],
    width: usize,
    kind: u8,
    pco_level: usize,
) -> Result<(Vec<u8>, [u8; 8], usize)> {
    let total_bits = chunk.len() * 8;
    let n_words = total_bits / width;
    let tail_bits = total_bits - n_words * width;
    let tail_bytes = tail_bits.div_ceil(8);
    let tail_val = if tail_bits > 0 {
        extract_bits_u64(chunk, n_words * width, tail_bits)
    } else {
        0
    };
    let cfg = pco::ChunkConfig::default().with_compression_level(pco_level);
    let comp = match kind {
        PCO_KIND_U64 => {
            let mut vals = Vec::new();
            unpack_words_u64(chunk, width, &mut vals);
            pco::standalone::simple_compress(&vals, &cfg)
                .map_err(|e| Error::Codec(format!("pco u64 compress: {e}")))?
        }
        PCO_KIND_I64 => {
            let mut vals = Vec::new();
            unpack_words_i64(chunk, width, &mut vals);
            pco::standalone::simple_compress(&vals, &cfg)
                .map_err(|e| Error::Codec(format!("pco i64 compress: {e}")))?
        }
        _ => return Err(Error::CorruptData("unknown pco kind")),
    };
    Ok((comp, tail_val.to_le_bytes(), tail_bytes))
}

pub struct MpzEncoder {
    backend: Backend,
    level: i32,
    allow_sel_gray: bool,
    allow_v4_modes: bool,
    threads: usize,
    zstd_main: Option<zstd::bulk::Compressor<'static>>,
    zstd_probe: Option<zstd::bulk::Compressor<'static>>,
    scratch_transform: Vec<u8>,
    scratch_probe_tr: Vec<u8>,
    scratch_comp: Vec<u8>,
    scratch_probe_c: Vec<u8>,
    scratch_bitsplit: Vec<u8>,
    /// Reusable worker encoders (preserving `ZSTD_CCtx` + scratch across hundreds of MPZs!).
    workers: Vec<MpzEncoder>,
}

impl MpzEncoder {
    pub fn new(backend: Backend, level: i32) -> Result<Self> {
        Self::new_v4(backend, level, false, false, 1)
    }

    pub fn new_with_opts(
        backend: Backend,
        level: i32,
        allow_sel_gray: bool,
        threads: usize,
    ) -> Result<Self> {
        Self::new_v4(backend, level, allow_sel_gray, false, threads)
    }

    pub fn new_v4(
        backend: Backend,
        level: i32,
        allow_sel_gray: bool,
        allow_v4_modes: bool,
        threads: usize,
    ) -> Result<Self> {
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
            allow_sel_gray,
            allow_v4_modes,
            threads: threads.max(1),
            zstd_main,
            zstd_probe,
            scratch_transform: Vec::new(),
            scratch_probe_tr: Vec::new(),
            scratch_comp: Vec::new(),
            scratch_probe_c: Vec::new(),
            scratch_bitsplit: Vec::new(),
            workers: Vec::new(),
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
    /// Uses bounded-memory parallel waves when `self.threads > 1` and `limbs` spans multiple chunks.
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

        let n_chunks = limbs.len().div_ceil(MPZ_ADAPTIVE_CHUNK_BYTES);
        if self.threads <= 1 || n_chunks < 2 {
            let mut off = 0usize;
            while off < limbs.len() {
                let end = (off + MPZ_ADAPTIVE_CHUNK_BYTES).min(limbs.len());
                self.encode_chunk(out, &limbs[off..end])?;
                off = end;
            }
            return Ok(());
        }

        let wave_chunks = (self.threads * 4).clamp(8, 64);
        let max_nw = self.threads.min(n_chunks);
        while self.workers.len() < max_nw {
            self.workers.push(MpzEncoder::new_v4(
                self.backend,
                self.level,
                self.allow_sel_gray,
                self.allow_v4_modes,
                1,
            )?);
        }

        let mut chunk_idx = 0usize;
        while chunk_idx < n_chunks {
            let wave_len = (n_chunks - chunk_idx).min(wave_chunks);
            let nw = self.threads.min(wave_len);
            let next = AtomicUsize::new(0);
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            let slots: Vec<Mutex<Option<Vec<u8>>>> =
                (0..wave_len).map(|_| Mutex::new(None)).collect();
            let base_off = chunk_idx * MPZ_ADAPTIVE_CHUNK_BYTES;

            std::thread::scope(|sc| {
                let next_ref = &next;
                let first_err_ref = &first_err;
                let slots_ref = &slots;
                for worker in &mut self.workers[..nw] {
                    sc.spawn(move || loop {
                        if first_err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= wave_len {
                            break;
                        }
                        let c_off = base_off + i * MPZ_ADAPTIVE_CHUNK_BYTES;
                        let c_end = (c_off + MPZ_ADAPTIVE_CHUNK_BYTES).min(limbs.len());
                        let mut buf = Vec::new();
                        match worker.encode_chunk(&mut buf, &limbs[c_off..c_end]) {
                            Ok(()) => {
                                *slots_ref[i].lock().unwrap() = Some(buf);
                            }
                            Err(e) => {
                                let mut fe = first_err_ref.lock().unwrap();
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
            for slot in slots {
                let buf = slot
                    .into_inner()
                    .unwrap()
                    .expect("wave chunk must be populated");
                out.extend_from_slice(&buf);
            }
            chunk_idx += wave_len;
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

        // 2. Detect unsigned OR signed periodic bit-width structure.
        //    In S13 (`allow_v4_modes`), race Pcodec (`MODE_PCO`) against BitPlane/Gray/SelGray/BitSplit!
        if let Some(cand) = detect_bitplane_candidate(probe) {
            let width = cand.width;
            enum StructWinner {
                BitPlane(u8),
                RacePcoAndBitPlane { base_mode: u8, pco_kind: u8 },
            }
            let winner: Option<StructWinner> =
                if self.backend == Backend::Zstd && chunk.len() >= 32 * 1024 {
                    let p_plain = self.probe_zstd1_len(probe)?;
                    let mut probe_tr = std::mem::take(&mut self.scratch_probe_tr);
                    bitplane_forward(probe, width, &mut probe_tr);
                    let p_bp = self.probe_zstd1_len(&probe_tr)?;
                    gray_xor_planes_forward(&mut probe_tr, width);
                    let p_gray = self.probe_zstd1_len(&probe_tr)?;
                    self.scratch_probe_tr = probe_tr;

                    let (mut best_len, base_mode) = if p_gray < p_bp {
                        (p_gray, MODE_BACKEND_GRAY_BITPLANE)
                    } else {
                        (p_bp, MODE_BACKEND_BITPLANE)
                    };
                    let mut best_w = StructWinner::BitPlane(base_mode);

                    if self.allow_v4_modes && width <= 64 {
                        // Fast 16 KiB Pcodec probe (level 2, signed if Gray won else unsigned)
                        // so we never waste time on non-arithmetic chunks.
                        let pco_kind = if base_mode == MODE_BACKEND_GRAY_BITPLANE {
                            PCO_KIND_I64
                        } else {
                            PCO_KIND_U64
                        };
                        if let Ok((cp, _, _)) = pco_compress_chunk(probe, width, pco_kind, 2) {
                            // Only race Pcodec on the full 512 KiB chunk when probe wins by >= 4%.
                            if cp.len() + (best_len / 25) < best_len {
                                best_len = cp.len();
                                best_w = StructWinner::RacePcoAndBitPlane {
                                    base_mode,
                                    pco_kind,
                                };
                            }
                        }
                    }

                    if best_len + (p_plain / 50) < p_plain {
                        Some(best_w)
                    } else {
                        None
                    }
                } else {
                    Some(StructWinner::BitPlane(if cand.prefer_gray {
                        MODE_BACKEND_GRAY_BITPLANE
                    } else {
                        MODE_BACKEND_BITPLANE
                    }))
                };

            if let Some(w) = winner {
                let (base_mode, pco_cand) = match w {
                    StructWinner::BitPlane(bm) => (bm, None),
                    StructWinner::RacePcoAndBitPlane {
                        base_mode,
                        pco_kind,
                    } => {
                        let pco_lvl = if self.level <= 2 { 3 } else { 5 };
                        let cand = pco_compress_chunk(chunk, width, pco_kind, pco_lvl)
                            .ok()
                            .map(|(bytes, tail_le, tail_bytes)| {
                                (pco_kind, bytes, tail_le, tail_bytes)
                            });
                        (base_mode, cand)
                    }
                };

                let mut tr_buf = std::mem::take(&mut self.scratch_transform);
                bitplane_forward(chunk, width, &mut tr_buf);
                let mut mode = base_mode;
                let mut gray_mask = [0u8; 16];
                let g_mlen = sel_gray_mask_bytes(width);
                let mut mask_opt: Option<([u8; 16], usize)> = None;

                if self.allow_sel_gray {
                    let (mask, mlen, all_zero_m, all_one_m, h_raw, h_gray, h_sel) =
                        compute_sel_gray_mask(&tr_buf, width);
                    if !all_zero_m
                        && !all_one_m
                        && h_sel + 0.015 < h_raw
                        && h_sel + 0.015 < h_gray
                    {
                        sel_gray_xor_planes_forward(&mut tr_buf, width, &mask[..mlen]);
                        mode = MODE_BACKEND_SEL_GRAY_BITPLANE;
                        gray_mask = mask;
                        mask_opt = Some((mask, mlen));
                    } else if mode == MODE_BACKEND_GRAY_BITPLANE {
                        gray_xor_planes_forward(&mut tr_buf, width);
                        for r in 0..width.saturating_sub(1) {
                            gray_mask[r >> 3] |= 1u8 << (r & 7);
                        }
                    }
                } else if mode == MODE_BACKEND_GRAY_BITPLANE {
                    gray_xor_planes_forward(&mut tr_buf, width);
                }

                // OpenZL `bitSplit` (S13): bypass `zstd` ONLY when noisy planes (H >= 0.985)
                // are also verified LZ77-incompressible (`zstd -1` probe >= 99% of raw size)!
                let n_blocks = tr_buf.len() / width;
                let mut used_bitsplit = false;
                let mut bitsplit_raw_mask = [0u8; 16];
                let mut bitsplit_r_mlen = 0usize;
                let mut bitsplit_raw_cnt = 0usize;
                let mut comp_buf = std::mem::take(&mut self.scratch_comp);

                if self.allow_v4_modes && self.backend == Backend::Zstd && n_blocks >= 64 {
                    let (raw_mask, r_mlen, raw_cnt) = compute_bitsplit_raw_mask(&tr_buf, width);
                    if raw_cnt >= 4 && raw_cnt < width {
                        // Sample up to 256 bytes per raw plane to confirm zero LZ77 compressibility.
                        let sample_blocks = n_blocks.min(256);
                        let mut bs_probe = std::mem::take(&mut self.scratch_bitsplit);
                        bs_probe.clear();
                        for r in 0..width {
                            if (raw_mask[r >> 3] >> (r & 7)) & 1 != 0 {
                                bs_probe.extend_from_slice(
                                    &tr_buf[r * n_blocks..r * n_blocks + sample_blocks],
                                );
                            }
                        }
                        let raw_probe_c = self.probe_zstd1_len(&bs_probe)?;
                        if raw_probe_c.saturating_mul(100) >= bs_probe.len().saturating_mul(99) {
                            bs_probe.clear();
                            for r in 0..width {
                                if (raw_mask[r >> 3] >> (r & 7)) & 1 == 0 {
                                    bs_probe.extend_from_slice(
                                        &tr_buf[r * n_blocks..(r + 1) * n_blocks],
                                    );
                                }
                            }
                            bs_probe.extend_from_slice(&tr_buf[width * n_blocks..]);
                            let res = self.compress_into_buf(&bs_probe, &mut comp_buf);
                            self.scratch_bitsplit = bs_probe;
                            res?;
                            used_bitsplit = true;
                            bitsplit_raw_mask = raw_mask;
                            bitsplit_r_mlen = r_mlen;
                            bitsplit_raw_cnt = raw_cnt;
                        } else {
                            self.scratch_bitsplit = bs_probe;
                        }
                    }
                }

                if !used_bitsplit {
                    let res = self.compress_into_buf(&tr_buf, &mut comp_buf);
                    if let Err(e) = res {
                        self.scratch_transform = tr_buf;
                        self.scratch_comp = comp_buf;
                        return Err(e);
                    }
                }

                let bp_total = if used_bitsplit {
                    bitsplit_raw_cnt * n_blocks + comp_buf.len() + 5 + g_mlen + bitsplit_r_mlen
                } else {
                    comp_buf.len() + 4 + mask_opt.map(|(_, l)| l).unwrap_or(0)
                };

                // Strictly pick the smaller of Pcodec vs BitPlane/SelGray/BitSplit!
                if let Some((pco_kind, pco_bytes, tail_le, tail_bytes)) = pco_cand {
                    let pco_total = pco_bytes.len() + 6 + tail_bytes;
                    if pco_total < bp_total && pco_total < chunk.len() {
                        out.push(MODE_PCO);
                        out.push(width as u8);
                        out.push(pco_kind);
                        out.extend_from_slice(&tail_le[..tail_bytes]);
                        put_uleb(out, pco_bytes.len() as u64);
                        out.extend_from_slice(&pco_bytes);
                        self.scratch_transform = tr_buf;
                        self.scratch_comp = comp_buf;
                        return Ok(());
                    }
                }

                if bp_total < chunk.len() {
                    if used_bitsplit {
                        out.push(MODE_BACKEND_BITSPLIT);
                        out.push(width as u8);
                        out.extend_from_slice(&gray_mask[..g_mlen]);
                        out.extend_from_slice(&bitsplit_raw_mask[..bitsplit_r_mlen]);
                        put_uleb(out, comp_buf.len() as u64);
                        for r in 0..width {
                            if (bitsplit_raw_mask[r >> 3] >> (r & 7)) & 1 != 0 {
                                out.extend_from_slice(&tr_buf[r * n_blocks..(r + 1) * n_blocks]);
                            }
                        }
                        out.extend_from_slice(&comp_buf);
                    } else {
                        out.push(mode);
                        out.push(width as u8);
                        if let Some((mask, mlen)) = mask_opt {
                            out.extend_from_slice(&mask[..mlen]);
                        }
                        put_uleb(out, comp_buf.len() as u64);
                        out.extend_from_slice(&comp_buf);
                    }
                    self.scratch_transform = tr_buf;
                    self.scratch_comp = comp_buf;
                    return Ok(());
                }
                self.scratch_transform = tr_buf;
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

enum ChunkKind<'a> {
    Raw(&'a [u8]),
    AllZero,
    Plain(&'a [u8]),
    BitPlane {
        width: usize,
        comp: &'a [u8],
    },
    GrayBitPlane {
        width: usize,
        comp: &'a [u8],
    },
    SelGrayBitPlane {
        width: usize,
        mask: &'a [u8],
        comp: &'a [u8],
    },
    Pco {
        width: usize,
        kind: u8,
        tail: &'a [u8],
        comp: &'a [u8],
    },
    BitSplit {
        width: usize,
        gray_mask: &'a [u8],
        raw_mask: &'a [u8],
        raw_planes: &'a [u8],
        comp: &'a [u8],
    },
}

struct ChunkSpec<'a> {
    len: usize,
    kind: ChunkKind<'a>,
}

fn parse_chunk_spec<'a>(src: &'a [u8], pos: &mut usize, chunk_len: usize) -> Result<ChunkSpec<'a>> {
    let mode = take_u8(src, pos, "mpz.chunk_mode")?;
    let kind = match mode {
        MODE_RAW => ChunkKind::Raw(take_slice(src, pos, chunk_len, "mpz.chunk_raw")?),
        MODE_ALL_ZERO => ChunkKind::AllZero,
        MODE_BACKEND_PLAIN => {
            let clen = usize::try_from(get_uleb(src, pos)?)
                .map_err(|_| Error::CorruptData("mpz chunk comp_len overflow"))?;
            ChunkKind::Plain(take_slice(src, pos, clen, "mpz.chunk_plain")?)
        }
        MODE_BACKEND_BITPLANE | MODE_BACKEND_GRAY_BITPLANE => {
            let width = take_u8(src, pos, "mpz.bitplane_width")? as usize;
            if !(MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width) {
                return Err(Error::CorruptData("invalid mpz bit-plane width"));
            }
            let clen = usize::try_from(get_uleb(src, pos)?)
                .map_err(|_| Error::CorruptData("mpz bitplane comp_len overflow"))?;
            let comp = take_slice(src, pos, clen, "mpz.chunk_bitplane")?;
            if mode == MODE_BACKEND_GRAY_BITPLANE {
                ChunkKind::GrayBitPlane { width, comp }
            } else {
                ChunkKind::BitPlane { width, comp }
            }
        }
        MODE_BACKEND_SEL_GRAY_BITPLANE => {
            let width = take_u8(src, pos, "mpz.sel_gray_width")? as usize;
            if !(MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width) {
                return Err(Error::CorruptData("invalid mpz bit-plane width"));
            }
            let mlen = sel_gray_mask_bytes(width);
            let mask = take_slice(src, pos, mlen, "mpz.sel_gray_mask")?;
            let rem_bits = (width - 1) & 7;
            if rem_bits != 0 && (mask[mlen - 1] >> rem_bits) != 0 {
                return Err(Error::CorruptData("reserved sel_gray mask bits set"));
            }
            let clen = usize::try_from(get_uleb(src, pos)?)
                .map_err(|_| Error::CorruptData("mpz sel_gray comp_len overflow"))?;
            let comp = take_slice(src, pos, clen, "mpz.chunk_sel_gray")?;
            ChunkKind::SelGrayBitPlane { width, mask, comp }
        }
        MODE_PCO => {
            let width = take_u8(src, pos, "mpz.pco_width")? as usize;
            if !(MIN_BITPLANE_WIDTH..=64).contains(&width) {
                return Err(Error::CorruptData("invalid mpz pco width"));
            }
            let kind = take_u8(src, pos, "mpz.pco_kind")?;
            if kind != PCO_KIND_U64 && kind != PCO_KIND_I64 {
                return Err(Error::CorruptData("invalid mpz pco kind"));
            }
            let total_bits = chunk_len * 8;
            let tail_bits = total_bits % width;
            let tail_bytes = tail_bits.div_ceil(8);
            let tail = take_slice(src, pos, tail_bytes, "mpz.pco_tail")?;
            let rem_bits = tail_bits & 7;
            if tail_bytes > 0 && rem_bits != 0 && (tail[tail_bytes - 1] >> rem_bits) != 0 {
                return Err(Error::CorruptData("reserved pco tail bits set"));
            }
            let clen = usize::try_from(get_uleb(src, pos)?)
                .map_err(|_| Error::CorruptData("mpz pco comp_len overflow"))?;
            let comp = take_slice(src, pos, clen, "mpz.chunk_pco")?;
            ChunkKind::Pco {
                width,
                kind,
                tail,
                comp,
            }
        }
        MODE_BACKEND_BITSPLIT => {
            let width = take_u8(src, pos, "mpz.bitsplit_width")? as usize;
            if !(MIN_BITPLANE_WIDTH..=MAX_BITPLANE_WIDTH).contains(&width) {
                return Err(Error::CorruptData("invalid mpz bit-plane width"));
            }
            let g_mlen = sel_gray_mask_bytes(width);
            let gray_mask = take_slice(src, pos, g_mlen, "mpz.bitsplit_gray_mask")?;
            let g_rem = (width - 1) & 7;
            if g_rem != 0 && (gray_mask[g_mlen - 1] >> g_rem) != 0 {
                return Err(Error::CorruptData("reserved bitsplit gray mask bits set"));
            }
            let r_mlen = raw_plane_mask_bytes(width);
            let raw_mask = take_slice(src, pos, r_mlen, "mpz.bitsplit_raw_mask")?;
            let r_rem = width & 7;
            if r_rem != 0 && (raw_mask[r_mlen - 1] >> r_rem) != 0 {
                return Err(Error::CorruptData("reserved bitsplit raw mask bits set"));
            }
            let clen = usize::try_from(get_uleb(src, pos)?)
                .map_err(|_| Error::CorruptData("mpz bitsplit comp_len overflow"))?;
            let n_blocks = chunk_len / width;
            let raw_cnt: usize = raw_mask.iter().map(|b| b.count_ones() as usize).sum();
            let raw_payload_len = raw_cnt
                .checked_mul(n_blocks)
                .ok_or(Error::CorruptData("mpz bitsplit raw len overflow"))?;
            let raw_planes = take_slice(src, pos, raw_payload_len, "mpz.bitsplit_raw")?;
            let comp = take_slice(src, pos, clen, "mpz.bitsplit_comp")?;
            ChunkKind::BitSplit {
                width,
                gray_mask,
                raw_mask,
                raw_planes,
                comp,
            }
        }
        _ => return Err(Error::CorruptData("unknown mpz adaptive chunk mode")),
    };
    Ok(ChunkSpec {
        len: chunk_len,
        kind,
    })
}

fn decode_chunk_into(
    spec: &ChunkSpec<'_>,
    dec: &mut CodecDecoder,
    scratch: &mut Vec<u8>,
    dst: &mut [u8],
) -> Result<()> {
    debug_assert_eq!(dst.len(), spec.len);
    match spec.kind {
        ChunkKind::Raw(raw) => {
            dst.copy_from_slice(raw);
            Ok(())
        }
        ChunkKind::AllZero => {
            dst.fill(0);
            Ok(())
        }
        ChunkKind::Plain(comp) => dec.decompress_exact_into(comp, dst),
        ChunkKind::BitPlane { width, comp } => {
            scratch.resize(spec.len, 0);
            dec.decompress_exact_into(comp, &mut scratch[..spec.len])?;
            bitplane_inverse_into(&scratch[..spec.len], width, dst);
            Ok(())
        }
        ChunkKind::GrayBitPlane { width, comp } => {
            scratch.resize(spec.len, 0);
            dec.decompress_exact_into(comp, &mut scratch[..spec.len])?;
            gray_xor_planes_inverse(&mut scratch[..spec.len], width);
            bitplane_inverse_into(&scratch[..spec.len], width, dst);
            Ok(())
        }
        ChunkKind::SelGrayBitPlane { width, mask, comp } => {
            scratch.resize(spec.len, 0);
            dec.decompress_exact_into(comp, &mut scratch[..spec.len])?;
            sel_gray_xor_planes_inverse(&mut scratch[..spec.len], width, mask);
            bitplane_inverse_into(&scratch[..spec.len], width, dst);
            Ok(())
        }
        ChunkKind::Pco {
            width,
            kind,
            tail,
            comp,
        } => {
            let total_bits = spec.len * 8;
            let n_words = total_bits / width;
            let tail_bits = total_bits - n_words * width;
            dst.fill(0);
            match kind {
                PCO_KIND_U64 => {
                    let vals = pco::standalone::simple_decompress::<u64>(comp)
                        .map_err(|e| Error::Codec(format!("pco u64 decompress: {e}")))?;
                    if vals.len() != n_words {
                        return Err(Error::CorruptData("pco word count mismatch"));
                    }
                    for (i, &v) in vals.iter().enumerate() {
                        deposit_bits_u64(dst, i * width, width, v);
                    }
                }
                PCO_KIND_I64 => {
                    let vals = pco::standalone::simple_decompress::<i64>(comp)
                        .map_err(|e| Error::Codec(format!("pco i64 decompress: {e}")))?;
                    if vals.len() != n_words {
                        return Err(Error::CorruptData("pco word count mismatch"));
                    }
                    for (i, &v) in vals.iter().enumerate() {
                        deposit_bits_u64(dst, i * width, width, v as u64);
                    }
                }
                _ => return Err(Error::CorruptData("invalid mpz pco kind")),
            }
            if tail_bits > 0 {
                let mut tb = [0u8; 8];
                tb[..tail.len()].copy_from_slice(tail);
                deposit_bits_u64(dst, n_words * width, tail_bits, u64::from_le_bytes(tb));
            }
            Ok(())
        }
        ChunkKind::BitSplit {
            width,
            gray_mask,
            raw_mask,
            raw_planes,
            comp,
        } => {
            let n_blocks = spec.len / width;
            let comp_orig_len = spec.len - raw_planes.len();
            scratch.resize(spec.len + comp_orig_len, 0);
            let (planes_buf, comp_dec) = scratch.split_at_mut(spec.len);
            dec.decompress_exact_into(comp, &mut comp_dec[..comp_orig_len])?;
            let mut rp = 0usize;
            let mut cp = 0usize;
            for r in 0..width {
                let dst_plane = &mut planes_buf[r * n_blocks..(r + 1) * n_blocks];
                if (raw_mask[r >> 3] >> (r & 7)) & 1 != 0 {
                    dst_plane.copy_from_slice(&raw_planes[rp..rp + n_blocks]);
                    rp += n_blocks;
                } else {
                    dst_plane.copy_from_slice(&comp_dec[cp..cp + n_blocks]);
                    cp += n_blocks;
                }
            }
            let rem_tail = spec.len - width * n_blocks;
            if rem_tail > 0 {
                planes_buf[width * n_blocks..].copy_from_slice(&comp_dec[cp..cp + rem_tail]);
            }
            sel_gray_xor_planes_inverse(planes_buf, width, gray_mask);
            bitplane_inverse_into(planes_buf, width, dst);
            Ok(())
        }
    }
}

/// Streaming output chunk produced by [`MpzDecoder::decode_limbs_streaming`].
pub enum LimbsChunk<'a> {
    Bytes(&'a [u8]),
    Zeros(usize),
}

pub struct MpzDecoder {
    backend: Backend,
    threads: usize,
    dec: CodecDecoder,
    scratch: Vec<u8>,
    chunk_buf: Vec<u8>,
    /// Reusable worker decoders + scratch buffers & wave buffers across multiple MPZs.
    workers: Vec<(CodecDecoder, Vec<u8>)>,
    wave_cur: Vec<u8>,
    wave_prev: Vec<u8>,
}

impl MpzDecoder {
    pub fn new(backend: Backend) -> Result<Self> {
        Self::new_with_threads(backend, 1)
    }

    pub fn new_with_threads(backend: Backend, threads: usize) -> Result<Self> {
        Ok(Self {
            backend,
            threads: threads.max(1),
            dec: CodecDecoder::new(backend)?,
            scratch: Vec::new(),
            chunk_buf: Vec::new(),
            workers: Vec::new(),
            wave_cur: Vec::new(),
            wave_prev: Vec::new(),
        })
    }

    /// Decode one adaptive `TAG_MPZ`'s limbs (`limb_bytes` bytes) from `src[*pos..]`
    /// via a single streaming callback, using bounded RAM even on multi-gigabyte MPZs,
    /// and parallelizing across waves when `threads > 1`.
    /// Returns `(lo8, high_all_zero)` for `SemState::record_mpz_summary`.
    pub fn decode_limbs_streaming<F>(
        &mut self,
        src: &[u8],
        pos: &mut usize,
        limb_bytes: usize,
        mut emit: F,
    ) -> Result<(u64, bool)>
    where
        F: FnMut(LimbsChunk<'_>) -> Result<()>,
    {
        let mut lo_bytes = [0u8; 8];
        let mut seen = 0usize;
        let mut high_all_zero = true;

        let mut observe = |data: &[u8], is_zero: bool, len: usize| {
            let start = seen;
            seen += len;
            if start < 8 {
                let take = (8 - start).min(len);
                if !is_zero {
                    lo_bytes[start..start + take].copy_from_slice(&data[..take]);
                }
                if high_all_zero && !is_zero && len > take {
                    high_all_zero = data[take..].iter().rev().all(|&x| x == 0);
                }
            } else if high_all_zero && !is_zero {
                high_all_zero = data.iter().rev().all(|&x| x == 0);
            }
        };

        if limb_bytes == 0 {
            return Ok((0, true));
        }
        if limb_bytes < MPZ_SMALL_RAW_THRESHOLD {
            let mode = take_u8(src, pos, "mpz.small_mode")?;
            if mode != MODE_RAW {
                return Err(Error::CorruptData("small adaptive mpz must use raw mode"));
            }
            let raw = take_slice(src, pos, limb_bytes, "mpz.small_raw")?;
            observe(raw, false, raw.len());
            emit(LimbsChunk::Bytes(raw))?;
            return Ok((u64::from_le_bytes(lo_bytes), high_all_zero));
        }

        let n_chunks = limb_bytes.div_ceil(MPZ_ADAPTIVE_CHUNK_BYTES);
        if self.threads <= 1 || n_chunks < 2 {
            let mut remaining = limb_bytes;
            while remaining > 0 {
                let chunk_len = remaining.min(MPZ_ADAPTIVE_CHUNK_BYTES);
                let spec = parse_chunk_spec(src, pos, chunk_len)?;
                match spec.kind {
                    ChunkKind::Raw(raw) => {
                        observe(raw, false, raw.len());
                        emit(LimbsChunk::Bytes(raw))?;
                    }
                    ChunkKind::AllZero => {
                        observe(&[], true, chunk_len);
                        emit(LimbsChunk::Zeros(chunk_len))?;
                    }
                    _ => {
                        self.chunk_buf.resize(chunk_len, 0);
                        decode_chunk_into(
                            &spec,
                            &mut self.dec,
                            &mut self.scratch,
                            &mut self.chunk_buf[..chunk_len],
                        )?;
                        observe(&self.chunk_buf[..chunk_len], false, chunk_len);
                        emit(LimbsChunk::Bytes(&self.chunk_buf[..chunk_len]))?;
                    }
                }
                remaining -= chunk_len;
            }
            return Ok((u64::from_le_bytes(lo_bytes), high_all_zero));
        }

        // Pre-parse all chunk specs upfront (O(n_chunks), <0.05 ms for 1 GiB) to fail fast on corrupt headers.
        let mut specs = Vec::with_capacity(n_chunks);
        let mut remaining = limb_bytes;
        while remaining > 0 {
            let chunk_len = remaining.min(MPZ_ADAPTIVE_CHUNK_BYTES);
            specs.push(parse_chunk_spec(src, pos, chunk_len)?);
            remaining -= chunk_len;
        }

        // Double-buffered wave pipeline reusing persistent `workers` (ZSTD_DCtx + 512 KiB scratch)
        // and `wave_cur`/`wave_prev` across all MPZ objects in the segment (zero repeated mmap!).
        let wave_chunks = (self.threads * 4).clamp(8, 32);
        let max_nw = self.threads.min(n_chunks);
        while self.workers.len() < max_nw {
            self.workers
                .push((CodecDecoder::new(self.backend)?, Vec::new()));
        }
        let mut cur_buf = std::mem::take(&mut self.wave_cur);
        let mut prev_buf = std::mem::take(&mut self.wave_prev);
        let mut prev_len = 0usize;
        let mut ci = 0usize;

        let res = (|| -> Result<()> {
            while ci < specs.len() {
                let wave_len = (specs.len() - ci).min(wave_chunks);
                let wave_specs = &specs[ci..ci + wave_len];
                let wave_bytes: usize = wave_specs.iter().map(|s| s.len).sum();
                cur_buf.resize(wave_bytes, 0);

                // Split `cur_buf` into exact disjoint chunk slices for lock-free work stealing.
                let mut slice_slots: Vec<Mutex<Option<&mut [u8]>>> = Vec::with_capacity(wave_len);
                let mut rem_buf: &mut [u8] = &mut cur_buf[..wave_bytes];
                for s in wave_specs {
                    let (head, tail) = rem_buf.split_at_mut(s.len);
                    slice_slots.push(Mutex::new(Some(head)));
                    rem_buf = tail;
                }

                let nw = self.threads.min(wave_len);
                let next = AtomicUsize::new(0);
                let first_err: Mutex<Option<Error>> = Mutex::new(None);
                let mut emit_res: Result<()> = Ok(());

                std::thread::scope(|sc| {
                    let next_ref = &next;
                    let first_err_ref = &first_err;
                    let slots_ref = &slice_slots;
                    for (dec, scratch) in &mut self.workers[..nw] {
                        sc.spawn(move || loop {
                            if first_err_ref.lock().unwrap().is_some() {
                                break;
                            }
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= wave_len {
                                break;
                            }
                            let dst = slots_ref[i].lock().unwrap().take().unwrap();
                            if let Err(e) = decode_chunk_into(&wave_specs[i], dec, scratch, dst) {
                                let mut fe = first_err_ref.lock().unwrap();
                                if fe.is_none() {
                                    *fe = Some(e);
                                }
                                break;
                            }
                        });
                    }
                    // Concurrently flush previous wave on main thread (SHA-256 + BufWriter I/O).
                    if prev_len > 0 {
                        observe(&prev_buf[..prev_len], false, prev_len);
                        emit_res = emit(LimbsChunk::Bytes(&prev_buf[..prev_len]));
                    }
                });
                emit_res?;
                if let Some(e) = first_err.into_inner().unwrap() {
                    return Err(e);
                }
                std::mem::swap(&mut cur_buf, &mut prev_buf);
                prev_len = wave_bytes;
                ci += wave_len;
            }
            if prev_len > 0 {
                observe(&prev_buf[..prev_len], false, prev_len);
                emit(LimbsChunk::Bytes(&prev_buf[..prev_len]))?;
            }
            Ok(())
        })();
        self.wave_cur = cur_buf;
        self.wave_prev = prev_buf;
        res?;
        Ok((u64::from_le_bytes(lo_bytes), high_all_zero))
    }

    /// Decode one adaptive `TAG_MPZ`'s limbs (`limb_bytes` bytes) from `src[*pos..]`
    /// directly into `out`.
    pub fn decode_limbs_into(
        &mut self,
        src: &[u8],
        pos: &mut usize,
        limb_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.decode_limbs_streaming(src, pos, limb_bytes, |chunk| {
            match chunk {
                LimbsChunk::Bytes(b) => out.extend_from_slice(b),
                LimbsChunk::Zeros(n) => out.resize(out.len() + n, 0),
            }
            Ok(())
        })?;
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
        let mut limbs = vec![0u8; ((n_words * width).div_ceil(8) + 7) & !7];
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
        let mut slimbs = vec![0u8; ((sn * swidth).div_ceil(8) + 7) & !7];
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

    #[test]
    fn sel_gray_and_parallel_wave_encode_decode_bit_exact() {
        // 1. Selective Gray-XOR involution across widths & alternating masks.
        let mut rng = 0x9988_7766_5544_3322u64;
        let mut next_b = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 56) as u8
        };
        let mut fwd = Vec::new();
        let mut inv = Vec::new();
        for width in [2, 8, 9, 24, 30, 64, 96, 128] {
            let src: Vec<u8> = (0..width * 73 + 3).map(|_| next_b()).collect();
            let mlen = sel_gray_mask_bytes(width);
            let mut mask = vec![0xAAu8; mlen];
            let rem = (width - 1) & 7;
            if rem != 0 {
                mask[mlen - 1] &= (1u8 << rem) - 1;
            }
            bitplane_forward(&src, width, &mut fwd);
            sel_gray_xor_planes_forward(&mut fwd, width, &mask);
            sel_gray_xor_planes_inverse(&mut fwd, width, &mask);
            inv.clear();
            bitplane_inverse_append(&fwd, width, &mut inv);
            assert_eq!(inv, src, "sel_gray mismatch for width={width}");
        }

        // 2. Multi-chunk (>2.5 MiB) mixed workload: 1-thread and 4-thread encode must produce
        //    identical wire bytes, and 1-thread / 4-thread streaming decode must be bit-exact!
        let mut big = Vec::with_capacity(5 * MPZ_ADAPTIVE_CHUNK_BYTES + 12344);
        // Chunk 0: all zero
        big.resize(MPZ_ADAPTIVE_CHUNK_BYTES, 0);
        // Chunk 1: unsigned 26-bit Kronecker
        let c1_start = big.len();
        big.resize(c1_start + MPZ_ADAPTIVE_CHUNK_BYTES, 0);
        for i in 0..(MPZ_ADAPTIVE_CHUNK_BYTES * 8 / 26) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            deposit_bits_u64(&mut big[c1_start..], i * 26, 26, (rng >> 48) & 0xffff);
        }
        // Chunk 2: signed 24-bit polynomial (triggers Gray/SelGray)
        let c2_start = big.len();
        big.resize(c2_start + MPZ_ADAPTIVE_CHUNK_BYTES, 0);
        for i in 0..(MPZ_ADAPTIVE_CHUNK_BYTES * 8 / 24) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mag = (rng >> 50) & 0x3fff;
            let neg = (rng >> 49) & 1 != 0;
            let v = if neg { ((1u64 << 24) - mag - 1) & 0xff_ffff } else { mag };
            deposit_bits_u64(&mut big[c2_start..], i * 24, 24, v);
        }
        // Chunk 3: incompressible random (triggers RAW)
        for _ in 0..MPZ_ADAPTIVE_CHUNK_BYTES {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            big.push(rng as u8);
        }
        // Chunk 4 + partial tail: repeating pattern (triggers PLAIN)
        for i in 0..(MPZ_ADAPTIVE_CHUNK_BYTES + 12344) {
            big.push(((i * 7) & 0x3f) as u8);
        }

        let meta8 = [0u8; 8];
        let mut enc1 = MpzEncoder::new_with_opts(Backend::Zstd, 4, true, 1).unwrap();
        let mut enc4 = MpzEncoder::new_with_opts(Backend::Zstd, 4, true, 4).unwrap();
        let mut out1 = Vec::new();
        let mut out4 = Vec::new();
        enc1.encode_mpz(&mut out1, &meta8, &big).unwrap();
        enc4.encode_mpz(&mut out4, &meta8, &big).unwrap();
        assert_eq!(out1, out4, "parallel MPZ encode diverged from single-threaded encode");

        for nt in [1, 4] {
            let mut dec = MpzDecoder::new_with_threads(Backend::Zstd, nt).unwrap();
            let mut pos = 8;
            let mut restored = Vec::with_capacity(big.len());
            let (lo8, hi_zero) = dec
                .decode_limbs_streaming(&out4, &mut pos, big.len(), |chunk| {
                    match chunk {
                        LimbsChunk::Bytes(b) => restored.extend_from_slice(b),
                        LimbsChunk::Zeros(n) => restored.resize(restored.len() + n, 0),
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(pos, out4.len());
            assert_eq!(restored, big);
            assert_eq!(lo8, 0);
            assert!(!hi_zero);
        }

        // 3. Reject non-zero reserved high bits in MODE_BACKEND_SEL_GRAY_BITPLANE mask.
        let bad = [MODE_BACKEND_SEL_GRAY_BITPLANE, 10, 0x00, 0x80, 0x00]; // width=10 -> 9 bits -> bit 15 reserved!
        let mut dec = MpzDecoder::new(Backend::Zstd).unwrap();
        let mut pos = 0;
        let mut sink = Vec::new();
        assert!(dec.decode_limbs_into(&bad, &mut pos, 8192, &mut sink).is_err());
    }

    #[test]
    fn v4_pco_and_bitsplit_roundtrip_edge_lengths_and_corrupt_guards() {
        let mut rng = 0x4242_1337_cafe_f00du64;

        // 1. Direct Pcodec (u64 + i64) roundtrip across widths 2..=64 and odd byte lengths!
        for width in [2usize, 7, 13, 24, 25, 26, 30, 32, 48, 63, 64] {
            for &len in &[width, width + 1, width + 7, 4096, 4103] {
                let mut src = vec![0u8; len];
                let n_words = (len * 8) / width;
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                for i in 0..n_words {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let val = ((i as u64).wrapping_mul(17).wrapping_add(rng >> 56)) & mask;
                    deposit_bits_u64(&mut src, i * width, width, val);
                }
                // Fill tail bits past n_words * width with non-zero pattern to test exact tail preservation
                let total_bits = len * 8;
                let used_bits = n_words * width;
                for b in used_bits..total_bits {
                    if (b & 1) == 0 {
                        src[b >> 3] |= 1u8 << (b & 7);
                    }
                }
                let mut codec_dec = CodecDecoder::new(Backend::Zstd).unwrap();
                let mut scratch = Vec::new();
                for kind in [PCO_KIND_U64, PCO_KIND_I64] {
                    let (comp, tail_le8, tail_bytes) =
                        pco_compress_chunk(&src, width, kind, 4).unwrap();
                    let spec = ChunkSpec {
                        len,
                        kind: ChunkKind::Pco {
                            width,
                            kind,
                            tail: &tail_le8[..tail_bytes],
                            comp: &comp,
                        },
                    };
                    let mut restored = vec![0u8; len];
                    decode_chunk_into(&spec, &mut codec_dec, &mut scratch, &mut restored).unwrap();
                    assert_eq!(
                        restored, src,
                        "pco mismatch width={width} len={len} kind={kind}"
                    );
                }
            }
        }

        // 2. End-to-end MpzEncoder::new_v4 on structured 24-bit polynomial (PCO should beat zstd & roundtrip).
        let width = 24usize;
        let len = 256 * 1024;
        let mut poly = vec![0u8; len];
        let n_words = (len * 8) / width;
        for i in 0..n_words {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Narrow-range signed coefficients centered around 0 (ideal for Pcodec!)
            let mag = (rng >> 52) & 0x3ff; // 10-bit magnitude
            let neg = (rng >> 51) & 1 != 0;
            let val = if neg {
                ((1u64 << 24) - mag - 1) & 0xff_ffff
            } else {
                mag
            };
            deposit_bits_u64(&mut poly, i * width, width, val);
        }
        let mut enc_v3 = MpzEncoder::new_with_opts(Backend::Zstd, 4, true, 1).unwrap();
        let mut enc_v4 = MpzEncoder::new_v4(Backend::Zstd, 4, true, true, 1).unwrap();
        let mut s_v3 = Vec::new();
        let mut s_v4 = Vec::new();
        enc_v3.encode_mpz(&mut s_v3, &[0u8; 8], &poly).unwrap();
        enc_v4.encode_mpz(&mut s_v4, &[0u8; 8], &poly).unwrap();
        assert!(
            s_v4.len() <= s_v3.len(),
            "expected v4 ({}) <= v3 ({}) on signed polynomial",
            s_v4.len(),
            s_v3.len()
        );
        let mut dec = MpzDecoder::new(Backend::Zstd).unwrap();
        let mut pos = 8;
        let mut restored = Vec::new();
        dec.decode_limbs_into(&s_v4, &mut pos, poly.len(), &mut restored)
            .unwrap();
        assert_eq!(pos, s_v4.len());
        assert_eq!(restored, poly);

        // 3. Explicit MODE_BACKEND_BITSPLIT decode roundtrip (mixed noisy raw planes + zero planes).
        let bw = 26usize;
        let blen = 64 * 1024;
        let mut mixed = vec![0u8; blen];
        let nw = (blen * 8) / bw;
        for i in 0..nw {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let val = (rng >> 48) & 0xffff; // 16 random bits + 10 zero bits
            deposit_bits_u64(&mut mixed, i * bw, bw, val);
        }
        let mut enc_bp = MpzEncoder::new_v4(Backend::Zstd, 4, true, true, 1).unwrap();
        let mut s_bs = Vec::new();
        enc_bp.encode_mpz(&mut s_bs, &[0u8; 8], &mixed).unwrap();
        let mut pos = 8;
        let mut rest_bs = Vec::new();
        dec.decode_limbs_into(&s_bs, &mut pos, mixed.len(), &mut rest_bs)
            .unwrap();
        assert_eq!(pos, s_bs.len());
        assert_eq!(rest_bs, mixed);

        // 4. Reject corrupt reserved bits in MODE_PCO & MODE_BACKEND_BITSPLIT.
        let bad_pco_kind = [MODE_PCO, 24, 9, 0, 0];
        let mut p = 0;
        let mut out = Vec::new();
        assert!(dec.decode_limbs_into(&bad_pco_kind, &mut p, 8192, &mut out).is_err());

        let bad_bs_mask = [MODE_BACKEND_BITSPLIT, 10, 0x00, 0x80, 0x00, 0x00, 0x00];
        let mut p2 = 0;
        assert!(dec.decode_limbs_into(&bad_bs_mask, &mut p2, 8192, &mut out).is_err());

        // 5. On x86_64 AVX2 hosts, explicitly verify AVX2 bitplane forward/inverse against
        //    the direct bit-level mathematical specification across every width 2..=64!
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut rng2 = 0x1357_9bdf_2468_ace0u64;
            let mut fwd_av = Vec::new();
            let mut inv_av = Vec::new();
            for width in 2..=64usize {
                for &len in &[width * 8, width * 8 + 3, width * 65 + 7] {
                    let src: Vec<u8> = (0..len)
                        .map(|_| {
                            rng2 = rng2
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            (rng2 >> 56) as u8
                        })
                        .collect();
                    let n_blocks = src.len() / width;
                    let main_len = n_blocks * width;
                    let mut fwd_spec = vec![0u8; src.len()];
                    for b in 0..n_blocks {
                        let blk = &src[b * width..(b + 1) * width];
                        for k in 0..8 {
                            let w = extract_bits_u64(blk, k * width, width);
                            for r in 0..width {
                                if ((w >> r) & 1) != 0 {
                                    fwd_spec[r * n_blocks + b] |= 1u8 << k;
                                }
                            }
                        }
                    }
                    fwd_spec[main_len..].copy_from_slice(&src[main_len..]);

                    fwd_av.resize(src.len(), 0);
                    unsafe { bitplane_forward_avx2(&src, width, &mut fwd_av) };
                    assert_eq!(
                        fwd_av, fwd_spec,
                        "AVX2 forward mismatch vs spec width={width} len={len}"
                    );

                    inv_av.resize(src.len(), 0);
                    unsafe { bitplane_inverse_into_avx2(&fwd_av, width, &mut inv_av) };
                    assert_eq!(
                        inv_av, src,
                        "AVX2 inverse roundtrip mismatch width={width} len={len}"
                    );
                }
            }
        }
    }
}
