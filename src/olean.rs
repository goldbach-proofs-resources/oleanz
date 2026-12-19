//! Lean 4 `.olean` v1/v2 header and compacted-region object scanner.

use crate::io_bits::{r_u16, r_u32, r_u64};

pub const OLEAN_MAGIC: &[u8; 5] = b"olean";
pub const TAG_MAX_CTOR: u8 = 243;
pub const TAG_ARRAY: u8 = 246;
pub const TAG_SCALAR_ARRAY: u8 = 248;
pub const TAG_STRING: u8 = 249;
pub const TAG_MPZ: u8 = 250;

#[derive(Clone, Copy, Debug)]
pub struct OleanHeader {
    pub version: u8,
    pub flags: u8,
    pub header_len: usize, // excluding the 8-byte root_ptr
    pub base_addr: u64,
}

impl OleanHeader {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < 64 || &b[..5] != OLEAN_MAGIC {
            return None;
        }
        let version = b[5];
        let (header_len, flags) = match version {
            1 => (56usize, 1u8), // v1 had no flags byte; GMP was the default on 64-bit
            2 => {
                if b.len() < 96 {
                    return None;
                }
                (88usize, b[6])
            }
            _ => return None,
        };
        if b.len() < header_len + 8 {
            return None;
        }
        let base_addr = r_u64(b, header_len - 8).ok()?;
        Some(Self {
            version,
            flags,
            header_len,
            base_addr,
        })
    }

    #[inline(always)]
    pub fn is_gmp(&self) -> bool {
        (self.flags & 1) != 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ObjHeader {
    pub sz: u16,
    pub other: u8,
    pub tag: u8,
    pub raw_len: usize,
    pub aligned_len: usize,
    pub is_standard: bool,
}

#[inline(always)]
pub fn align8(n: usize) -> Option<usize> {
    n.checked_add(7).map(|x| x & !7)
}

#[inline(always)]
pub fn mpz_limb_bytes(meta8: &[u8], gmp: bool) -> Option<usize> {
    if meta8.len() < 8 {
        return None;
    }
    let cnt = i32::from_le_bytes([meta8[4], meta8[5], meta8[6], meta8[7]]);
    if gmp {
        (cnt.unsigned_abs() as usize).checked_mul(8)
    } else {
        (cnt as u32 as usize).checked_mul(4)
    }
}

/// Inspect one 8-byte-aligned object at `at`. Returns `None` if framing cannot
/// be guaranteed (caller should fall back to raw compression).
pub fn inspect_object(b: &[u8], at: usize, hdr: &OleanHeader) -> Option<ObjHeader> {
    let rem = b.len().checked_sub(at)?;
    if rem < 8 {
        return None;
    }
    let rc = r_u32(b, at).ok()?;
    let sz = r_u16(b, at + 4).ok()?;
    let other = b[at + 6];
    let tag = b[at + 7];

    let (raw_len, body_std) = if tag <= TAG_MAX_CTOR {
        let min_sz = 8usize + (other as usize) * 8;
        let rl = sz as usize;
        if rl < min_sz || rl > rem {
            return None;
        }
        (rl, rc == 0)
    } else if tag == TAG_ARRAY {
        if rem < 24 {
            return None;
        }
        let n = usize::try_from(r_u64(b, at + 8).ok()?).ok()?;
        let cap = usize::try_from(r_u64(b, at + 16).ok()?).ok()?;
        if cap != n {
            return None;
        }
        let rl = 24usize.checked_add(n.checked_mul(8)?)?;
        if rl > rem {
            return None;
        }
        (rl, rc == 0 && sz == 1 && other == 0)
    } else if tag == TAG_SCALAR_ARRAY {
        if rem < 24 {
            return None;
        }
        let n = usize::try_from(r_u64(b, at + 8).ok()?).ok()?;
        let cap = usize::try_from(r_u64(b, at + 16).ok()?).ok()?;
        if cap != n {
            return None;
        }
        let rl = 24usize.checked_add(n.checked_mul(other as usize)?)?;
        if rl > rem {
            return None;
        }
        (rl, rc == 0 && sz == 1)
    } else if tag == TAG_STRING {
        if rem < 32 {
            return None;
        }
        let n = usize::try_from(r_u64(b, at + 8).ok()?).ok()?;
        let cap = usize::try_from(r_u64(b, at + 16).ok()?).ok()?;
        let chars = r_u64(b, at + 24).ok()?;
        if n == 0 || cap != n {
            return None;
        }
        let rl = 32usize.checked_add(n)?;
        if rl > rem {
            return None;
        }
        let slen = n - 1;
        let payload = &b[at + 32..at + 32 + slen];
        let nul_ok = b[at + 32 + slen] == 0;
        let chars_ok = if payload.is_ascii() {
            chars == slen as u64
        } else {
            match std::str::from_utf8(payload) {
                Ok(s) => chars == s.chars().count() as u64,
                Err(_) => false,
            }
        };
        (rl, rc == 0 && sz == 1 && other == 0 && nul_ok && chars_ok)
    } else if tag == TAG_MPZ {
        if rem < 24 {
            return None;
        }
        let bl = mpz_limb_bytes(&b[at + 8..at + 16], hdr.is_gmp())?;
        let rl = 24usize.checked_add(bl)?;
        if rl > rem {
            return None;
        }
        // In v1 there is no GMP flag; bail to raw fallback if header size disagrees.
        if hdr.version == 1 && rl != sz as usize {
            return None;
        }
        let d_ptr = r_u64(b, at + 16).ok()?;
        let expected_d = hdr.base_addr.wrapping_add((at + 24) as u64);
        let std = rc == 0 && sz == (rl as u16) && other == 0 && d_ptr == expected_d;
        (rl, std)
    } else {
        // Thunk/Task/Ref/Promise/Closure/etc.: require explicit byte size >= 8.
        let rl = sz as usize;
        if rl < 8 || rl > rem {
            return None;
        }
        (rl, true)
    };

    let aligned_len = align8(raw_len)?;
    if aligned_len > rem {
        return None;
    }
    let pad_ok = b[at + raw_len..at + aligned_len].iter().all(|&x| x == 0);
    Some(ObjHeader {
        sz,
        other,
        tag,
        raw_len,
        aligned_len,
        is_standard: body_std && pad_ok,
    })
}

pub enum AddrIndex {
    /// Direct O(1) lookup for normal dense AST segments (`map[at >> 3] = obj_id + 1`).
    Dense(Vec<u32>),
    /// Compact sorted word-offset table for sparse giant segments (e.g. MPZ/ScalarArray-heavy
    /// `.olean`s where a dense table would waste hundreds of MiB on zeros).
    Sparse {
        start_id: u32,
        word_offs: Vec<u32>,
    },
}

impl AddrIndex {
    #[inline(always)]
    pub fn lookup(&self, word_off: usize) -> Option<u32> {
        match self {
            AddrIndex::Dense(map) => {
                let e = *map.get(word_off)?;
                if e != 0 {
                    Some(e - 1)
                } else {
                    None
                }
            }
            AddrIndex::Sparse {
                start_id,
                word_offs,
            } => {
                let w = u32::try_from(word_off).ok()?;
                word_offs
                    .binary_search(&w)
                    .ok()
                    .map(|idx| start_id + idx as u32)
            }
        }
    }
}

pub struct ScannedSegment {
    pub header: OleanHeader,
    pub len: usize,
    pub obj_count: u32,
    pub has_exceptions: bool,
    pub mpz_bytes: u64,
    pub max_mpz_bytes: usize,
    pub addr_index: AddrIndex,
}

/// Scan an `.olean` segment and assign sequential object IDs starting at `*next_id`.
/// Returns `None` if the segment is not a supported/cleanly-framed v1/v2 `.olean`.
pub fn scan_segment(b: &[u8], next_id: &mut u32) -> Option<ScannedSegment> {
    if b.len() & 7 != 0 {
        return None;
    }
    let header = OleanHeader::parse(b)?;
    let n_words = b.len() >> 3;
    let use_direct_dense = b.len() <= 8 * 1024 * 1024;
    let mut dense_map = if use_direct_dense {
        vec![0u32; n_words]
    } else {
        Vec::new()
    };
    let mut sparse_offs: Vec<u32> = Vec::new();

    let mut at = header.header_len + 8;
    let start_id = *next_id;
    let mut has_exceptions = false;
    let mut mpz_bytes = 0u64;
    let mut max_mpz_bytes = 0usize;
    while at < b.len() {
        let id = *next_id;
        *next_id = id.checked_add(1)?;
        let word_off = at >> 3;
        if use_direct_dense {
            dense_map[word_off] = id.checked_add(1)?;
        } else {
            sparse_offs.push(u32::try_from(word_off).ok()?);
        }
        let oh = inspect_object(b, at, &header)?;
        if !oh.is_standard {
            has_exceptions = true;
        }
        if oh.tag == TAG_MPZ {
            let limbs = oh.raw_len.saturating_sub(24);
            mpz_bytes = mpz_bytes.saturating_add(limbs as u64);
            if limbs > max_mpz_bytes {
                max_mpz_bytes = limbs;
            }
        }
        at += oh.aligned_len;
    }

    let obj_count = *next_id - start_id;
    let addr_index = if use_direct_dense {
        AddrIndex::Dense(dense_map)
    } else if (obj_count as usize).saturating_mul(16) >= n_words {
        // Dense AST segment (> 8 MiB, avg obj <= 128 B): build direct O(1) map for speed.
        let mut map = vec![0u32; n_words];
        for (i, &w) in sparse_offs.iter().enumerate() {
            map[w as usize] = start_id + i as u32 + 1;
        }
        AddrIndex::Dense(map)
    } else {
        // Sparse giant segment (e.g. MPZ/ScalarArray-dominated): keep compact sorted table!
        AddrIndex::Sparse {
            start_id,
            word_offs: sparse_offs,
        }
    };

    Some(ScannedSegment {
        header,
        len: b.len(),
        obj_count,
        has_exceptions,
        mpz_bytes,
        max_mpz_bytes,
        addr_index,
    })
}
