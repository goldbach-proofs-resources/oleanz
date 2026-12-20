//! Zero-dependency 64-bit carryless binary range coder with 15-bit adaptive
//! probabilities (`AV1`/`CABAC`-style exponential moving average, rate 1/32).
//!
//! Used by `S13` for bit-level structural streams (`shared_bits` and Pre-Order
//! `inline_bits`) where byte-oriented LZ77/FSE loses cross-stream context.

use crate::error::{Error, Result};

const PROB_BITS: u32 = 15;
const PROB_MAX: u16 = 1 << PROB_BITS; // 32768
const PROB_INIT: u16 = PROB_MAX / 2;  // 16384
const TOP_VALUE: u32 = 0x0100_0000;

/// Adaptive binary probability context table (15-bit `P(bit == 1)` in `[1..=32767]`).
pub struct BinModel {
    probs: Vec<u16>,
}

impl BinModel {
    pub fn new(n_contexts: usize) -> Self {
        Self {
            probs: vec![PROB_INIT; n_contexts.max(1)],
        }
    }

    #[inline(always)]
    pub fn prob_mut(&mut self, ctx: usize) -> &mut u16 {
        let mask = self.probs.len() - 1;
        &mut self.probs[ctx & mask]
    }
}

/// Carryless 64-bit binary range encoder (LZMA-style delayed carry propagation).
pub struct BinRangeEncoder {
    low: u64,
    range: u32,
    out: Vec<u8>,
    cache: u8,
    cache_size: u64,
    has_bits: bool,
}

impl BinRangeEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            out: Vec::new(),
            cache: 0,
            cache_size: 1,
            has_bits: false,
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let hi = (self.low >> 32) as u32;
        if hi != 0 || (self.low as u32) < 0xFF00_0000 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(hi as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    pub fn encode_bit(&mut self, bit: bool, prob_one: &mut u16) {
        self.has_bits = true;
        let p = *prob_one as u64;
        let split = (((self.range as u64) * (PROB_MAX as u64 - p)) >> PROB_BITS) as u32;
        if !bit {
            self.range = split;
            let dec = (*prob_one >> 5).max(u16::from(*prob_one > 1));
            *prob_one -= dec;
        } else {
            self.low += split as u64;
            self.range -= split;
            let inc = ((PROB_MAX - *prob_one) >> 5).max(u16::from(*prob_one < PROB_MAX - 1));
            *prob_one += inc;
        }
        while self.range < TOP_VALUE {
            self.range <<= 8;
            self.shift_low();
        }
    }

    /// Finalize and return the encoded byte buffer (empty if zero bits were encoded).
    pub fn finish(mut self) -> Vec<u8> {
        if !self.has_bits {
            return Vec::new();
        }
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// Exact inverse of [`BinRangeEncoder`].
pub struct BinRangeDecoder<'a> {
    src: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    initialized: bool,
}

impl<'a> BinRangeDecoder<'a> {
    pub fn new(src: &'a [u8]) -> Self {
        Self {
            src,
            pos: 0,
            range: u32::MAX,
            code: 0,
            initialized: false,
        }
    }

    #[inline]
    fn ensure_init(&mut self) -> Result<()> {
        if self.initialized {
            return Ok(());
        }
        if self.src.len() < 5 {
            return Err(Error::UnexpectedEof("range_coder header"));
        }
        if self.src[0] != 0 {
            return Err(Error::CorruptData("range_coder leading byte non-zero"));
        }
        self.code = u32::from_be_bytes([self.src[1], self.src[2], self.src[3], self.src[4]]);
        self.pos = 5;
        self.range = u32::MAX;
        self.initialized = true;
        Ok(())
    }

    #[inline(always)]
    pub fn decode_bit(&mut self, prob_one: &mut u16) -> Result<bool> {
        if !self.initialized {
            self.ensure_init()?;
        }
        let p = *prob_one as u64;
        let split = (((self.range as u64) * (PROB_MAX as u64 - p)) >> PROB_BITS) as u32;
        let bit = if self.code < split {
            self.range = split;
            let dec = (*prob_one >> 5).max(u16::from(*prob_one > 1));
            *prob_one -= dec;
            false
        } else {
            self.code -= split;
            self.range -= split;
            let inc = ((PROB_MAX - *prob_one) >> 5).max(u16::from(*prob_one < PROB_MAX - 1));
            *prob_one += inc;
            true
        };
        while self.range < TOP_VALUE {
            self.range <<= 8;
            let byte = *self
                .src
                .get(self.pos)
                .ok_or(Error::UnexpectedEof("range_coder stream"))?;
            self.pos += 1;
            self.code = (self.code << 8) | (byte as u32);
        }
        Ok(bit)
    }

    /// Verify stream termination (no unexpected unconsumed trailing bytes).
    pub fn finish(&self, ctx: &'static str) -> Result<()> {
        if !self.initialized {
            if self.src.is_empty() {
                return Ok(());
            }
            return Err(Error::CorruptData(ctx));
        }
        if self.src.len().saturating_sub(self.pos) > 5 {
            return Err(Error::CorruptData(ctx));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_range_coder_roundtrip_edge_lengths_and_skewed_contexts() {
        let mut rng = 0xdead_beef_cafe_1234u64;
        for &n in &[0usize, 1, 2, 7, 8, 63, 64, 1000, 50_000] {
            let mut bits = Vec::with_capacity(n);
            let mut ctxs = Vec::with_capacity(n);
            for i in 0..n {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let ctx = i & 15;
                // Strongly biased contexts (5%, 50%, 95%, alternating)
                let thresh = match ctx & 3 {
                    0 => u64::MAX / 20,
                    1 => u64::MAX / 2,
                    2 => u64::MAX - (u64::MAX / 20),
                    _ => {
                        if (i & 16) == 0 {
                            u64::MAX / 100
                        } else {
                            u64::MAX - u64::MAX / 100
                        }
                    }
                };
                bits.push(rng < thresh);
                ctxs.push(ctx);
            }
            let mut enc = BinRangeEncoder::new();
            let mut em = BinModel::new(16);
            for (&b, &c) in bits.iter().zip(&ctxs) {
                enc.encode_bit(b, em.prob_mut(c));
            }
            let bytes = enc.finish();
            if n == 50_000 {
                // Shannon lower bound for 25% p=0.05 + 25% p=0.5 + 25% p=0.95 + 25% flip is ~4020 B
                // (vs 6250 B raw).
                assert!(
                    bytes.len() < 4300,
                    "expected compressed range stream < 4300B, got {}",
                    bytes.len()
                );
            }
            let mut dec = BinRangeDecoder::new(&bytes);
            let mut dm = BinModel::new(16);
            for (&expected, &c) in bits.iter().zip(&ctxs) {
                let got = dec.decode_bit(dm.prob_mut(c)).unwrap();
                assert_eq!(got, expected, "mismatch at len={n}");
            }
            dec.finish("trailing range bytes").unwrap();
        }
    }
}
