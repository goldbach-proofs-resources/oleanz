use crate::error::{Error, Result};

#[inline(always)]
pub fn r_u16(b: &[u8], off: usize) -> Result<u16> {
    let s = b
        .get(off..off.checked_add(2).ok_or(Error::UnexpectedEof("u16"))?)
        .ok_or(Error::UnexpectedEof("u16"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline(always)]
pub fn r_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b
        .get(off..off.checked_add(4).ok_or(Error::UnexpectedEof("u32"))?)
        .ok_or(Error::UnexpectedEof("u32"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline(always)]
pub fn r_u64(b: &[u8], off: usize) -> Result<u64> {
    let s = b
        .get(off..off.checked_add(8).ok_or(Error::UnexpectedEof("u64"))?)
        .ok_or(Error::UnexpectedEof("u64"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline(always)]
pub fn put_uleb(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
pub fn get_uleb(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut res = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let byte = *b.get(*pos).ok_or(Error::UnexpectedEof("uleb128"))?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            return Err(Error::CorruptData("uleb128 overflow"));
        }
        res |= ((byte & 0x7f) as u64) << shift;
        if byte < 0x80 {
            return Ok(res);
        }
        shift += 7;
    }
    Err(Error::CorruptData("uleb128 exceeds 10 bytes"))
}

// Prefix-varint tuned for Zipf-distributed pointer/hot/MRU indices:
//   0..191                  -> 1 byte  (0x00..=0xbf)
//   192..14_527             -> 2 bytes (0xc0..=0xf7 + 1B, 56 * 256)
//   14_528..473_279         -> 3 bytes (0xf8..=0xfe + 2B, 7 * 65536)
//   473_280..               -> 0xff + uleb128(v - 473_280)
const PV_1: u64 = 192;
const PV_2: u64 = PV_1 + 56 * 256;
const PV_3: u64 = PV_2 + 7 * 65536;

#[inline(always)]
pub fn put_pv(out: &mut Vec<u8>, v: u64) {
    if v < PV_1 {
        out.push(v as u8);
    } else if v < PV_2 {
        let x = (v - PV_1) as u32;
        out.push(192 + (x >> 8) as u8);
        out.push((x & 0xff) as u8);
    } else if v < PV_3 {
        let x = (v - PV_2) as u32;
        out.push(248 + (x >> 16) as u8);
        out.push(((x >> 8) & 0xff) as u8);
        out.push((x & 0xff) as u8);
    } else {
        out.push(255);
        put_uleb(out, v - PV_3);
    }
}

#[inline(always)]
pub fn get_pv(b: &[u8], pos: &mut usize) -> Result<u64> {
    let c = *b.get(*pos).ok_or(Error::UnexpectedEof("prefix-varint"))? as u64;
    *pos += 1;
    if c < 192 {
        Ok(c)
    } else if c < 248 {
        let lo = *b.get(*pos).ok_or(Error::UnexpectedEof("prefix-varint2"))? as u64;
        *pos += 1;
        Ok(PV_1 + ((c - 192) << 8) + lo)
    } else if c < 255 {
        let s = b
            .get(*pos..*pos + 2)
            .ok_or(Error::UnexpectedEof("prefix-varint3"))?;
        *pos += 2;
        Ok(PV_2 + ((c - 248) << 16) + ((s[0] as u64) << 8) + (s[1] as u64))
    } else {
        let tail = get_uleb(b, pos)?;
        PV_3.checked_add(tail)
            .ok_or(Error::CorruptData("prefix-varint overflow"))
    }
}

/// Prefix-varint split into separate `lead` (1 byte per value) and `tail`
/// (continuation bytes) streams so LZ77/FSE can model structural codes cleanly.
#[inline(always)]
pub fn put_pv_split(lead: &mut Vec<u8>, tail: &mut Vec<u8>, v: u64) {
    if v < PV_1 {
        lead.push(v as u8);
    } else if v < PV_2 {
        let x = (v - PV_1) as u32;
        lead.push(192 + (x >> 8) as u8);
        tail.push((x & 0xff) as u8);
    } else if v < PV_3 {
        let x = (v - PV_2) as u32;
        lead.push(248 + (x >> 16) as u8);
        tail.push(((x >> 8) & 0xff) as u8);
        tail.push((x & 0xff) as u8);
    } else {
        lead.push(255);
        put_uleb(tail, v - PV_3);
    }
}

#[inline(always)]
pub fn get_pv_split(
    lead: &[u8],
    lpos: &mut usize,
    tail: &[u8],
    tpos: &mut usize,
) -> Result<u64> {
    let c = *lead
        .get(*lpos)
        .ok_or(Error::UnexpectedEof("prefix-varint-lead"))? as u64;
    *lpos += 1;
    if c < 192 {
        Ok(c)
    } else if c < 248 {
        let lo = *tail
            .get(*tpos)
            .ok_or(Error::UnexpectedEof("prefix-varint2-tail"))? as u64;
        *tpos += 1;
        Ok(PV_1 + ((c - 192) << 8) + lo)
    } else if c < 255 {
        let s = tail
            .get(*tpos..*tpos + 2)
            .ok_or(Error::UnexpectedEof("prefix-varint3-tail"))?;
        *tpos += 2;
        Ok(PV_2 + ((c - 248) << 16) + ((s[0] as u64) << 8) + (s[1] as u64))
    } else {
        let tail_v = get_uleb(tail, tpos)?;
        PV_3.checked_add(tail_v)
            .ok_or(Error::CorruptData("prefix-varint overflow"))
    }
}

pub struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    #[inline]
    pub fn read_u8(&mut self, ctx: &'static str) -> Result<u8> {
        let v = *self.buf.get(self.pos).ok_or(Error::UnexpectedEof(ctx))?;
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    pub fn read_u32_le(&mut self, ctx: &'static str) -> Result<u32> {
        let s = self.read_exact(4, ctx)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    pub fn read_exact(&mut self, n: usize, ctx: &'static str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(Error::UnexpectedEof(ctx))?;
        let s = self
            .buf
            .get(self.pos..end)
            .ok_or(Error::UnexpectedEof(ctx))?;
        self.pos = end;
        Ok(s)
    }

    #[inline]
    pub fn read_array<const N: usize>(&mut self, ctx: &'static str) -> Result<[u8; N]> {
        let s = self.read_exact(N, ctx)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    #[inline]
    pub fn read_uleb(&mut self) -> Result<u64> {
        get_uleb(self.buf, &mut self.pos)
    }

    #[inline]
    pub fn read_uleb_usize(&mut self, ctx: &'static str) -> Result<usize> {
        let v = self.read_uleb()?;
        usize::try_from(v).map_err(|_| Error::CorruptData(ctx))
    }

    #[inline]
    pub fn finish(&self) -> Result<()> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(Error::TrailingBytes(self.buf.len() - self.pos))
        }
    }
}

pub struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, b: bool) {
        if b {
            self.cur |= 1 << self.bits;
        }
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

pub struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    bits: u8,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    pub fn next(&mut self, ctx: &'static str) -> Result<bool> {
        let byte = *self.bytes.get(self.pos).ok_or(Error::UnexpectedEof(ctx))?;
        let v = (byte >> self.bits) & 1 != 0;
        self.bits += 1;
        if self.bits == 8 {
            self.bits = 0;
            self.pos += 1;
        }
        Ok(v)
    }

    #[inline]
    pub fn finish(&self, ctx: &'static str) -> Result<()> {
        if self.bits == 0 {
            if self.pos == self.bytes.len() {
                return Ok(());
            }
            return Err(Error::CorruptData(ctx));
        }
        if self.pos + 1 != self.bytes.len() {
            return Err(Error::CorruptData(ctx));
        }
        if (self.bytes[self.pos] >> self.bits) != 0 {
            return Err(Error::CorruptData(ctx));
        }
        Ok(())
    }
}

#[inline]
pub fn take_slice<'a>(b: &'a [u8], pos: &mut usize, n: usize, ctx: &'static str) -> Result<&'a [u8]> {
    let end = pos.checked_add(n).ok_or(Error::UnexpectedEof(ctx))?;
    let s = b.get(*pos..end).ok_or(Error::UnexpectedEof(ctx))?;
    *pos = end;
    Ok(s)
}

#[inline]
pub fn take_u8(b: &[u8], pos: &mut usize, ctx: &'static str) -> Result<u8> {
    let v = *b.get(*pos).ok_or(Error::UnexpectedEof(ctx))?;
    *pos += 1;
    Ok(v)
}
