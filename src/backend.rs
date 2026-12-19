use crate::error::{Error, Result};
use std::io::Read;
#[cfg(feature = "xz")]
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Backend {
    None = 0,
    Zstd = 1,
    Xz = 2,
}

impl Backend {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Backend::None),
            1 => Ok(Backend::Zstd),
            2 => Ok(Backend::Xz),
            _ => Err(Error::UnsupportedBackend(v)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Backend::None => "none",
            Backend::Zstd => "zstd",
            Backend::Xz => "xz",
        }
    }

    pub fn default_level(self) -> i32 {
        match self {
            Backend::None => 0,
            Backend::Zstd => 4,
            Backend::Xz => 6,
        }
    }
}

pub struct CodecEncoder {
    backend: Backend,
    level: i32,
    zstd: Option<zstd::bulk::Compressor<'static>>,
}

impl CodecEncoder {
    pub fn new(backend: Backend, level: i32) -> Result<Self> {
        let zstd = if backend == Backend::Zstd {
            let lvl = level.clamp(1, 22);
            Some(
                zstd::bulk::Compressor::new(lvl)
                    .map_err(|e| Error::Codec(format!("zstd init: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self {
            backend,
            level,
            zstd,
        })
    }

    pub fn compress(&mut self, data: &[u8]) -> Result<Vec<u8>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        match self.backend {
            Backend::None => Ok(data.to_vec()),
            Backend::Zstd => {
                let mut out = self
                    .zstd
                    .as_mut()
                    .expect("zstd compressor initialized")
                    .compress(data)
                    .map_err(|e| Error::Codec(format!("zstd compress: {e}")))?;
                // `zstd::bulk::Compressor::compress` reserves `compress_bound(data.len())`.
                // Release unused slack on well-compressed large streams so peak RSS stays tight.
                if out.capacity().saturating_sub(out.len()) > 64 * 1024 {
                    out.shrink_to_fit();
                }
                Ok(out)
            }
            Backend::Xz => compress_xz(data, self.level),
        }
    }
}

pub struct CodecDecoder {
    backend: Backend,
    zstd: Option<zstd::bulk::Decompressor<'static>>,
}

impl CodecDecoder {
    pub fn new(backend: Backend) -> Result<Self> {
        let zstd = if backend == Backend::Zstd {
            Some(
                zstd::bulk::Decompressor::new()
                    .map_err(|e| Error::Codec(format!("zstd init: {e}")))?,
            )
        } else {
            None
        };
        Ok(Self { backend, zstd })
    }

    /// Decompress `data` into exactly `expected_len` bytes, guarding against
    /// huge upfront allocations on untrusted headers with extreme claimed ratios.
    pub fn decompress_exact(&mut self, data: &[u8], expected_len: usize) -> Result<Vec<u8>> {
        if expected_len == 0 {
            if data.is_empty() {
                return Ok(Vec::new());
            }
            return Err(Error::CorruptData("non-empty payload for zero-length stream"));
        }
        match self.backend {
            Backend::None => {
                if data.len() != expected_len {
                    return Err(Error::CorruptData("raw stream length mismatch"));
                }
                Ok(data.to_vec())
            }
            Backend::Zstd => {
                // Fast path when claimed size is modest relative to input size.
                let safe_bulk_cap = data.len().saturating_mul(64).max(1024 * 1024);
                if expected_len <= safe_bulk_cap {
                    let mut out = Vec::with_capacity(expected_len);
                    let n = self
                        .zstd
                        .as_mut()
                        .expect("zstd decompressor initialized")
                        .decompress_to_buffer(data, &mut out)
                        .map_err(|e| Error::Codec(format!("zstd decompress: {e}")))?;
                    if n != expected_len {
                        return Err(Error::CorruptData("zstd decoded length mismatch"));
                    }
                    Ok(out)
                } else {
                    let dec = zstd::stream::read::Decoder::new(data)
                        .map_err(|e| Error::Codec(format!("zstd stream init: {e}")))?;
                    read_exact_bounded(dec, expected_len, "zstd")
                }
            }
            Backend::Xz => decompress_xz_exact(data, expected_len),
        }
    }

    /// Decompress `data` into `dst` (which must have length == expected decoded length).
    /// Intended for bounded chunks (e.g. `<= 512 KiB` adaptive MPZ chunks) decoded in parallel.
    pub fn decompress_exact_into(&mut self, data: &[u8], dst: &mut [u8]) -> Result<()> {
        let expected_len = dst.len();
        if expected_len == 0 {
            if data.is_empty() {
                return Ok(());
            }
            return Err(Error::CorruptData("non-empty payload for zero-length stream"));
        }
        match self.backend {
            Backend::None => {
                if data.len() != expected_len {
                    return Err(Error::CorruptData("raw stream length mismatch"));
                }
                dst.copy_from_slice(data);
                Ok(())
            }
            Backend::Zstd => {
                let safe_bulk_cap = data.len().saturating_mul(64).max(1024 * 1024);
                if expected_len <= safe_bulk_cap {
                    let n = self
                        .zstd
                        .as_mut()
                        .expect("zstd decompressor initialized")
                        .decompress_to_buffer(data, dst)
                        .map_err(|e| Error::Codec(format!("zstd decompress: {e}")))?;
                    if n != expected_len {
                        return Err(Error::CorruptData("zstd decoded length mismatch"));
                    }
                    Ok(())
                } else {
                    let dec = zstd::stream::read::Decoder::new(data)
                        .map_err(|e| Error::Codec(format!("zstd stream init: {e}")))?;
                    let chunk = read_exact_bounded(dec, expected_len, "zstd")?;
                    dst.copy_from_slice(&chunk);
                    Ok(())
                }
            }
            Backend::Xz => {
                let chunk = decompress_xz_exact(data, expected_len)?;
                dst.copy_from_slice(&chunk);
                Ok(())
            }
        }
    }

    /// Decompress `data` into exactly `expected_len` bytes and append directly into `out`.
    /// Intended for bounded chunks (e.g. `<= 512 KiB` adaptive MPZ chunks) to avoid extra copies.
    pub fn decompress_exact_append(
        &mut self,
        data: &[u8],
        expected_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if expected_len == 0 {
            if data.is_empty() {
                return Ok(());
            }
            return Err(Error::CorruptData("non-empty payload for zero-length stream"));
        }
        let base = out.len();
        out.resize(base + expected_len, 0);
        if let Err(e) = self.decompress_exact_into(data, &mut out[base..base + expected_len]) {
            out.truncate(base);
            return Err(e);
        }
        Ok(())
    }
}

fn read_exact_bounded<R: Read>(reader: R, expected_len: usize, name: &str) -> Result<Vec<u8>> {
    let mut limited = reader.take((expected_len as u64).saturating_add(1));
    let mut out = Vec::with_capacity(expected_len.min(16 * 1024 * 1024));
    limited
        .read_to_end(&mut out)
        .map_err(|e| Error::Codec(format!("{name} decompress: {e}")))?;
    if out.len() != expected_len {
        return Err(Error::CorruptData("decoded stream length mismatch"));
    }
    Ok(out)
}

#[cfg(feature = "xz")]
fn compress_xz(data: &[u8], level: i32) -> Result<Vec<u8>> {
    let preset = level.clamp(0, 9) as u32;
    let mut enc = xz2::write::XzEncoder::new(Vec::new(), preset);
    enc.write_all(data)
        .map_err(|e| Error::Codec(format!("xz compress: {e}")))?;
    enc.finish()
        .map_err(|e| Error::Codec(format!("xz finish: {e}")))
}

#[cfg(not(feature = "xz"))]
fn compress_xz(_data: &[u8], _level: i32) -> Result<Vec<u8>> {
    Err(Error::BackendNotEnabled("xz"))
}

#[cfg(feature = "xz")]
fn decompress_xz_exact(data: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let dec = xz2::read::XzDecoder::new(data);
    read_exact_bounded(dec, expected_len, "xz")
}

#[cfg(not(feature = "xz"))]
fn decompress_xz_exact(_data: &[u8], _expected_len: usize) -> Result<Vec<u8>> {
    Err(Error::BackendNotEnabled("xz"))
}
