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
            Backend::Zstd => self
                .zstd
                .as_mut()
                .expect("zstd compressor initialized")
                .compress(data)
                .map_err(|e| Error::Codec(format!("zstd compress: {e}"))),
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
