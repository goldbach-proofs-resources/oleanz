use std::fmt;
use std::io;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    InvalidMagic,
    UnsupportedVersion(u8),
    UnsupportedMode(u8),
    UnsupportedBackend(u8),
    UnsupportedFlags(u8),
    BackendNotEnabled(&'static str),
    UnexpectedEof(&'static str),
    TrailingBytes(usize),
    CorruptData(&'static str),
    SizeLimitExceeded { actual: u64, limit: u64 },
    InvalidArgument(String),
    InvalidRef(String),
    RefMismatch {
        index: usize,
        reason: &'static str,
    },
    ChecksumMismatch {
        segment: usize,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    Codec(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::InvalidMagic => write!(f, "invalid archive magic (expected OLNZ)"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported archive version: {v}"),
            Error::UnsupportedMode(m) => write!(f, "unsupported compression mode: {m}"),
            Error::UnsupportedBackend(b) => write!(f, "unsupported backend id: {b}"),
            Error::UnsupportedFlags(fl) => write!(f, "unsupported archive flags: 0x{fl:02x}"),
            Error::BackendNotEnabled(name) => {
                write!(f, "backend '{name}' is not enabled in this build (rebuild with --features {name})")
            }
            Error::UnexpectedEof(ctx) => write!(f, "unexpected end of input while reading {ctx}"),
            Error::TrailingBytes(n) => write!(f, "unexpected {n} trailing byte(s) after archive"),
            Error::CorruptData(msg) => write!(f, "corrupt archive data: {msg}"),
            Error::SizeLimitExceeded { actual, limit } => {
                write!(f, "expanded size {actual} exceeds limit {limit}")
            }
            Error::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Error::InvalidRef(msg) => write!(f, "invalid reference .olean: {msg}"),
            Error::RefMismatch { index, reason } => {
                write!(f, "reference context #{index} mismatch: {reason}")
            }
            Error::ChecksumMismatch {
                segment,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 mismatch on segment #{segment}: expected {}, got {}",
                hex_bytes(expected),
                hex_bytes(actual)
            ),
            Error::Codec(msg) => write!(f, "codec error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

pub fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}
