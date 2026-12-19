//! Specialized bit-exact lossless compressor and decompressor for Lean 4
//! `.olean` artifacts (`.olean`, `.olean.server`, `.olean.private`).

pub mod backend;
pub mod error;
pub mod format;
mod io_bits;
mod lean_hash;
pub mod mpz_codec;
mod olean;
pub mod transform;

pub use backend::Backend;
pub use error::{hex_bytes, Error, Result};
pub use format::{
    compress_segments, compress_segments_to_writer, decompress_segments,
    decompress_segments_to_writers, inspect, inspect_header, sha256_bytes, verify,
    verify_with_opts, ArchiveHeaderInfo, ArchiveInfo, ArchiveMode, CompressOptions, DecodedSegment,
    DecompressOptions, RefInfo, SegmentInfo, SegmentInput, SegmentKind, StreamStat,
    DEFAULT_MAX_EXPANDED_BYTES, MAGIC, VERSION,
};
pub use transform::{TransformMode, STREAM_NAMES};
