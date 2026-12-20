//! Columnar structural transform (`S12` / `S11` / `S4`) for Lean 4 `.olean` segments.
//!
//! Key transformations (all 100% bit-exact lossless):
//! 1. Speculative bottom-up `Name`/`Level`/`Expr` hash & `Data` reconstruction
//!    guarded by a 1-bit flag.
//! 2. Right-to-left DFS post-order unreferenced-node stack matching Lean's
//!    `object_compactor::insert_constructor` / `insert_array` left-to-right DFS.
//! 3. Shared-only object ID compaction (only objects referenced non-top enter
//!    `sid_to_obj`), 2-tier delta-sorted top-4096 hot table, role-split pointer
//!    streams, prefix-varint with inline small scalars (no `<< 1` waste).
//! 4. `S12` (v0.3.0 default):
//!    - Fixes `MRU-64` code-space placement so MRU hits occupy 1-byte codes
//!      right after `t0` (`t0 -> MRU-64 -> t1 -> miss`),
//!    - Curried application spine predictor `(spine_head, arg_pos) -> last-4 args`
//!      on `ptr_app_arg` (bounded direct-mapped table, zero metadata overhead),
//!    - Prefix-varint lead/tail stream split (`ptr_app_fn_tail`, `ptr_app_arg_tail`,
//!      `ptr_other_tail`) so LZ77/FSE model structural codes cleanly,
//!    - Selective per-plane Gray-XOR bit-plane coding on adaptive `TAG_MPZ` chunks.
//! 5. Sorted delta-coded external pointer deduplication table (for standalone
//!    `.olean.private` compressed without `--ref`).
//! 6. Optional read-only `--ref` context segments forming the prefix of the
//!    unified object-ID space (not emitted into the archive payload).
//! 7. Zero-overhead exception escape stream (`exc_bits` + `exc_bytes`) activated
//!    only when a segment contains non-standard `m_rc`, `cs_sz`, `other`, `str_len`,
//!    non-NUL/non-UTF-8 string, `mpz.d`, or non-zero alignment padding.

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::io_bits::{
    get_pv, get_pv_split, get_uleb, put_pv, put_pv_split, put_uleb, r_u64, take_slice, take_u8,
    BitReader, BitWriter, Cursor,
};
use crate::lean_hash::{RefVal, SemState};
use crate::mpz_codec::{
    LimbsChunk, MpzDecoder, MpzEncoder, MPZ_ADAPTIVE_MIN_SINGLE_BYTES, MPZ_ADAPTIVE_MIN_TOTAL_BYTES,
};
use crate::olean::{
    align8, inspect_object, inspect_object_fast, mpz_limb_bytes, scan_segment, scan_segment_with,
    AddrIndex, OleanHeader, ScannedSegment, TAG_ARRAY, TAG_MAX_CTOR, TAG_MPZ, TAG_SCALAR_ARRAY,
    TAG_STRING,
};
use crate::transform_s13;
use rustc_hash::{FxHashMap, FxHashSet};

pub const NUM_STREAMS_V1: usize = 26;
pub const NUM_STREAMS_S12: usize = 29;
pub const NUM_STREAMS: usize = NUM_STREAMS_V1;
pub const MAX_STREAMS: usize = NUM_STREAMS_S12;

pub(crate) const NUM_PTR_ROLES: usize = 9;
pub(crate) const HOT_K: usize = 4096;
pub(crate) const MRU_CAP_MAX: usize = 64;
pub(crate) const SPINE_K: usize = 4;
const MAX_SHAPES: usize = 216;
pub(crate) const APP_FOLD_BASE: u8 = 216; // 216..=219 for Expr.app (5,2,8) with 2-bit top mask
pub(crate) const SHAPE_ESCAPE: u8 = 220;

// Compact pointer code space (no `<< 1` wasted bit):
//   0         -> external pointer index (prefix-varint in `ptr_ext`)
//   1..=8     -> inline scalar 0..=7
//   9         -> escape scalar (uleb128(v - 8), in tail stream for S12/S13)
//   10..      -> object ref code:
//                S11/S4: hot (t0+t1) -> mru -> shared_id
//                S12:    [spine(0..4) for ptr_app_arg] -> t0 -> mru -> t1 -> shared_id
//                S13:    [pred(0..4) for ptr_app_fn & ptr_app_arg] -> t0 -> mru -> t1 -> shared_id
pub(crate) const SC_SMALL: u64 = 8;
pub(crate) const OBJ_BASE: u64 = 2 + SC_SMALL;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformMode {
    /// v0.1/v0.2 compatible: role-split + 2-tier hot-4096 + per-role MRU-64 (delta on miss).
    S11 = 1,
    /// v0.1/v0.2 compatible: role-split + 2-tier hot-4096 + absolute `shared_id` (no MRU).
    S4 = 2,
    /// v0.3.0 compatible: fixed 1B MRU + curried spine predictor + varint-split + selective Gray MPZ.
    S12 = 3,
    /// v0.4.0 default: canonical Pre-Order DFS + SPINE(k) flattening + ptr_app_fn predictor +
    /// context-adaptive binary range coder (shared_bits/inline_bits) + Pcodec/bitSplit MPZ.
    S13 = 4,
}

impl TransformMode {
    #[inline(always)]
    pub fn num_streams(self) -> usize {
        match self {
            TransformMode::S11 | TransformMode::S4 => NUM_STREAMS_V1,
            TransformMode::S12 | TransformMode::S13 => NUM_STREAMS_S12,
        }
    }

    #[inline(always)]
    fn mru_cap(self) -> usize {
        match self {
            TransformMode::S11 | TransformMode::S12 | TransformMode::S13 => MRU_CAP_MAX,
            TransformMode::S4 => 0,
        }
    }

    #[inline(always)]
    fn use_delta_on_miss(self) -> bool {
        matches!(self, TransformMode::S11 | TransformMode::S12 | TransformMode::S13)
    }

    #[inline(always)]
    pub fn is_s12(self) -> bool {
        matches!(self, TransformMode::S12)
    }

    #[inline(always)]
    pub fn is_s13(self) -> bool {
        matches!(self, TransformMode::S13)
    }

    pub fn name(self) -> &'static str {
        match self {
            TransformMode::S11 => "s11",
            TransformMode::S4 => "s4",
            TransformMode::S12 => "s12",
            TransformMode::S13 => "s13",
        }
    }
}

pub struct EncodedStreams {
    pub has_exceptions: bool,
    pub mpz_adaptive: bool,
    pub streams: Vec<Vec<u8>>,
}

pub const STREAM_META: usize = 0;
pub const STREAM_TOKENS: usize = 1;
pub const STREAM_PTRS_BASE: usize = 2; // 2..=10
pub const STREAM_PTR_EXT: usize = 11;
pub const STREAM_TOP_BITS: usize = 12;
pub const STREAM_SHARED_BITS: usize = 13;
pub const STREAM_PRED_FLAGS: usize = 14;
pub const STREAM_EXTRA_BYTE: usize = 15;
pub const STREAM_SCALARS_8: usize = 16;
pub const STREAM_SCALARS_OTHER: usize = 17;
pub const STREAM_ARR_LENS: usize = 18;
pub const STREAM_STR_LENS: usize = 19;
pub const STREAM_STR_BYTES: usize = 20;
pub const STREAM_SARR: usize = 21;
pub const STREAM_MPZ: usize = 22;
pub const STREAM_OTHER_OBJ: usize = 23;
pub const STREAM_EXC_BITS: usize = 24;
pub const STREAM_EXC_BYTES: usize = 25;
// S12 varint-split continuation tail streams (26..=28, total 29 <= 32 raw_mask bits).
pub const STREAM_PTR_APP_FN_TAIL: usize = 26;
pub const STREAM_PTR_APP_ARG_TAIL: usize = 27;
pub const STREAM_PTR_OTHER_TAIL: usize = 28;

pub const STREAM_NAMES: [&str; MAX_STREAMS] = [
    "meta",
    "tokens",
    "ptr_main",
    "ptr_app_fn",
    "ptr_app_arg",
    "ptr_bind_name",
    "ptr_bind_ty",
    "ptr_bind_body",
    "ptr_const",
    "ptr_name",
    "ptr_arr",
    "ptr_ext",
    "top_bits",
    "shared_bits",
    "pred_flags",
    "extra_byte",
    "scalars_8",
    "scalars_other",
    "arr_lens",
    "str_lens",
    "str_bytes",
    "sarr",
    "mpz",
    "other_obj",
    "exc_bits",
    "exc_bytes",
    "ptr_app_fn_tail",
    "ptr_app_arg_tail",
    "ptr_other_tail",
];

#[inline(always)]
pub(crate) fn tail_stream_for_role(role: usize) -> usize {
    match role {
        1 => STREAM_PTR_APP_FN_TAIL,
        2 => STREAM_PTR_APP_ARG_TAIL,
        _ => STREAM_PTR_OTHER_TAIL,
    }
}

/// Append-only output sink used by [`decode_to_sinks`] so library callers can
/// decode into `Vec<u8>` while CLI `decompress`/`verify` stream straight to disk
/// + incremental SHA-256 with bounded RAM.
pub trait SegmentSink {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()>;
    fn write_zeros(&mut self, n: usize) -> Result<()>;

    #[inline(always)]
    fn write_u8(&mut self, b: u8) -> Result<()> {
        self.write_bytes(&[b])
    }
}

pub struct VecSink(pub Vec<u8>);

impl VecSink {
    pub fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }
}

impl SegmentSink for VecSink {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.0.extend_from_slice(bytes);
        Ok(())
    }

    #[inline(always)]
    fn write_zeros(&mut self, n: usize) -> Result<()> {
        self.0.resize(self.0.len() + n, 0);
        Ok(())
    }

    #[inline(always)]
    fn write_u8(&mut self, b: u8) -> Result<()> {
        self.0.push(b);
        Ok(())
    }
}

/// Stack-allocated inline MRU cache (zero heap indirection, L1 hot).
pub(crate) struct Mru {
    buf: [u32; MRU_CAP_MAX],
    len: usize,
    cap: usize,
}

impl Mru {
    pub(crate) fn new(cap: usize) -> Self {
        debug_assert!(cap <= MRU_CAP_MAX);
        Self {
            buf: [0u32; MRU_CAP_MAX],
            len: 0,
            cap,
        }
    }

    #[inline]
    pub(crate) fn find_and_touch(&mut self, id: u32) -> Option<usize> {
        let len = self.len;
        let slice = &mut self.buf[..len];
        for i in 0..len {
            if slice[i] == id {
                if i > 0 {
                    slice.copy_within(0..i, 1);
                    slice[0] = id;
                }
                return Some(i);
            }
        }
        self.push(id);
        None
    }

    #[inline]
    pub(crate) fn get_and_touch(&mut self, idx: usize) -> Option<u32> {
        if idx >= self.len {
            return None;
        }
        let id = self.buf[idx];
        if idx > 0 {
            self.buf.copy_within(0..idx, 1);
            self.buf[0] = id;
        }
        Some(id)
    }

    #[inline]
    pub(crate) fn push(&mut self, id: u32) {
        if self.cap == 0 {
            return;
        }
        if self.len < self.cap {
            if self.len > 0 {
                self.buf.copy_within(0..self.len, 1);
            }
            self.buf[0] = id;
            self.len += 1;
        } else {
            self.buf.copy_within(0..self.cap - 1, 1);
            self.buf[0] = id;
        }
    }
}

/// Bounded direct-mapped curried spine predictor `(spine_head, arg_pos) -> last-4 args`.
/// Table size is a deterministic function of `n_total_objs` (6 KiB ..= 1.5 MiB),
/// so encoder and decoder stay 100% lockstep with zero metadata overhead.
#[derive(Clone, Copy, Default)]
struct SpineEntry {
    key: u64,
    slots: [u32; SPINE_K],
    len: u8,
}

pub(crate) struct SpineTable {
    entries: Vec<SpineEntry>,
    mask: usize,
}

impl SpineTable {
    pub(crate) fn for_objs(n_total_objs: usize) -> Self {
        let sz = (n_total_objs / 8)
            .clamp(256, 65536)
            .next_power_of_two()
            .min(65536);
        Self {
            entries: vec![SpineEntry::default(); sz],
            mask: sz - 1,
        }
    }

    #[inline(always)]
    fn slot_idx(&self, key: u64) -> usize {
        ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize) & self.mask
    }

    #[inline]
    pub(crate) fn find_and_touch(&mut self, key: u64, tid: u32) -> Option<usize> {
        let idx = self.slot_idx(key);
        let e = &mut self.entries[idx];
        if e.len > 0 && e.key == key {
            let n = e.len as usize;
            for i in 0..n {
                if e.slots[i] == tid {
                    if i > 0 {
                        e.slots.copy_within(0..i, 1);
                        e.slots[0] = tid;
                    }
                    return Some(i);
                }
            }
            e.slots.copy_within(0..SPINE_K - 1, 1);
            e.slots[0] = tid;
            if n < SPINE_K {
                e.len = (n + 1) as u8;
            }
            None
        } else {
            e.key = key;
            e.slots[0] = tid;
            e.len = 1;
            None
        }
    }

    #[inline]
    pub(crate) fn get_and_touch(&mut self, key: u64, slot: usize) -> Option<u32> {
        let idx = self.slot_idx(key);
        let e = &mut self.entries[idx];
        if e.len == 0 || e.key != key || slot >= e.len as usize {
            return None;
        }
        let tid = e.slots[slot];
        if slot > 0 {
            e.slots.copy_within(0..slot, 1);
            e.slots[0] = tid;
        }
        Some(tid)
    }

    #[inline]
    pub(crate) fn push(&mut self, key: u64, tid: u32) {
        let idx = self.slot_idx(key);
        let e = &mut self.entries[idx];
        if e.len > 0 && e.key == key {
            e.slots.copy_within(0..SPINE_K - 1, 1);
            e.slots[0] = tid;
            if (e.len as usize) < SPINE_K {
                e.len += 1;
            }
        } else {
            e.key = key;
            e.slots[0] = tid;
            e.len = 1;
        }
    }
}

#[inline(always)]
pub(crate) fn ptr_role(tag: u8, nobj: u8, sc_len: u16, i: usize) -> usize {
    if tag == 5 && nobj == 2 && sc_len == 8 {
        if i == 0 {
            1
        } else {
            2
        }
    } else if (tag == 6 || tag == 7) && nobj == 3 && sc_len == 16 {
        3 + i
    } else if tag == 4 && nobj == 2 && sc_len == 8 {
        6
    } else if (tag == 1 || tag == 2) && nobj == 2 && sc_len == 8 {
        7
    } else {
        0
    }
}

#[inline(always)]
pub(crate) fn resolve_ptr(scanned: &[ScannedSegment], p: u64, cur_id: u32) -> RefVal {
    if p & 1 == 1 {
        return RefVal::Scalar(p >> 1);
    }
    if p & 7 == 0 {
        for s in scanned {
            let off = p.wrapping_sub(s.header.base_addr);
            if off < s.len as u64 {
                if let Some(tid) = s.addr_index.lookup((off >> 3) as usize) {
                    if tid < cur_id {
                        return RefVal::Obj(tid);
                    }
                }
            }
        }
    }
    RefVal::Ext(p)
}

#[inline(always)]
fn resolve_ptr_live(
    prev_scanned: &[ScannedSegment],
    cur_base: u64,
    cur_len: usize,
    cur_idx: &AddrIndex,
    p: u64,
    cur_id: u32,
) -> RefVal {
    if p & 1 == 1 {
        return RefVal::Scalar(p >> 1);
    }
    if p & 7 == 0 {
        // Fast path: most pointers refer into the current segment.
        let off = p.wrapping_sub(cur_base);
        if off < cur_len as u64 {
            if let Some(tid) = cur_idx.lookup((off >> 3) as usize) {
                if tid < cur_id {
                    return RefVal::Obj(tid);
                }
            }
        }
        for s in prev_scanned {
            let soff = p.wrapping_sub(s.header.base_addr);
            if soff < s.len as u64 {
                if let Some(tid) = s.addr_index.lookup((soff >> 3) as usize) {
                    if tid < cur_id {
                        return RefVal::Obj(tid);
                    }
                }
            }
        }
    }
    RefVal::Ext(p)
}

/// Populate `SemState` (and optionally `obj_addrs` and `S12`/`S13` spine state) for read-only
/// reference segments. Executed identically on encode and decode.
pub(crate) fn populate_ref_semantics(
    ref_segs: &[&[u8]],
    scanned_refs: &[ScannedSegment],
    sem: &mut SemState,
    mut obj_addrs: Option<&mut Vec<u64>>,
    mut spine: Option<(&mut Vec<u32>, &mut Vec<u8>)>,
) {
    let mut refs_buf = Vec::with_capacity(16);
    let mut cur_id = 0u32;
    for (si, &b) in ref_segs.iter().enumerate() {
        let hdr = &scanned_refs[si].header;
        let mut at = hdr.header_len + 8;
        while at < b.len() {
            if let Some(addrs) = obj_addrs.as_deref_mut() {
                addrs.push(hdr.base_addr.wrapping_add(at as u64));
            }
            sem.push_empty();
            let oh = inspect_object(b, at, hdr).expect("ref segment already scanned");
            if oh.tag <= TAG_MAX_CTOR {
                let nobj = oh.other;
                let sc_len = oh.sz - 8 - (nobj as u16) * 8;
                refs_buf.clear();
                for i in 0..nobj as usize {
                    let p = r_u64(b, at + 8 + i * 8).unwrap();
                    refs_buf.push(resolve_ptr(scanned_refs, p, cur_id));
                }
                if let Some((ref mut sh, ref mut sd)) = spine {
                    if oh.tag == 5 && nobj == 2 && sc_len == 8 {
                        if let RefVal::Obj(fid) = refs_buf[0] {
                            sh.push(sh[fid as usize]);
                            sd.push(sd[fid as usize].saturating_add(1));
                        } else {
                            sh.push(cur_id);
                            sd.push(0);
                        }
                    } else {
                        sh.push(cur_id);
                        sd.push(0);
                    }
                }
                if sc_len == 8 || sc_len == 16 {
                    let (cands, nc) = sem.predict(oh.tag, nobj, sc_len, &refs_buf);
                    if nc > 0 {
                        let sc_off = at + 8 + (nobj as usize) * 8;
                        let actual = r_u64(b, sc_off).unwrap();
                        let pad_ok =
                            sc_len == 8 || b[sc_off + 9..sc_off + 16].iter().all(|&x| x == 0);
                        if pad_ok {
                            for &(k, v) in &cands[..nc] {
                                if v == actual {
                                    sem.flags[cur_id as usize] |= k;
                                    sem.val[cur_id as usize] = actual;
                                    break;
                                }
                            }
                        }
                    }
                }
                sem.record_aux_ctor(cur_id as usize, oh.tag, nobj, sc_len, &refs_buf);
            } else {
                if let Some((ref mut sh, ref mut sd)) = spine {
                    sh.push(cur_id);
                    sd.push(0);
                }
                if oh.tag == TAG_STRING {
                    let n = r_u64(b, at + 8).unwrap() as usize;
                    let s = &b[at + 32..at + 32 + n - 1];
                    sem.record_string(cur_id as usize, s);
                } else if oh.tag == TAG_MPZ {
                    let meta8 = &b[at + 8..at + 16];
                    let limbs = &b[at + 24..at + oh.raw_len];
                    sem.record_mpz(cur_id as usize, hdr.is_gmp(), meta8, limbs);
                }
            }
            at += oh.aligned_len;
            cur_id += 1;
        }
    }
}

/// Encode `segs` (with optional read-only `ref_segs` prefix) into columnar streams.
/// Returns `Ok(None)` if any segment in `segs` is not a cleanly-framed v1/v2 `.olean`
/// (caller should fall back to raw compression). Returns `Err(Error::InvalidRef)` if
/// an explicitly supplied reference segment is invalid.
pub fn encode(
    segs: &[&[u8]],
    ref_segs: &[&[u8]],
    mode: TransformMode,
    backend: Backend,
    level: i32,
    threads: usize,
) -> Result<Option<EncodedStreams>> {
    if mode.is_s13() {
        return transform_s13::encode(segs, ref_segs, backend, level, threads);
    }
    let mut scanned = Vec::with_capacity(ref_segs.len() + segs.len());
    let mut next_id = 0u32;
    for (i, &r) in ref_segs.iter().enumerate() {
        let Some(sc) = scan_segment(r, &mut next_id) else {
            return Err(Error::InvalidRef(format!(
                "reference #{i} is not a supported v1/v2 .olean"
            )));
        };
        scanned.push(sc);
    }
    let n_ref_objs = next_id as usize;

    // Fused Pass 1: validate framing + build AddrIndex + simulate DFS stack + count non-top refs
    // + collect unique external pointers in ONE pass over the input segments!
    let mut has_exceptions = false;
    let mut total_mpz_bytes = 0u64;
    let mut max_mpz_bytes = 0usize;
    let est_objs: usize = segs.iter().map(|s| (s.len() / 48).min(8_000_000)).sum();
    let mut nontop_cnt = Vec::with_capacity(n_ref_objs.saturating_add(est_objs));
    nontop_cnt.resize(n_ref_objs, 0u32);
    let mut ext_set: FxHashSet<u64> = FxHashSet::default();
    let mut stack_sim: Vec<u32> = Vec::with_capacity(4096);

    for &b in segs {
        stack_sim.clear();
        let blen = b.len();
        let Some(sc) = scan_segment_with(b, &mut next_id, |hdr, cur_id, at, oh, cur_idx| {
            nontop_cnt.push(0);
            if oh.tag <= TAG_MAX_CTOR {
                let nobj = oh.other as usize;
                for i in (0..nobj).rev() {
                    let p = u64::from_le_bytes(
                        b[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap(),
                    );
                    match resolve_ptr_live(&scanned, hdr.base_addr, blen, cur_idx, p, cur_id) {
                        RefVal::Obj(tid) => {
                            if stack_sim.last() == Some(&tid) {
                                stack_sim.pop();
                            } else {
                                nontop_cnt[tid as usize] += 1;
                            }
                        }
                        RefVal::Ext(w) => {
                            ext_set.insert(w);
                        }
                        RefVal::Scalar(_) => {}
                    }
                }
            } else if oh.tag == TAG_ARRAY {
                let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                for i in (0..n).rev() {
                    let p = u64::from_le_bytes(
                        b[at + 24 + i * 8..at + 32 + i * 8].try_into().unwrap(),
                    );
                    match resolve_ptr_live(&scanned, hdr.base_addr, blen, cur_idx, p, cur_id) {
                        RefVal::Obj(tid) => {
                            if stack_sim.last() == Some(&tid) {
                                stack_sim.pop();
                            } else {
                                nontop_cnt[tid as usize] += 1;
                            }
                        }
                        RefVal::Ext(w) => {
                            ext_set.insert(w);
                        }
                        RefVal::Scalar(_) => {}
                    }
                }
            }
            stack_sim.push(cur_id);
        }) else {
            return Ok(None);
        };
        has_exceptions |= sc.has_exceptions;
        total_mpz_bytes = total_mpz_bytes.saturating_add(sc.mpz_bytes);
        max_mpz_bytes = max_mpz_bytes.max(sc.max_mpz_bytes);
        scanned.push(sc);
    }
    let n_total_objs = next_id as usize;
    let is_s12 = mode.is_s12();
    let mpz_adaptive = backend != Backend::None
        && (max_mpz_bytes >= MPZ_ADAPTIVE_MIN_SINGLE_BYTES
            || total_mpz_bytes >= MPZ_ADAPTIVE_MIN_TOTAL_BYTES);
    let mut mpz_enc = if mpz_adaptive {
        Some(MpzEncoder::new_with_opts(backend, level, is_s12, threads)?)
    } else {
        None
    };

    // Build sorted external pointer table (empty on complete 3-part bundles).
    let mut ext_ptrs: Vec<u64> = ext_set.into_iter().collect();
    ext_ptrs.sort_unstable();

    // Build 2-tier delta-sorted hot table (count >= 3, capped at HOT_K).
    let mru_cap = mode.mru_cap();
    let mut cands: Vec<(u32, u32)> = nontop_cnt
        .iter()
        .enumerate()
        .filter_map(|(id, &c)| if c >= 3 { Some((c, id as u32)) } else { None })
        .collect();
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    cands.truncate(HOT_K);
    let spine_reserve = if is_s12 { SPINE_K } else { 0 };
    let t0_cap = (192usize - OBJ_BASE as usize - mru_cap - spine_reserve).min(cands.len());
    let mut t0: Vec<u32> = cands[..t0_cap].iter().map(|&(_, id)| id).collect();
    let mut t1: Vec<u32> = cands[t0_cap..].iter().map(|&(_, id)| id).collect();
    t0.sort_unstable();
    t1.sort_unstable();

    let mut hot_slot = vec![u32::MAX; if cands.is_empty() { 0 } else { n_total_objs }];
    let t0_len = t0.len();
    let hot_n = t0_len + t1.len();
    for (k, &id) in t0.iter().chain(t1.iter()).enumerate() {
        hot_slot[id as usize] = k as u32;
        nontop_cnt[id as usize] = 0; // hot objects don't occupy shared_id slots
    }

    let n_streams = mode.num_streams();
    let mut streams: Vec<Vec<u8>> = (0..n_streams).map(|_| Vec::new()).collect();

    // Write `meta`: segment headers + obj counts, external ptrs, 2-tier hot ids, (shapes appended later).
    {
        let meta = &mut streams[STREAM_META];
        for (si, &b) in segs.iter().enumerate() {
            let sc = &scanned[ref_segs.len() + si];
            let hlen = sc.header.header_len;
            put_uleb(meta, hlen as u64);
            meta.extend_from_slice(&b[..hlen + 8]);
            put_uleb(meta, sc.obj_count as u64);
        }
        put_uleb(meta, ext_ptrs.len() as u64);
        let mut prev_ext = 0u64;
        for &w in &ext_ptrs {
            put_uleb(meta, w - prev_ext);
            prev_ext = w;
        }
        for tier in [&t0, &t1] {
            put_uleb(meta, tier.len() as u64);
            let mut prev = 0u32;
            for &id in tier {
                put_uleb(meta, (id - prev) as u64);
                prev = id;
            }
        }
    }

    // Initialize semantics, spine state (S12 only), and shared-IDs for read-only reference prefix.
    let mut sem = SemState::with_capacity(n_total_objs);
    let mut spine_head = if is_s12 {
        Vec::with_capacity(n_total_objs)
    } else {
        Vec::new()
    };
    let mut spine_depth = if is_s12 {
        Vec::with_capacity(n_total_objs)
    } else {
        Vec::new()
    };
    if is_s12 {
        populate_ref_semantics(
            ref_segs,
            &scanned[..ref_segs.len()],
            &mut sem,
            None,
            Some((&mut spine_head, &mut spine_depth)),
        );
    } else {
        populate_ref_semantics(ref_segs, &scanned[..ref_segs.len()], &mut sem, None, None);
    }

    let mut bw_pred = BitWriter::new();
    let mut bw_top = BitWriter::new();
    let mut bw_shared = BitWriter::new();
    let mut bw_exc = BitWriter::new();

    let mut obj_sid = vec![u32::MAX; n_total_objs];
    let mut cur_sid = 0u32;
    for id in 0..n_ref_objs {
        let is_sh = nontop_cnt[id] > 0;
        bw_shared.push(is_sh);
        if is_sh {
            obj_sid[id] = cur_sid;
            cur_sid += 1;
        }
    }

    let mut shape_map: FxHashMap<(u8, u8, u16), u8> = FxHashMap::default();
    let mut shape_list: Vec<(u8, u8, u16)> = Vec::new();
    let mut stack: Vec<u32> = Vec::with_capacity(4096);
    let mut mrus: [Mru; NUM_PTR_ROLES] = std::array::from_fn(|_| Mru::new(mru_cap));
    let mut sp_tab = if is_s12 {
        Some(SpineTable::for_objs(n_total_objs))
    } else {
        None
    };
    let mut refs_buf = Vec::with_capacity(16);
    let mut top_buf = Vec::with_capacity(16);
    let delta_miss = mode.use_delta_on_miss();

    // Pointer encoder for S11/S4 (legacy wire format).
    let enc_ref_v1 = |r: RefVal,
                      cur_sid: u32,
                      obj_sid: &[u32],
                      dst: &mut Vec<u8>,
                      ptr_ext: &mut Vec<u8>,
                      mru: &mut Mru| {
        match r {
            RefVal::Ext(w) => {
                dst.push(0);
                let idx = ext_ptrs.binary_search(&w).expect("ext ptr recorded in pass 1");
                put_pv(ptr_ext, idx as u64);
            }
            RefVal::Scalar(v) => {
                if v < SC_SMALL {
                    dst.push(1 + v as u8);
                } else {
                    dst.push(1 + SC_SMALL as u8);
                    put_uleb(dst, v - SC_SMALL);
                }
            }
            RefVal::Obj(tid) => {
                if hot_n > 0 {
                    let hs = hot_slot[tid as usize];
                    if hs != u32::MAX {
                        put_pv(dst, OBJ_BASE + hs as u64);
                        return;
                    }
                }
                if mru_cap > 0 {
                    if let Some(slot) = mru.find_and_touch(tid) {
                        put_pv(dst, OBJ_BASE + (hot_n + slot) as u64);
                        return;
                    }
                }
                let sid = obj_sid[tid as usize];
                debug_assert_ne!(sid, u32::MAX);
                let v = if delta_miss {
                    (cur_sid - sid - 1) as u64
                } else {
                    sid as u64
                };
                put_pv(dst, OBJ_BASE + (hot_n + mru_cap) as u64 + v);
            }
        }
    };

    // Pointer encoder for S12 (fixed 1B MRU + optional curried spine + varint-split).
    let enc_ref_s12 = |r: RefVal,
                       cur_sid: u32,
                       obj_sid: &[u32],
                       lead: &mut Vec<u8>,
                       tail: &mut Vec<u8>,
                       ptr_ext: &mut Vec<u8>,
                       mru: &mut Mru,
                       sp: Option<(&mut SpineTable, Option<u64>)>| {
        match r {
            RefVal::Ext(w) => {
                lead.push(0);
                let idx = ext_ptrs.binary_search(&w).expect("ext ptr recorded in pass 1");
                put_pv(ptr_ext, idx as u64);
            }
            RefVal::Scalar(v) => {
                if v < SC_SMALL {
                    lead.push(1 + v as u8);
                } else {
                    lead.push(1 + SC_SMALL as u8);
                    put_uleb(tail, v - SC_SMALL);
                }
            }
            RefVal::Obj(tid) => {
                let spine_k = if sp.is_some() { SPINE_K } else { 0 };
                if let Some((tab, Some(sk))) = sp {
                    if let Some(slot) = tab.find_and_touch(sk, tid) {
                        lead.push((OBJ_BASE as usize + slot) as u8);
                        return;
                    }
                }
                let base = OBJ_BASE + spine_k as u64;
                if hot_n > 0 {
                    let hs = hot_slot[tid as usize];
                    if hs != u32::MAX {
                        let hs_u = hs as usize;
                        if hs_u < t0_len {
                            // Tier 0: 1-byte code right after spine slots.
                            lead.push((base + hs_u as u64) as u8);
                        } else {
                            // Tier 1: placed AFTER the 64 1-byte MRU slots.
                            put_pv_split(lead, tail, base + (mru_cap + hs_u) as u64);
                        }
                        return;
                    }
                }
                if let Some(slot) = mru.find_and_touch(tid) {
                    // MRU-64: guaranteed 1-byte code (< 192)!
                    lead.push((base + (t0_len + slot) as u64) as u8);
                    return;
                }
                let sid = obj_sid[tid as usize];
                debug_assert_ne!(sid, u32::MAX);
                let delta = (cur_sid - sid - 1) as u64;
                put_pv_split(lead, tail, base + (hot_n + mru_cap) as u64 + delta);
            }
        }
    };

    let mut cur_id = n_ref_objs as u32;
    for (si, &b) in segs.iter().enumerate() {
        stack.clear();
        let hdr = &scanned[ref_segs.len() + si].header;
        let mut at = hdr.header_len + 8;
        while at < b.len() {
            sem.push_empty();
            let oh = if has_exceptions {
                inspect_object(b, at, hdr).expect("segment already scanned")
            } else {
                inspect_object_fast(b, at, hdr)
            };
            let is_exc = !oh.is_standard;
            if has_exceptions {
                bw_exc.push(is_exc);
            }
            let pad = &b[at + oh.raw_len..at + oh.aligned_len];

            if oh.tag <= TAG_MAX_CTOR {
                let nobj = oh.other;
                let sc_len = oh.sz - 8 - (nobj as u16) * 8;
                refs_buf.clear();
                for i in 0..nobj as usize {
                    let p = u64::from_le_bytes(
                        b[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap(),
                    );
                    refs_buf.push(resolve_ptr(&scanned, p, cur_id));
                }
                top_buf.clear();
                top_buf.resize(nobj as usize, false);
                for i in (0..nobj as usize).rev() {
                    if let RefVal::Obj(tid) = refs_buf[i] {
                        if stack.last() == Some(&tid) {
                            stack.pop();
                            top_buf[i] = true;
                        }
                    }
                }
                let is_app = oh.tag == 5 && nobj == 2 && sc_len == 8;
                if is_app {
                    let mask = (top_buf[1] as u8) | ((top_buf[0] as u8) << 1);
                    streams[STREAM_TOKENS].push(APP_FOLD_BASE + mask);
                } else {
                    let code = if let Some(&c) = shape_map.get(&(oh.tag, nobj, sc_len)) {
                        c
                    } else if shape_list.len() < MAX_SHAPES {
                        let c = shape_list.len() as u8;
                        shape_list.push((oh.tag, nobj, sc_len));
                        shape_map.insert((oh.tag, nobj, sc_len), c);
                        c
                    } else {
                        SHAPE_ESCAPE
                    };
                    let tok = &mut streams[STREAM_TOKENS];
                    tok.push(code);
                    if code == SHAPE_ESCAPE {
                        tok.push(oh.tag);
                        tok.push(nobj);
                        put_uleb(tok, sc_len as u64);
                    }
                    for i in (0..nobj as usize).rev() {
                        bw_top.push(top_buf[i]);
                    }
                }

                if is_s12 {
                    if is_app {
                        // S12 Expr.app: encode `fn` (i=0) BEFORE `arg` (i=1) so decoder knows `fn`
                        // when predicting `arg` from the curried spine `(spine_head, depth)`!
                        if !top_buf[0] {
                            let (p_ext_split, tail_part) = streams.split_at_mut(STREAM_PTR_APP_FN_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s12(
                                refs_buf[0],
                                cur_sid,
                                &obj_sid,
                                &mut left[STREAM_PTRS_BASE + 1],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[1],
                                None,
                            );
                        }
                        let (sp_key, new_head, new_depth) = match refs_buf[0] {
                            RefVal::Obj(fid) => {
                                let h = spine_head[fid as usize];
                                let d = spine_depth[fid as usize];
                                let k = if d < 255 {
                                    Some(((h as u64) << 8) | (d as u64))
                                } else {
                                    None
                                };
                                (k, h, d.saturating_add(1))
                            }
                            _ => (None, cur_id, 0u8),
                        };
                        if !top_buf[1] {
                            let (p_ext_split, tail_part) =
                                streams.split_at_mut(STREAM_PTR_APP_ARG_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s12(
                                refs_buf[1],
                                cur_sid,
                                &obj_sid,
                                &mut left[STREAM_PTRS_BASE + 2],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[2],
                                Some((sp_tab.as_mut().unwrap(), sp_key)),
                            );
                        }
                        spine_head.push(new_head);
                        spine_depth.push(new_depth);
                    } else {
                        for i in (0..nobj as usize).rev() {
                            if top_buf[i] {
                                continue;
                            }
                            let role = ptr_role(oh.tag, nobj, sc_len, i);
                            let tail_idx = tail_stream_for_role(role);
                            let (p_ext_split, tail_part) = streams.split_at_mut(tail_idx);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s12(
                                refs_buf[i],
                                cur_sid,
                                &obj_sid,
                                &mut left[STREAM_PTRS_BASE + role],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[role],
                                None,
                            );
                        }
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                    }
                } else {
                    for i in (0..nobj as usize).rev() {
                        if top_buf[i] {
                            continue;
                        }
                        let role = ptr_role(oh.tag, nobj, sc_len, i);
                        let (left, right) = streams.split_at_mut(STREAM_PTR_EXT);
                        enc_ref_v1(
                            refs_buf[i],
                            cur_sid,
                            &obj_sid,
                            &mut left[STREAM_PTRS_BASE + role],
                            &mut right[0],
                            &mut mrus[role],
                        );
                    }
                }

                let sc = &b[at + 8 + (nobj as usize) * 8..at + oh.sz as usize];
                let mut handled = false;
                if sc_len == 8 || sc_len == 16 {
                    let (cands, nc) = sem.predict(oh.tag, nobj, sc_len, &refs_buf);
                    if nc > 0 {
                        let actual = u64::from_le_bytes(sc[..8].try_into().unwrap());
                        let zpad_ok = sc_len == 8 || sc[9..16].iter().all(|&x| x == 0);
                        let mut matched = None;
                        if zpad_ok {
                            for (ci, &(_, v)) in cands[..nc].iter().enumerate() {
                                if v == actual {
                                    matched = Some(ci);
                                    break;
                                }
                            }
                        }
                        if let Some(ci) = matched {
                            bw_pred.push(true);
                            if nc == 2 {
                                bw_pred.push(ci == 1);
                            }
                            if sc_len == 16 {
                                streams[STREAM_EXTRA_BYTE].push(sc[8]);
                            }
                            sem.flags[cur_id as usize] |= cands[ci].0;
                            sem.val[cur_id as usize] = actual;
                            handled = true;
                        } else {
                            bw_pred.push(false);
                        }
                    }
                }
                if !handled && sc_len > 0 {
                    let dst_idx = if sc_len == 8 {
                        STREAM_SCALARS_8
                    } else {
                        STREAM_SCALARS_OTHER
                    };
                    streams[dst_idx].extend_from_slice(sc);
                }
                sem.record_aux_ctor(cur_id as usize, oh.tag, nobj, sc_len, &refs_buf);
                if is_exc {
                    let exc = &mut streams[STREAM_EXC_BYTES];
                    exc.extend_from_slice(&b[at..at + 8]);
                    exc.extend_from_slice(pad);
                }
            } else {
                if is_s12 {
                    spine_head.push(cur_id);
                    spine_depth.push(0);
                }
                if oh.tag == TAG_ARRAY {
                    let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                    streams[STREAM_TOKENS].push(TAG_ARRAY);
                    put_uleb(&mut streams[STREAM_ARR_LENS], n as u64);
                    for i in (0..n).rev() {
                        let p = u64::from_le_bytes(
                            b[at + 24 + i * 8..at + 32 + i * 8].try_into().unwrap(),
                        );
                        let r = resolve_ptr(&scanned, p, cur_id);
                        if let RefVal::Obj(tid) = r {
                            if stack.last() == Some(&tid) {
                                stack.pop();
                                bw_top.push(true);
                                continue;
                            }
                        }
                        bw_top.push(false);
                        if is_s12 {
                            let (p_ext_split, tail_part) =
                                streams.split_at_mut(STREAM_PTR_OTHER_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s12(
                                r,
                                cur_sid,
                                &obj_sid,
                                &mut left[STREAM_PTRS_BASE + 8],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[8],
                                None,
                            );
                        } else {
                            let (left, right) = streams.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_v1(
                                r,
                                cur_sid,
                                &obj_sid,
                                &mut left[STREAM_PTRS_BASE + 8],
                                &mut right[0],
                                &mut mrus[8],
                            );
                        }
                    }
                    if is_exc {
                        streams[STREAM_EXC_BYTES].extend_from_slice(&b[at..at + 8]);
                    }
                } else if oh.tag == TAG_SCALAR_ARRAY {
                    let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                    streams[STREAM_TOKENS].push(TAG_SCALAR_ARRAY);
                    let sa = &mut streams[STREAM_SARR];
                    sa.push(oh.other);
                    put_uleb(sa, n as u64);
                    sa.extend_from_slice(&b[at + 24..at + oh.raw_len]);
                    if is_exc {
                        let exc = &mut streams[STREAM_EXC_BYTES];
                        exc.extend_from_slice(&b[at..at + 8]);
                        exc.extend_from_slice(pad);
                    }
                } else if oh.tag == TAG_STRING {
                    let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                    let slen = n - 1;
                    streams[STREAM_TOKENS].push(TAG_STRING);
                    put_uleb(&mut streams[STREAM_STR_LENS], slen as u64);
                    let s = &b[at + 32..at + 32 + slen];
                    streams[STREAM_STR_BYTES].extend_from_slice(s);
                    sem.record_string(cur_id as usize, s);
                    if is_exc {
                        let chars = r_u64(b, at + 24).unwrap();
                        let nul = b[at + 32 + slen];
                        let exc = &mut streams[STREAM_EXC_BYTES];
                        exc.extend_from_slice(&b[at..at + 8]);
                        put_uleb(exc, chars);
                        exc.push(nul);
                        exc.extend_from_slice(pad);
                    }
                } else if oh.tag == TAG_MPZ {
                    streams[STREAM_TOKENS].push(TAG_MPZ);
                    let meta8 = &b[at + 8..at + 16];
                    let limbs = &b[at + 24..at + oh.raw_len];
                    if let Some(ref mut me) = mpz_enc {
                        me.encode_mpz(&mut streams[STREAM_MPZ], meta8, limbs)?;
                    } else {
                        let mz = &mut streams[STREAM_MPZ];
                        mz.extend_from_slice(meta8);
                        mz.extend_from_slice(limbs);
                    }
                    sem.record_mpz(cur_id as usize, hdr.is_gmp(), meta8, limbs);
                    if is_exc {
                        let exc = &mut streams[STREAM_EXC_BYTES];
                        exc.extend_from_slice(&b[at..at + 8]);
                        exc.extend_from_slice(&b[at + 16..at + 24]);
                        exc.extend_from_slice(pad);
                    }
                } else {
                    streams[STREAM_TOKENS].push(oh.tag);
                    let oo = &mut streams[STREAM_OTHER_OBJ];
                    put_uleb(oo, oh.raw_len as u64);
                    oo.extend_from_slice(&b[at..at + oh.raw_len]);
                    if is_exc {
                        streams[STREAM_EXC_BYTES].extend_from_slice(pad);
                    }
                }
            }

            let is_sh = nontop_cnt[cur_id as usize] > 0;
            bw_shared.push(is_sh);
            if is_sh {
                obj_sid[cur_id as usize] = cur_sid;
                cur_sid += 1;
            }
            stack.push(cur_id);
            at += oh.aligned_len;
            cur_id += 1;
        }
    }

    streams[STREAM_PRED_FLAGS] = bw_pred.finish();
    streams[STREAM_TOP_BITS] = bw_top.finish();
    streams[STREAM_SHARED_BITS] = bw_shared.finish();
    if has_exceptions {
        streams[STREAM_EXC_BITS] = bw_exc.finish();
    }
    let meta = &mut streams[STREAM_META];
    put_uleb(meta, shape_list.len() as u64);
    for (t, no, sc) in shape_list {
        meta.push(t);
        meta.push(no);
        put_uleb(meta, sc as u64);
    }

    Ok(Some(EncodedStreams {
        has_exceptions,
        mpz_adaptive,
        streams,
    }))
}

/// Stream-decode columnar streams into caller-provided [`SegmentSink`]s (one per segment).
/// Supports in-memory `VecSink`, file-backed streaming `BufWriter + Sha256`, or zero-RAM `verify`.
#[allow(clippy::too_many_arguments)]
pub fn decode_to_sinks<S: SegmentSink>(
    streams: &[&[u8]],
    expected_seg_lens: &[usize],
    ref_segs: &[&[u8]],
    mode: TransformMode,
    has_exceptions: bool,
    mpz_adaptive: bool,
    backend: Backend,
    threads: usize,
    sinks: &mut [S],
) -> Result<()> {
    if mode.is_s13() {
        return transform_s13::decode_to_sinks(
            streams,
            expected_seg_lens,
            ref_segs,
            has_exceptions,
            mpz_adaptive,
            backend,
            threads,
            sinks,
        );
    }
    let expected_ns = mode.num_streams();
    if streams.len() != expected_ns {
        return Err(Error::CorruptData("unexpected stream slice count"));
    }
    if sinks.len() != expected_seg_lens.len() {
        return Err(Error::InvalidArgument("sink count mismatch".into()));
    }
    if !has_exceptions
        && (!streams[STREAM_EXC_BITS].is_empty() || !streams[STREAM_EXC_BYTES].is_empty())
    {
        return Err(Error::CorruptData("unexpected exception stream bytes"));
    }

    // Scan read-only reference prefix (already verified against header SHA-256).
    let mut scanned_refs = Vec::with_capacity(ref_segs.len());
    let mut next_ref_id = 0u32;
    for (i, &r) in ref_segs.iter().enumerate() {
        let Some(sc) = scan_segment(r, &mut next_ref_id) else {
            return Err(Error::InvalidRef(format!(
                "reference #{i} is not a supported v1/v2 .olean"
            )));
        };
        scanned_refs.push(sc);
    }
    let n_ref_objs = next_ref_id as usize;

    let mut mc = Cursor::new(streams[STREAM_META]);
    let nsegs = expected_seg_lens.len();
    let mut seg_headers: Vec<(OleanHeader, usize, usize)> = Vec::with_capacity(nsegs);
    let mut total_enc_objs = 0usize;

    for (si, &exp_len) in expected_seg_lens.iter().enumerate() {
        if exp_len & 7 != 0 {
            return Err(Error::CorruptData("segment length not 8-byte aligned"));
        }
        let hlen = mc.read_uleb_usize("header_len")?;
        if hlen != 56 && hlen != 88 {
            return Err(Error::CorruptData("invalid olean header length"));
        }
        let prefix_len = hlen + 8;
        if prefix_len > exp_len {
            return Err(Error::CorruptData("olean header exceeds segment length"));
        }
        let hdr_bytes = mc.read_exact(prefix_len, "olean header")?;
        let hdr = OleanHeader::parse(hdr_bytes)
            .ok_or(Error::CorruptData("invalid embedded olean header"))?;
        if hdr.header_len != hlen {
            return Err(Error::CorruptData("olean version/header_len mismatch"));
        }
        let cnt = mc.read_uleb_usize("obj_count")?;
        let max_objs = (exp_len - prefix_len) / 8;
        if cnt > max_objs {
            return Err(Error::CorruptData("obj_count exceeds segment capacity"));
        }
        total_enc_objs = total_enc_objs
            .checked_add(cnt)
            .ok_or(Error::CorruptData("total object count overflow"))?;
        sinks[si].write_bytes(hdr_bytes)?;
        seg_headers.push((hdr, cnt, exp_len));
    }

    let n_total_objs = n_ref_objs
        .checked_add(total_enc_objs)
        .ok_or(Error::CorruptData("total object count overflow"))?;
    if total_enc_objs > streams[STREAM_TOKENS].len() {
        return Err(Error::CorruptData("obj_count exceeds token stream length"));
    }

    let ext_n = mc.read_uleb_usize("ext_ptrs_len")?;
    if ext_n > mc.remaining() {
        return Err(Error::UnexpectedEof("ext_ptrs"));
    }
    let mut ext_ptrs = Vec::with_capacity(ext_n);
    let mut prev_ext = 0u64;
    for _ in 0..ext_n {
        let d = mc.read_uleb()?;
        prev_ext = prev_ext
            .checked_add(d)
            .ok_or(Error::CorruptData("ext_ptr overflow"))?;
        ext_ptrs.push(prev_ext);
    }

    let mut hot_ids = Vec::new();
    let mut t0_len = 0usize;
    for tier_idx in 0..2 {
        let tn = mc.read_uleb_usize("hot_tier_len")?;
        if tn > HOT_K || hot_ids.len() + tn > HOT_K || tn > mc.remaining() {
            return Err(Error::CorruptData("invalid hot table length"));
        }
        if tier_idx == 0 {
            t0_len = tn;
        }
        let mut prev = 0u32;
        for _ in 0..tn {
            let d = mc.read_uleb()?;
            let d32 = u32::try_from(d).map_err(|_| Error::CorruptData("hot id overflow"))?;
            prev = prev
                .checked_add(d32)
                .ok_or(Error::CorruptData("hot id overflow"))?;
            if prev as usize >= n_total_objs {
                return Err(Error::CorruptData("hot id out of range"));
            }
            hot_ids.push(prev);
        }
    }

    let nshapes = mc.read_uleb_usize("nshapes")?;
    if nshapes > MAX_SHAPES {
        return Err(Error::CorruptData("shape dictionary exceeds maximum"));
    }
    let mut shapes = Vec::with_capacity(nshapes);
    for _ in 0..nshapes {
        let t = mc.read_u8("shape.tag")?;
        let no = mc.read_u8("shape.nobj")?;
        let sc =
            u16::try_from(mc.read_uleb()?).map_err(|_| Error::CorruptData("shape.sc_len"))?;
        shapes.push((t, no, sc));
    }
    mc.finish()?;

    let is_s12 = mode.is_s12();
    let mut obj_addrs = Vec::with_capacity(n_total_objs);
    let mut sem = SemState::with_capacity(n_total_objs);
    let mut spine_head = if is_s12 {
        Vec::with_capacity(n_total_objs)
    } else {
        Vec::new()
    };
    let mut spine_depth = if is_s12 {
        Vec::with_capacity(n_total_objs)
    } else {
        Vec::new()
    };
    if is_s12 {
        populate_ref_semantics(
            ref_segs,
            &scanned_refs,
            &mut sem,
            Some(&mut obj_addrs),
            Some((&mut spine_head, &mut spine_depth)),
        );
    } else {
        populate_ref_semantics(ref_segs, &scanned_refs, &mut sem, Some(&mut obj_addrs), None);
    }

    let mut br_pred = BitReader::new(streams[STREAM_PRED_FLAGS]);
    let mut br_top = BitReader::new(streams[STREAM_TOP_BITS]);
    let mut br_shared = BitReader::new(streams[STREAM_SHARED_BITS]);
    let mut br_exc = BitReader::new(streams[STREAM_EXC_BITS]);
    let mut mpz_dec = if mpz_adaptive {
        Some(MpzDecoder::new_with_threads(backend, threads)?)
    } else {
        None
    };

    let mut sid_to_obj = Vec::new();
    for id in 0..n_ref_objs {
        if br_shared.next("shared_bits(ref)")? {
            sid_to_obj.push(id as u32);
        }
    }

    let mru_cap = mode.mru_cap();
    let delta_miss = mode.use_delta_on_miss();
    let hot_n = hot_ids.len();
    let mut mrus: [Mru; NUM_PTR_ROLES] = std::array::from_fn(|_| Mru::new(mru_cap));
    let mut sp_tab = if is_s12 {
        Some(SpineTable::for_objs(n_total_objs))
    } else {
        None
    };
    let mut stack: Vec<u32> = Vec::with_capacity(4096);
    let mut refs_buf = Vec::with_capacity(16);
    let mut obj_buf = Vec::with_capacity(256);
    let mut arr_buf: Vec<u8> = Vec::new();

    let tok_s = streams[STREAM_TOKENS];
    let ext_s = streams[STREAM_PTR_EXT];
    let eb_s = streams[STREAM_EXTRA_BYTE];
    let s8_s = streams[STREAM_SCALARS_8];
    let so_s = streams[STREAM_SCALARS_OTHER];
    let al_s = streams[STREAM_ARR_LENS];
    let sl_s = streams[STREAM_STR_LENS];
    let sb_s = streams[STREAM_STR_BYTES];
    let sa_s = streams[STREAM_SARR];
    let mz_s = streams[STREAM_MPZ];
    let oo_s = streams[STREAM_OTHER_OBJ];
    let ex_s = streams[STREAM_EXC_BYTES];
    let tail_fn_s: &[u8] = if is_s12 {
        streams[STREAM_PTR_APP_FN_TAIL]
    } else {
        &[]
    };
    let tail_arg_s: &[u8] = if is_s12 {
        streams[STREAM_PTR_APP_ARG_TAIL]
    } else {
        &[]
    };
    let tail_oth_s: &[u8] = if is_s12 {
        streams[STREAM_PTR_OTHER_TAIL]
    } else {
        &[]
    };

    let mut tp = 0usize;
    let mut pp = [0usize; NUM_PTR_ROLES];
    let mut tail_p = [0usize; 3]; // 0=fn, 1=arg, 2=other
    let mut px = 0usize;
    let mut ep = 0usize;
    let mut s8p = 0usize;
    let mut sop = 0usize;
    let mut alp = 0usize;
    let mut slp = 0usize;
    let mut sbp = 0usize;
    let mut sap = 0usize;
    let mut mzp = 0usize;
    let mut oop = 0usize;
    let mut exp = 0usize;

    let dec_ref_v1 = |cur_id: u32,
                      sid_to_obj: &[u32],
                      src: &[u8],
                      pos: &mut usize,
                      px: &mut usize,
                      mru: &mut Mru|
     -> Result<RefVal> {
        let c = get_pv(src, pos)?;
        if c == 0 {
            let idx = usize::try_from(get_pv(ext_s, px)?)
                .map_err(|_| Error::CorruptData("ext index overflow"))?;
            let w = *ext_ptrs
                .get(idx)
                .ok_or(Error::CorruptData("ext pointer index out of range"))?;
            return Ok(RefVal::Ext(w));
        }
        if c <= SC_SMALL {
            return Ok(RefVal::Scalar(c - 1));
        }
        if c == SC_SMALL + 1 {
            let tail = get_uleb(src, pos)?;
            let v = SC_SMALL
                .checked_add(tail)
                .ok_or(Error::CorruptData("scalar overflow"))?;
            return Ok(RefVal::Scalar(v));
        }
        let k = c - OBJ_BASE;
        if (k as usize) < hot_n {
            let tid = hot_ids[k as usize];
            if tid >= cur_id {
                return Err(Error::CorruptData("hot forward reference"));
            }
            Ok(RefVal::Obj(tid))
        } else if k < (hot_n + mru_cap) as u64 {
            let slot = (k as usize) - hot_n;
            let tid = mru
                .get_and_touch(slot)
                .ok_or(Error::CorruptData("MRU slot out of range"))?;
            Ok(RefVal::Obj(tid))
        } else {
            let v = usize::try_from(k - (hot_n + mru_cap) as u64)
                .map_err(|_| Error::CorruptData("shared id overflow"))?;
            let sid = if delta_miss {
                sid_to_obj
                    .len()
                    .checked_sub(1)
                    .and_then(|top| top.checked_sub(v))
                    .ok_or(Error::CorruptData("shared delta out of range"))?
            } else {
                v
            };
            let tid = *sid_to_obj
                .get(sid)
                .ok_or(Error::CorruptData("shared id out of range"))?;
            if mru_cap > 0 {
                mru.push(tid);
            }
            Ok(RefVal::Obj(tid))
        }
    };

    let dec_ref_s12 = |cur_id: u32,
                       sid_to_obj: &[u32],
                       lead: &[u8],
                       lpos: &mut usize,
                       tail: &[u8],
                       tpos: &mut usize,
                       px: &mut usize,
                       mru: &mut Mru,
                       sp: Option<(&mut SpineTable, Option<u64>)>|
     -> Result<RefVal> {
        let c = get_pv_split(lead, lpos, tail, tpos)?;
        if c == 0 {
            let idx = usize::try_from(get_pv(ext_s, px)?)
                .map_err(|_| Error::CorruptData("ext index overflow"))?;
            let w = *ext_ptrs
                .get(idx)
                .ok_or(Error::CorruptData("ext pointer index out of range"))?;
            return Ok(RefVal::Ext(w));
        }
        if c <= SC_SMALL {
            return Ok(RefVal::Scalar(c - 1));
        }
        if c == SC_SMALL + 1 {
            let tail_v = get_uleb(tail, tpos)?;
            let v = SC_SMALL
                .checked_add(tail_v)
                .ok_or(Error::CorruptData("scalar overflow"))?;
            return Ok(RefVal::Scalar(v));
        }
        let k = c - OBJ_BASE;
        let spine_k = if sp.is_some() { SPINE_K } else { 0 };
        if spine_k > 0 && k < SPINE_K as u64 {
            let Some((tab, Some(sk))) = sp else {
                return Err(Error::CorruptData("spine hit without valid spine key"));
            };
            let tid = tab
                .get_and_touch(sk, k as usize)
                .ok_or(Error::CorruptData("spine slot out of range"))?;
            if tid >= cur_id {
                return Err(Error::CorruptData("spine forward reference"));
            }
            return Ok(RefVal::Obj(tid));
        }
        let k2 = k - spine_k as u64;
        let tid = if k2 < t0_len as u64 {
            let t = hot_ids[k2 as usize];
            if t >= cur_id {
                return Err(Error::CorruptData("hot t0 forward reference"));
            }
            t
        } else if k2 < (t0_len + mru_cap) as u64 {
            let slot = (k2 as usize) - t0_len;
            mru.get_and_touch(slot)
                .ok_or(Error::CorruptData("MRU slot out of range"))?
        } else if k2 < (hot_n + mru_cap) as u64 {
            let t = hot_ids[(k2 as usize) - mru_cap];
            if t >= cur_id {
                return Err(Error::CorruptData("hot t1 forward reference"));
            }
            t
        } else {
            let v = usize::try_from(k2 - (hot_n + mru_cap) as u64)
                .map_err(|_| Error::CorruptData("shared id overflow"))?;
            let sid = sid_to_obj
                .len()
                .checked_sub(1)
                .and_then(|top| top.checked_sub(v))
                .ok_or(Error::CorruptData("shared delta out of range"))?;
            let t = *sid_to_obj
                .get(sid)
                .ok_or(Error::CorruptData("shared id out of range"))?;
            mru.push(t);
            t
        };
        if let Some((tab, Some(sk))) = sp {
            tab.push(sk, tid);
        }
        Ok(RefVal::Obj(tid))
    };

    let mut cur_id = n_ref_objs as u32;
    for si in 0..nsegs {
        stack.clear();
        let (hdr, cnt, exp_len) = seg_headers[si];
        let sink = &mut sinks[si];
        for _ in 0..cnt {
            let at = sink.len();
            let addr = hdr.base_addr.wrapping_add(at as u64);
            obj_addrs.push(addr);
            sem.push_empty();
            let is_exc = if has_exceptions {
                br_exc.next("exc_bits")?
            } else {
                false
            };
            let code = take_u8(tok_s, &mut tp, "tokens")?;
            let raw_len: usize;

            if code <= SHAPE_ESCAPE {
                let ((tag, nobj, sc_len), app_mask) =
                    if (APP_FOLD_BASE..SHAPE_ESCAPE).contains(&code) {
                        ((5u8, 2u8, 8u16), Some(code - APP_FOLD_BASE))
                    } else if code < SHAPE_ESCAPE {
                        let sh = *shapes
                            .get(code as usize)
                            .ok_or(Error::CorruptData("shape code out of range"))?;
                        (sh, None)
                    } else {
                        let t = take_u8(tok_s, &mut tp, "esc.tag")?;
                        let no = take_u8(tok_s, &mut tp, "esc.nobj")?;
                        let sc = u16::try_from(get_uleb(tok_s, &mut tp)?)
                            .map_err(|_| Error::CorruptData("esc.sc_len"))?;
                        ((t, no, sc), None)
                    };
                if tag > TAG_MAX_CTOR {
                    return Err(Error::CorruptData("ctor tag > 243"));
                }
                let sz_usize = 8usize + (nobj as usize) * 8 + (sc_len as usize);
                if sz_usize > u16::MAX as usize {
                    return Err(Error::CorruptData("ctor size overflow"));
                }
                raw_len = sz_usize;
                let aligned = align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                    return Err(Error::CorruptData("ctor exceeds segment length"));
                }

                obj_buf.clear();
                if is_exc {
                    obj_buf.extend_from_slice(take_slice(ex_s, &mut exp, 8, "exc.ctor_hdr")?);
                } else {
                    obj_buf.extend_from_slice(&0u32.to_le_bytes());
                    obj_buf.extend_from_slice(&(sz_usize as u16).to_le_bytes());
                    obj_buf.push(nobj);
                    obj_buf.push(tag);
                }

                refs_buf.resize(nobj as usize, RefVal::Scalar(0));
                let mut is_top = [false; 256];
                if let Some(m) = app_mask {
                    is_top[1] = m & 1 != 0;
                    is_top[0] = m & 2 != 0;
                } else {
                    for i in (0..nobj as usize).rev() {
                        is_top[i] = br_top.next("top_bits")?;
                    }
                }

                let is_app = tag == 5 && nobj == 2 && sc_len == 8;
                if is_s12 && is_app {
                    // 1. Pop DFS stack strictly right-to-left (arg first, then fn).
                    if is_top[1] {
                        let tid = stack
                            .pop()
                            .ok_or(Error::CorruptData("DFS stack underflow"))?;
                        refs_buf[1] = RefVal::Obj(tid);
                    }
                    if is_top[0] {
                        let tid = stack
                            .pop()
                            .ok_or(Error::CorruptData("DFS stack underflow"))?;
                        refs_buf[0] = RefVal::Obj(tid);
                    }
                    // 2. Decode `fn` (i=0) before `arg` (i=1).
                    if !is_top[0] {
                        refs_buf[0] = dec_ref_s12(
                            cur_id,
                            &sid_to_obj,
                            streams[STREAM_PTRS_BASE + 1],
                            &mut pp[1],
                            tail_fn_s,
                            &mut tail_p[0],
                            &mut px,
                            &mut mrus[1],
                            None,
                        )?;
                    }
                    let (sp_key, new_head, new_depth) = match refs_buf[0] {
                        RefVal::Obj(fid) => {
                            let h = spine_head[fid as usize];
                            let d = spine_depth[fid as usize];
                            let k = if d < 255 {
                                Some(((h as u64) << 8) | (d as u64))
                            } else {
                                None
                            };
                            (k, h, d.saturating_add(1))
                        }
                        _ => (None, cur_id, 0u8),
                    };
                    if !is_top[1] {
                        refs_buf[1] = dec_ref_s12(
                            cur_id,
                            &sid_to_obj,
                            streams[STREAM_PTRS_BASE + 2],
                            &mut pp[2],
                            tail_arg_s,
                            &mut tail_p[1],
                            &mut px,
                            &mut mrus[2],
                            Some((sp_tab.as_mut().unwrap(), sp_key)),
                        )?;
                    }
                    spine_head.push(new_head);
                    spine_depth.push(new_depth);
                } else {
                    if is_s12 {
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                    }
                    for i in (0..nobj as usize).rev() {
                        if is_top[i] {
                            let tid = stack
                                .pop()
                                .ok_or(Error::CorruptData("DFS stack underflow"))?;
                            refs_buf[i] = RefVal::Obj(tid);
                        } else {
                            let role = ptr_role(tag, nobj, sc_len, i);
                            refs_buf[i] = if is_s12 {
                                let (ts, tp_idx) = match role {
                                    1 => (tail_fn_s, 0),
                                    2 => (tail_arg_s, 1),
                                    _ => (tail_oth_s, 2),
                                };
                                dec_ref_s12(
                                    cur_id,
                                    &sid_to_obj,
                                    streams[STREAM_PTRS_BASE + role],
                                    &mut pp[role],
                                    ts,
                                    &mut tail_p[tp_idx],
                                    &mut px,
                                    &mut mrus[role],
                                    None,
                                )?
                            } else {
                                dec_ref_v1(
                                    cur_id,
                                    &sid_to_obj,
                                    streams[STREAM_PTRS_BASE + role],
                                    &mut pp[role],
                                    &mut px,
                                    &mut mrus[role],
                                )?
                            };
                        }
                    }
                }

                for &r in &refs_buf {
                    let w = match r {
                        RefVal::Ext(w) => w,
                        RefVal::Scalar(v) => (v << 1) | 1,
                        RefVal::Obj(tid) => obj_addrs[tid as usize],
                    };
                    obj_buf.extend_from_slice(&w.to_le_bytes());
                }
                let mut handled = false;
                if sc_len == 8 || sc_len == 16 {
                    let (cands, nc) = sem.predict(tag, nobj, sc_len, &refs_buf);
                    if nc > 0 && br_pred.next("pred_flags")? {
                        let ci = if nc == 2 && br_pred.next("pred_flags2")? {
                            1
                        } else {
                            0
                        };
                        let (k, pred) = cands[ci];
                        obj_buf.extend_from_slice(&pred.to_le_bytes());
                        if sc_len == 16 {
                            obj_buf.push(take_u8(eb_s, &mut ep, "extra_byte")?);
                            obj_buf.extend_from_slice(&[0u8; 7]);
                        }
                        sem.flags[cur_id as usize] |= k;
                        sem.val[cur_id as usize] = pred;
                        handled = true;
                    }
                }
                if !handled && sc_len > 0 {
                    let sl = sc_len as usize;
                    if sc_len == 8 {
                        obj_buf.extend_from_slice(take_slice(s8_s, &mut s8p, 8, "scalars_8")?);
                    } else {
                        obj_buf.extend_from_slice(take_slice(so_s, &mut sop, sl, "scalars_other")?);
                    }
                }
                let pad_len = (8 - (raw_len & 7)) & 7;
                if pad_len > 0 {
                    if is_exc {
                        obj_buf.extend_from_slice(take_slice(ex_s, &mut exp, pad_len, "exc.pad")?);
                    } else {
                        obj_buf.extend_from_slice(&[0u8; 7][..pad_len]);
                    }
                }
                sink.write_bytes(&obj_buf)?;
                sem.record_aux_ctor(cur_id as usize, tag, nobj, sc_len, &refs_buf);
            } else {
                if is_s12 {
                    spine_head.push(cur_id);
                    spine_depth.push(0);
                }
                if code == TAG_ARRAY {
                    let n = usize::try_from(get_uleb(al_s, &mut alp)?)
                        .map_err(|_| Error::CorruptData("array len overflow"))?;
                    if n > streams[STREAM_TOP_BITS].len().saturating_mul(8) {
                        return Err(Error::CorruptData("array len exceeds top_bits capacity"));
                    }
                    let payload_bytes = n
                        .checked_mul(8)
                        .ok_or(Error::CorruptData("array byte overflow"))?;
                    raw_len = 24usize
                        .checked_add(payload_bytes)
                        .ok_or(Error::CorruptData("array size overflow"))?;
                    if at.checked_add(raw_len).is_none_or(|e| e > exp_len) {
                        return Err(Error::CorruptData("array exceeds segment length"));
                    }
                    let mut hdr24 = [0u8; 24];
                    if is_exc {
                        hdr24[..8].copy_from_slice(take_slice(ex_s, &mut exp, 8, "exc.arr_hdr")?);
                    } else {
                        hdr24[..8].copy_from_slice(&[0, 0, 0, 0, 1, 0, 0, TAG_ARRAY]);
                    }
                    hdr24[8..16].copy_from_slice(&(n as u64).to_le_bytes());
                    hdr24[16..24].copy_from_slice(&(n as u64).to_le_bytes());
                    sink.write_bytes(&hdr24)?;

                    arr_buf.resize(payload_bytes, 0);
                    for i in (0..n).rev() {
                        let r = if br_top.next("top_bits(arr)")? {
                            RefVal::Obj(
                                stack
                                    .pop()
                                    .ok_or(Error::CorruptData("DFS stack underflow(arr)"))?,
                            )
                        } else if is_s12 {
                            dec_ref_s12(
                                cur_id,
                                &sid_to_obj,
                                streams[STREAM_PTRS_BASE + 8],
                                &mut pp[8],
                                tail_oth_s,
                                &mut tail_p[2],
                                &mut px,
                                &mut mrus[8],
                                None,
                            )?
                        } else {
                            dec_ref_v1(
                                cur_id,
                                &sid_to_obj,
                                streams[STREAM_PTRS_BASE + 8],
                                &mut pp[8],
                                &mut px,
                                &mut mrus[8],
                            )?
                        };
                        let w = match r {
                            RefVal::Ext(w) => w,
                            RefVal::Scalar(v) => (v << 1) | 1,
                            RefVal::Obj(tid) => obj_addrs[tid as usize],
                        };
                        arr_buf[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
                    }
                    sink.write_bytes(&arr_buf[..payload_bytes])?;
                } else if code == TAG_SCALAR_ARRAY {
                    let elem_sz = take_u8(sa_s, &mut sap, "sarr.elem_sz")?;
                    let n = usize::try_from(get_uleb(sa_s, &mut sap)?)
                        .map_err(|_| Error::CorruptData("sarr len overflow"))?;
                    let bl = n
                        .checked_mul(elem_sz as usize)
                        .ok_or(Error::CorruptData("sarr byte overflow"))?;
                    raw_len = 24usize
                        .checked_add(bl)
                        .ok_or(Error::CorruptData("sarr size overflow"))?;
                    let aligned = align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                    if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                        return Err(Error::CorruptData("sarr exceeds segment length"));
                    }
                    let data = take_slice(sa_s, &mut sap, bl, "sarr.data")?;
                    let mut hdr24 = [0u8; 24];
                    if is_exc {
                        hdr24[..8]
                            .copy_from_slice(take_slice(ex_s, &mut exp, 8, "exc.sarr_hdr")?);
                    } else {
                        hdr24[..8].copy_from_slice(&[0, 0, 0, 0, 1, 0, elem_sz, TAG_SCALAR_ARRAY]);
                    }
                    hdr24[8..16].copy_from_slice(&(n as u64).to_le_bytes());
                    hdr24[16..24].copy_from_slice(&(n as u64).to_le_bytes());
                    sink.write_bytes(&hdr24)?;
                    sink.write_bytes(data)?;
                    let pad_len = (8 - (raw_len & 7)) & 7;
                    if pad_len > 0 {
                        if is_exc {
                            sink.write_bytes(take_slice(ex_s, &mut exp, pad_len, "exc.pad")?)?;
                        } else {
                            sink.write_bytes(&[0u8; 7][..pad_len])?;
                        }
                    }
                } else if code == TAG_STRING {
                    let slen = usize::try_from(get_uleb(sl_s, &mut slp)?)
                        .map_err(|_| Error::CorruptData("str len overflow"))?;
                    raw_len = 33usize
                        .checked_add(slen)
                        .ok_or(Error::CorruptData("str size overflow"))?;
                    let aligned = align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                    if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                        return Err(Error::CorruptData("string exceeds segment length"));
                    }
                    let s = take_slice(sb_s, &mut sbp, slen, "str_bytes")?;
                    let mut hdr32 = [0u8; 32];
                    let nul: u8;
                    if is_exc {
                        hdr32[..8]
                            .copy_from_slice(take_slice(ex_s, &mut exp, 8, "exc.str_hdr")?);
                        let chars = get_uleb(ex_s, &mut exp)?;
                        nul = take_u8(ex_s, &mut exp, "exc.str_nul")?;
                        hdr32[8..16].copy_from_slice(&((slen + 1) as u64).to_le_bytes());
                        hdr32[16..24].copy_from_slice(&((slen + 1) as u64).to_le_bytes());
                        hdr32[24..32].copy_from_slice(&chars.to_le_bytes());
                    } else {
                        let chars = if s.is_ascii() {
                            slen as u64
                        } else {
                            std::str::from_utf8(s)
                                .map_err(|_| {
                                    Error::CorruptData("non-UTF-8 string without exception")
                                })?
                                .chars()
                                .count() as u64
                        };
                        hdr32[..8].copy_from_slice(&[0, 0, 0, 0, 1, 0, 0, TAG_STRING]);
                        hdr32[8..16].copy_from_slice(&((slen + 1) as u64).to_le_bytes());
                        hdr32[16..24].copy_from_slice(&((slen + 1) as u64).to_le_bytes());
                        hdr32[24..32].copy_from_slice(&chars.to_le_bytes());
                        nul = 0;
                    }
                    sink.write_bytes(&hdr32)?;
                    sink.write_bytes(s)?;
                    sink.write_u8(nul)?;
                    let pad_len = (8 - (raw_len & 7)) & 7;
                    if pad_len > 0 {
                        if is_exc {
                            sink.write_bytes(take_slice(ex_s, &mut exp, pad_len, "exc.pad")?)?;
                        } else {
                            sink.write_bytes(&[0u8; 7][..pad_len])?;
                        }
                    }
                    sem.record_string(cur_id as usize, s);
                } else if code == TAG_MPZ {
                    let meta8 = take_slice(mz_s, &mut mzp, 8, "mpz.meta")?;
                    let bl = mpz_limb_bytes(meta8, hdr.is_gmp())
                        .ok_or(Error::CorruptData("mpz limb overflow"))?;
                    raw_len = 24usize
                        .checked_add(bl)
                        .ok_or(Error::CorruptData("mpz size overflow"))?;
                    let aligned = align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                    if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                        return Err(Error::CorruptData("mpz exceeds segment length"));
                    }
                    let mut hdr24 = [0u8; 24];
                    if is_exc {
                        hdr24[..8]
                            .copy_from_slice(take_slice(ex_s, &mut exp, 8, "exc.mpz_hdr")?);
                        let d_ptr = take_slice(ex_s, &mut exp, 8, "exc.mpz_d")?;
                        hdr24[8..16].copy_from_slice(meta8);
                        hdr24[16..24].copy_from_slice(d_ptr);
                    } else {
                        hdr24[..4].copy_from_slice(&0u32.to_le_bytes());
                        hdr24[4..6].copy_from_slice(&(raw_len as u16).to_le_bytes());
                        hdr24[6] = 0;
                        hdr24[7] = TAG_MPZ;
                        hdr24[8..16].copy_from_slice(meta8);
                        hdr24[16..24].copy_from_slice(&addr.wrapping_add(24).to_le_bytes());
                    }
                    sink.write_bytes(&hdr24)?;
                    if let Some(ref mut md) = mpz_dec {
                        let (lo8, high_all_zero) =
                            md.decode_limbs_streaming(mz_s, &mut mzp, bl, |chunk| match chunk {
                                LimbsChunk::Bytes(b) => sink.write_bytes(b),
                                LimbsChunk::Zeros(nz) => sink.write_zeros(nz),
                            })?;
                        sem.record_mpz_summary(
                            cur_id as usize,
                            hdr.is_gmp(),
                            meta8,
                            lo8,
                            high_all_zero,
                        );
                    } else {
                        let limbs = take_slice(mz_s, &mut mzp, bl, "mpz.limbs")?;
                        sink.write_bytes(limbs)?;
                        sem.record_mpz(cur_id as usize, hdr.is_gmp(), meta8, limbs);
                    }
                    let pad_len = (8 - (raw_len & 7)) & 7;
                    if pad_len > 0 {
                        if is_exc {
                            sink.write_bytes(take_slice(ex_s, &mut exp, pad_len, "exc.pad")?)?;
                        } else {
                            sink.write_bytes(&[0u8; 7][..pad_len])?;
                        }
                    }
                } else {
                    // Other verbatim object tag (244, 245, 247, 251..=255).
                    if code < 244 {
                        return Err(Error::CorruptData("reserved token code"));
                    }
                    let sz = usize::try_from(get_uleb(oo_s, &mut oop)?)
                        .map_err(|_| Error::CorruptData("other_obj len overflow"))?;
                    raw_len = sz;
                    let aligned = align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                    if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                        return Err(Error::CorruptData("other_obj exceeds segment length"));
                    }
                    sink.write_bytes(take_slice(oo_s, &mut oop, sz, "other_obj")?)?;
                    let pad_len = (8 - (raw_len & 7)) & 7;
                    if pad_len > 0 {
                        if is_exc {
                            sink.write_bytes(take_slice(ex_s, &mut exp, pad_len, "exc.pad")?)?;
                        } else {
                            sink.write_bytes(&[0u8; 7][..pad_len])?;
                        }
                    }
                }
            }

            let pad_len = (8 - (raw_len & 7)) & 7;
            debug_assert_eq!(sink.len() - at, raw_len + pad_len);

            if br_shared.next("shared_bits")? {
                sid_to_obj.push(cur_id);
            }
            stack.push(cur_id);
            cur_id += 1;
        }
        if sink.len() != exp_len {
            return Err(Error::CorruptData("decoded segment shorter than expected"));
        }
    }

    // Verify every stream was completely consumed (no silent trailing garbage).
    if tp != tok_s.len()
        || px != ext_s.len()
        || ep != eb_s.len()
        || s8p != s8_s.len()
        || sop != so_s.len()
        || alp != al_s.len()
        || slp != sl_s.len()
        || sbp != sb_s.len()
        || sap != sa_s.len()
        || mzp != mz_s.len()
        || oop != oo_s.len()
        || exp != ex_s.len()
    {
        return Err(Error::CorruptData("unconsumed bytes in auxiliary stream"));
    }
    for r in 0..NUM_PTR_ROLES {
        if pp[r] != streams[STREAM_PTRS_BASE + r].len() {
            return Err(Error::CorruptData("unconsumed bytes in pointer stream"));
        }
    }
    if is_s12
        && (tail_p[0] != tail_fn_s.len()
            || tail_p[1] != tail_arg_s.len()
            || tail_p[2] != tail_oth_s.len())
    {
        return Err(Error::CorruptData("unconsumed bytes in pointer tail stream"));
    }
    br_pred.finish("trailing bits in pred_flags")?;
    br_top.finish("trailing bits in top_bits")?;
    br_shared.finish("trailing bits in shared_bits")?;
    if has_exceptions {
        br_exc.finish("trailing bits in exc_bits")?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn decode(
    streams: &[&[u8]],
    expected_seg_lens: &[usize],
    ref_segs: &[&[u8]],
    mode: TransformMode,
    has_exceptions: bool,
    mpz_adaptive: bool,
    backend: Backend,
    archive_len: usize,
    threads: usize,
) -> Result<Vec<Vec<u8>>> {
    let mut sinks: Vec<VecSink> = expected_seg_lens
        .iter()
        .map(|&exp_len| {
            let trust_cap = archive_len.saturating_mul(32);
            let init_cap = exp_len.min(trust_cap.max(1024 * 1024));
            VecSink::with_capacity(init_cap)
        })
        .collect();
    decode_to_sinks(
        streams,
        expected_seg_lens,
        ref_segs,
        mode,
        has_exceptions,
        mpz_adaptive,
        backend,
        threads,
        &mut sinks,
    )?;
    Ok(sinks.into_iter().map(|s| s.0).collect())
}
