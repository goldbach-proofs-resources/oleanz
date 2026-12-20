//! `S13` (v0.4.0 default) columnar structural transform for Lean 4 `.olean` segments.
//!
//! Improvements over `S12` (`v0.3.0`), all 100% bit-exact lossless:
//! 1. **Reversible Canonical Pre-Order DFS + `SPINE(k)` Flattening**:
//!    Per-segment verification confirms Lean's `object_compactor` left-to-right
//!    DFS post-order layout (~100% of real Lean 4 `.olean`s), collapsing curried
//!    `Expr.app(...Expr.app(H, a1)..., ak)` chains into a single `SPINE(k)` token
//!    with folded `(h_inline, arg_inline_mask)` for `k = 1..=4` (preserving full
//!    LZ77 phrase matching in `tokens` while eliminating ~58–63% of `Expr.app`
//!    tokens and `shared_bits` events). Non-canonical segments fall back cleanly
//!    per-segment to Post-Order `S13`.
//! 2. **`ptr_app_fn` Contextual Predictor (`SPINE_K = 4`) + Propagated Spine Heads**:
//!    In Pre-Order, predicts each spine head `H` from `(parent_head, parent_arg_pos, arity)`
//!    (or `prev_fn_id`); in Post-Order fallback, predicts from `(arg_head_if_top, prev_fn_id)`.
//!    Propagates `(spine_head, spine_depth)` across shared partial applications so
//!    `ptr_app_arg` keeps full curried `(head, depth)` prediction.
//! 3. **Hybrid Entropy Split**:
//!    Uses 64-bit context-adaptive binary range coding ([`crate::range_coder`]) on
//!    `shared_bits` (16384 contexts, `-46%` vs `S12`), while keeping bit-packed
//!    `top_bits` and prefix-varint split `tokens`/`ptr_*` under `zstd` LZ77.
//! 4. **v0.4.0 Adaptive MPZ (`MODE_PCO` + `MODE_BACKEND_BITSPLIT` + AVX2 BitPlane)**.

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
    OleanHeader, ScannedSegment, TAG_ARRAY, TAG_MAX_CTOR, TAG_MPZ, TAG_SCALAR_ARRAY, TAG_STRING,
};
use crate::range_coder::{BinModel, BinRangeDecoder, BinRangeEncoder};
use crate::transform::{
    populate_ref_semantics, ptr_role, resolve_ptr, tail_stream_for_role, EncodedStreams, Mru,
    SegmentSink, SpineTable, APP_FOLD_BASE, HOT_K, MRU_CAP_MAX, NUM_PTR_ROLES, NUM_STREAMS_S12,
    OBJ_BASE, SC_SMALL, SHAPE_ESCAPE, SPINE_K, STREAM_ARR_LENS, STREAM_EXC_BITS, STREAM_EXC_BYTES,
    STREAM_EXTRA_BYTE, STREAM_META, STREAM_MPZ, STREAM_OTHER_OBJ, STREAM_PRED_FLAGS,
    STREAM_PTRS_BASE, STREAM_PTR_APP_ARG_TAIL, STREAM_PTR_APP_FN_TAIL, STREAM_PTR_EXT,
    STREAM_PTR_OTHER_TAIL, STREAM_SARR, STREAM_SCALARS_8, STREAM_SCALARS_OTHER, STREAM_SHARED_BITS,
    STREAM_STR_BYTES, STREAM_STR_LENS, STREAM_TOKENS, STREAM_TOP_BITS,
};
use rustc_hash::{FxHashMap, FxHashSet};

// Token layout in S13:
//   0..=127  : constructor shape dictionary (`MAX_SHAPES_S13 = 128`)
//   128..=131: SPINE(k=1, h_inline, a0_inline)         [4 codes]
//   132..=139: SPINE(k=2, h_inline, a_mask 2b)         [8 codes]
//   140..=155: SPINE(k=3, h_inline, a_mask 3b)         [16 codes]
//   156..=187: SPINE(k=4, h_inline, a_mask 4b)         [32 codes]
//   188..=211: SPINE(k=5..=16, h_inline)               [24 codes, arg inline bits in top_bits]
//   212..=213: SPINE_LONG(k>=17, h_inline) + uleb(k-17)[2 codes,  arg inline bits in top_bits]
//   216..=219: APP_FOLD_BASE (Post-Order fallback only)
//   220      : SHAPE_ESCAPE
//   244..=255: non-constructor tags (TAG_ARRAY=246, TAG_SCALAR_ARRAY=248, TAG_STRING=249, TAG_MPZ=250, ...)
const MAX_SHAPES_S13: usize = 128;
const SPINE1_BASE: u8 = 128; // 128..=131
const SPINE2_BASE: u8 = 132; // 132..=139
const SPINE3_BASE: u8 = 140; // 140..=155
const SPINE4_BASE: u8 = 156; // 156..=187
const SPINE_MID_BASE: u8 = 188; // 188..=211 (k=5..=16)
const SPINE_LONG_BASE: u8 = 212; // 212..=213 (k>=17)
const MAX_SPINE_LEN: usize = 4096;

#[derive(Clone, Copy, Debug)]
enum ParentCtx {
    Root,
    SpineArg { head_id: Option<u32>, arg_pos: u8 },
    Ctor { tag: u8, field: u8 },
    Array,
}

#[inline(always)]
fn fn_pred_key_preorder(pctx: ParentCtx, arity: usize, prev_fn_id: u32) -> u64 {
    let k8 = arity.min(255) as u64;
    match pctx {
        ParentCtx::SpineArg {
            head_id: Some(h),
            arg_pos,
        } => ((h as u64) << 16) | ((arg_pos as u64) << 8) | k8,
        ParentCtx::SpineArg {
            head_id: None,
            arg_pos,
        } => (1u64 << 62) | ((prev_fn_id as u64) << 16) | ((arg_pos as u64) << 8) | k8,
        ParentCtx::Ctor { tag, field } => {
            (2u64 << 62)
                | ((prev_fn_id as u64) << 24)
                | ((tag as u64) << 16)
                | ((field as u64) << 8)
                | k8
        }
        ParentCtx::Array => (3u64 << 62) | ((prev_fn_id as u64) << 8) | k8,
        ParentCtx::Root => (3u64 << 62) | (1u64 << 61) | ((prev_fn_id as u64) << 8) | k8,
    }
}

#[inline(always)]
fn fn_pred_key_postorder(arg_head_opt: Option<u32>, prev_fn_id: u32) -> u64 {
    match arg_head_opt {
        Some(ah) => ((ah as u64) << 32) | (prev_fn_id as u64),
        None => (1u64 << 63) | (prev_fn_id as u64),
    }
}

#[inline(always)]
fn shared_ctx_ref(prev_hist: u32) -> usize {
    (prev_hist & 0xF) as usize
}

#[inline(always)]
fn shared_ctx_obj(tag: u8, nobj: u8, child_shared: usize, prev_hist: u32) -> usize {
    let tb = if tag <= 11 {
        tag as usize
    } else if tag <= TAG_MAX_CTOR {
        12
    } else if tag == TAG_ARRAY {
        13
    } else if tag == TAG_STRING {
        14
    } else {
        15
    };
    let nb = if tag <= TAG_MAX_CTOR {
        nobj.min(3) as usize
    } else {
        0
    };
    let cs = child_shared.min(3);
    (tb << 10) | (nb << 8) | (cs << 6) | ((prev_hist & 0x3F) as usize)
}

#[inline(always)]
fn obj_offset(word_offs: &[u32], seg_start_id: u32, id: u32) -> usize {
    (word_offs[(id - seg_start_id) as usize] as usize) << 3
}

/// Verify whether segment `si` obeys Lean's canonical left-to-right DFS post-order
/// layout rooted at `root_ptr`. If `true`, records exact non-inline reference counts,
/// external pointers, and per-object `arg_was_inline` bit (whether child 1 was visited
/// inline during canonical DFS, used to fold `a_mask` into `SPINE(1..=4)` tokens).
#[allow(clippy::too_many_arguments)]
fn verify_canonical_dfs_segment(
    b: &[u8],
    hdr: &OleanHeader,
    scanned: &[ScannedSegment],
    word_offs: &[u32],
    seg_start_id: u32,
    seg_end_id: u32,
    noninline_cnt: &mut [u32],
    ext_set: &mut FxHashSet<u64>,
    arg_was_inline: &mut Vec<bool>,
) -> bool {
    let cnt = (seg_end_id - seg_start_id) as usize;
    if cnt == 0 {
        return false;
    }
    let Ok(root_ptr) = r_u64(b, hdr.header_len) else {
        return false;
    };
    let RefVal::Obj(root_id) = resolve_ptr(scanned, root_ptr, seg_end_id) else {
        return false;
    };
    if root_id < seg_start_id || root_id >= seg_end_id {
        return false;
    }

    let mut visited = vec![false; cnt];
    let mut local_arg_inline = vec![false; cnt];
    visited[(root_id - seg_start_id) as usize] = true;

    struct VFrame {
        id: u32,
        at: usize,
        base_child_off: usize,
        n_children: usize,
        next_child: usize,
    }

    let make_vframe = |id: u32| -> VFrame {
        let at = obj_offset(word_offs, seg_start_id, id);
        let tag = b[at + 7];
        if tag <= TAG_MAX_CTOR {
            VFrame {
                id,
                at,
                base_child_off: 8,
                n_children: b[at + 6] as usize,
                next_child: 0,
            }
        } else if tag == TAG_ARRAY {
            let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
            VFrame {
                id,
                at,
                base_child_off: 24,
                n_children: n,
                next_child: 0,
            }
        } else {
            VFrame {
                id,
                at,
                base_child_off: 0,
                n_children: 0,
                next_child: 0,
            }
        }
    };

    let mut stack: Vec<VFrame> = Vec::with_capacity(256);
    stack.push(make_vframe(root_id));
    let mut expected_id = seg_start_id;
    let mut tmp_noninline: Vec<u32> = Vec::with_capacity(cnt);
    let mut tmp_ext: Vec<u64> = Vec::new();

    while let Some(top) = stack.last_mut() {
        if top.next_child < top.n_children {
            let i = top.next_child;
            top.next_child += 1;
            let p_off = top.at + top.base_child_off + i * 8;
            let p = u64::from_le_bytes(b[p_off..p_off + 8].try_into().unwrap());
            let cur_id = top.id;
            match resolve_ptr(scanned, p, cur_id) {
                RefVal::Obj(cid) => {
                    if cid >= seg_start_id && cid < seg_end_id {
                        let rel = (cid - seg_start_id) as usize;
                        if !visited[rel] {
                            visited[rel] = true;
                            if i == 1 && top.base_child_off == 8 {
                                local_arg_inline[(cur_id - seg_start_id) as usize] = true;
                            }
                            stack.push(make_vframe(cid));
                            continue;
                        }
                    }
                    tmp_noninline.push(cid);
                }
                RefVal::Ext(w) => {
                    tmp_ext.push(w);
                }
                RefVal::Scalar(_) => {}
            }
        } else {
            let finished = stack.pop().unwrap();
            if finished.id != expected_id {
                return false;
            }
            expected_id += 1;
        }
    }

    if expected_id != seg_end_id {
        return false;
    }
    for cid in tmp_noninline {
        noninline_cnt[cid as usize] += 1;
    }
    for w in tmp_ext {
        ext_set.insert(w);
    }
    *arg_was_inline = local_arg_inline;
    true
}

/// Count non-top references and external pointers for a Post-Order fallback segment.
#[allow(clippy::too_many_arguments)]
fn count_postorder_segment(
    b: &[u8],
    hdr: &OleanHeader,
    scanned: &[ScannedSegment],
    word_offs: &[u32],
    seg_start_id: u32,
    seg_end_id: u32,
    noninline_cnt: &mut [u32],
    ext_set: &mut FxHashSet<u64>,
) {
    let mut stack: Vec<u32> = Vec::with_capacity(4096);
    for cur_id in seg_start_id..seg_end_id {
        let at = obj_offset(word_offs, seg_start_id, cur_id);
        let tag = b[at + 7];
        if tag <= TAG_MAX_CTOR {
            let nobj = b[at + 6] as usize;
            for i in (0..nobj).rev() {
                let p = u64::from_le_bytes(b[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap());
                match resolve_ptr(scanned, p, cur_id) {
                    RefVal::Obj(tid) => {
                        if stack.last() == Some(&tid) {
                            stack.pop();
                        } else {
                            noninline_cnt[tid as usize] += 1;
                        }
                    }
                    RefVal::Ext(w) => {
                        ext_set.insert(w);
                    }
                    RefVal::Scalar(_) => {}
                }
            }
        } else if tag == TAG_ARRAY {
            let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
            for i in (0..n).rev() {
                let p =
                    u64::from_le_bytes(b[at + 24 + i * 8..at + 32 + i * 8].try_into().unwrap());
                match resolve_ptr(scanned, p, cur_id) {
                    RefVal::Obj(tid) => {
                        if stack.last() == Some(&tid) {
                            stack.pop();
                        } else {
                            noninline_cnt[tid as usize] += 1;
                        }
                    }
                    RefVal::Ext(w) => {
                        ext_set.insert(w);
                    }
                    RefVal::Scalar(_) => {}
                }
            }
        }
        let _ = hdr;
        stack.push(cur_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn enc_ref_s13(
    r: RefVal,
    cur_sid: u32,
    obj_sid: &[u32],
    ext_ptrs: &[u64],
    hot_slot: &[u32],
    t0_len: usize,
    hot_n: usize,
    lead: &mut Vec<u8>,
    tail: &mut Vec<u8>,
    ptr_ext: &mut Vec<u8>,
    mru: &mut Mru,
    sp: Option<(&mut SpineTable, Option<u64>)>,
) {
    match r {
        RefVal::Ext(w) => {
            lead.push(0);
            let idx = ext_ptrs
                .binary_search(&w)
                .expect("ext ptr recorded in pass 1");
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
                        lead.push((base + hs_u as u64) as u8);
                    } else {
                        put_pv_split(lead, tail, base + (MRU_CAP_MAX + hs_u) as u64);
                    }
                    return;
                }
            }
            if let Some(slot) = mru.find_and_touch(tid) {
                lead.push((base + (t0_len + slot) as u64) as u8);
                return;
            }
            let sid = obj_sid[tid as usize];
            debug_assert_ne!(sid, u32::MAX);
            let delta = (cur_sid - sid - 1) as u64;
            put_pv_split(lead, tail, base + (hot_n + MRU_CAP_MAX) as u64 + delta);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dec_ref_s13(
    cur_id: u32,
    sid_to_obj: &[u32],
    ext_ptrs: &[u64],
    hot_ids: &[u32],
    t0_len: usize,
    lead: &[u8],
    lpos: &mut usize,
    tail: &[u8],
    tpos: &mut usize,
    ext_s: &[u8],
    px: &mut usize,
    mru: &mut Mru,
    sp: Option<(&mut SpineTable, Option<u64>)>,
) -> Result<RefVal> {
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
    let hot_n = hot_ids.len();
    let k2 = k - spine_k as u64;
    let tid = if k2 < t0_len as u64 {
        let t = hot_ids[k2 as usize];
        if t >= cur_id {
            return Err(Error::CorruptData("hot t0 forward reference"));
        }
        t
    } else if k2 < (t0_len + MRU_CAP_MAX) as u64 {
        let slot = (k2 as usize) - t0_len;
        mru.get_and_touch(slot)
            .ok_or(Error::CorruptData("MRU slot out of range"))?
    } else if k2 < (hot_n + MRU_CAP_MAX) as u64 {
        let t = hot_ids[(k2 as usize) - MRU_CAP_MAX];
        if t >= cur_id {
            return Err(Error::CorruptData("hot t1 forward reference"));
        }
        t
    } else {
        let v = usize::try_from(k2 - (hot_n + MRU_CAP_MAX) as u64)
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
}

/// Encode `segs` using `S13`.
pub fn encode(
    segs: &[&[u8]],
    ref_segs: &[&[u8]],
    backend: Backend,
    level: i32,
    threads: usize,
) -> Result<Option<EncodedStreams>> {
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

    let mut has_exceptions = false;
    let mut total_mpz_bytes = 0u64;
    let mut max_mpz_bytes = 0usize;
    let mut seg_ranges: Vec<(u32, u32)> = Vec::with_capacity(segs.len());
    let mut seg_word_offs: Vec<Vec<u32>> = Vec::with_capacity(segs.len());
    let mut seg_is_std: Vec<Vec<bool>> = Vec::with_capacity(segs.len());

    for &b in segs {
        if (b.len() >> 3) > u32::MAX as usize {
            return Ok(None);
        }
        let start_id = next_id;
        let mut word_offs: Vec<u32> = Vec::with_capacity((b.len() / 48).min(8_000_000));
        let mut is_std: Vec<bool> = Vec::new();
        let Some(sc) = scan_segment_with(b, &mut next_id, |_hdr, _id, at, oh, _idx| {
            word_offs.push((at >> 3) as u32);
            if !oh.is_standard {
                if is_std.is_empty() {
                    is_std.resize(word_offs.len() - 1, true);
                }
                is_std.push(false);
            } else if !is_std.is_empty() {
                is_std.push(true);
            }
        }) else {
            return Ok(None);
        };
        has_exceptions |= sc.has_exceptions;
        total_mpz_bytes = total_mpz_bytes.saturating_add(sc.mpz_bytes);
        max_mpz_bytes = max_mpz_bytes.max(sc.max_mpz_bytes);
        seg_ranges.push((start_id, next_id));
        seg_word_offs.push(word_offs);
        seg_is_std.push(is_std);
        scanned.push(sc);
    }

    let n_total_objs = next_id as usize;
    let mut noninline_cnt = vec![0u32; n_total_objs];
    let mut ext_set: FxHashSet<u64> = FxHashSet::default();
    let mut preorder_mask = 0u64;
    let mut use_preorder = vec![false; segs.len()];
    let mut seg_arg_inline: Vec<Vec<bool>> = (0..segs.len()).map(|_| Vec::new()).collect();

    for (si, &b) in segs.iter().enumerate() {
        let (seg_start, seg_end) = seg_ranges[si];
        let hdr = &scanned[ref_segs.len() + si].header;
        let is_pre = si < 64
            && verify_canonical_dfs_segment(
                b,
                hdr,
                &scanned,
                &seg_word_offs[si],
                seg_start,
                seg_end,
                &mut noninline_cnt,
                &mut ext_set,
                &mut seg_arg_inline[si],
            );
        if is_pre {
            preorder_mask |= 1u64 << si;
            use_preorder[si] = true;
        } else {
            count_postorder_segment(
                b,
                hdr,
                &scanned,
                &seg_word_offs[si],
                seg_start,
                seg_end,
                &mut noninline_cnt,
                &mut ext_set,
            );
        }
    }

    let mpz_adaptive = backend != Backend::None
        && (max_mpz_bytes >= MPZ_ADAPTIVE_MIN_SINGLE_BYTES
            || total_mpz_bytes >= MPZ_ADAPTIVE_MIN_TOTAL_BYTES);
    let mut mpz_enc = if mpz_adaptive {
        Some(MpzEncoder::new_v4(backend, level, true, true, threads)?)
    } else {
        None
    };

    let mut ext_ptrs: Vec<u64> = ext_set.into_iter().collect();
    ext_ptrs.sort_unstable();

    let mut cands: Vec<(u32, u32)> = noninline_cnt
        .iter()
        .enumerate()
        .filter_map(|(id, &c)| if c >= 3 { Some((c, id as u32)) } else { None })
        .collect();
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    cands.truncate(HOT_K);
    let t0_cap = (192usize - OBJ_BASE as usize - MRU_CAP_MAX - SPINE_K).min(cands.len());
    let mut t0: Vec<u32> = cands[..t0_cap].iter().map(|&(_, id)| id).collect();
    let mut t1: Vec<u32> = cands[t0_cap..].iter().map(|&(_, id)| id).collect();
    t0.sort_unstable();
    t1.sort_unstable();

    let mut hot_slot = vec![u32::MAX; if cands.is_empty() { 0 } else { n_total_objs }];
    let mut is_hot = vec![false; n_total_objs];
    let t0_len = t0.len();
    let hot_n = t0_len + t1.len();
    for (k, &id) in t0.iter().chain(t1.iter()).enumerate() {
        hot_slot[id as usize] = k as u32;
        is_hot[id as usize] = true;
        noninline_cnt[id as usize] = 0; // hot objects don't occupy shared_id slots
    }

    let mut streams: Vec<Vec<u8>> = (0..NUM_STREAMS_S12).map(|_| Vec::new()).collect();

    // Write `meta`: segment headers + obj counts, preorder_mask, ext_ptrs, 2-tier hot ids.
    {
        let meta = &mut streams[STREAM_META];
        for (si, &b) in segs.iter().enumerate() {
            let sc = &scanned[ref_segs.len() + si];
            let hlen = sc.header.header_len;
            put_uleb(meta, hlen as u64);
            meta.extend_from_slice(&b[..hlen + 8]);
            put_uleb(meta, sc.obj_count as u64);
        }
        put_uleb(meta, preorder_mask);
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

    let mut sem = SemState::with_capacity(n_total_objs);
    let mut spine_head = Vec::with_capacity(n_total_objs);
    let mut spine_depth = Vec::with_capacity(n_total_objs);
    populate_ref_semantics(
        ref_segs,
        &scanned[..ref_segs.len()],
        &mut sem,
        None,
        Some((&mut spine_head, &mut spine_depth)),
    );

    let mut bw_pred = BitWriter::new();
    let mut bw_top = BitWriter::new();
    let mut bw_exc = BitWriter::new();
    let mut rc_shared = BinRangeEncoder::new();
    let mut bm_shared = BinModel::new(16384);
    let mut prev_shared_hist = 0u32;

    let mut obj_sid = vec![u32::MAX; n_total_objs];
    let mut is_shared_or_hot = vec![false; n_total_objs];
    let mut cur_sid = 0u32;
    for id in 0..n_ref_objs {
        let is_sh = noninline_cnt[id] > 0;
        let ctx = shared_ctx_ref(prev_shared_hist);
        rc_shared.encode_bit(is_sh, bm_shared.prob_mut(ctx));
        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
        is_shared_or_hot[id] = is_sh || is_hot[id];
        if is_sh {
            obj_sid[id] = cur_sid;
            cur_sid += 1;
        }
    }

    let mut shape_map: FxHashMap<(u8, u8, u16), u8> = FxHashMap::default();
    let mut shape_list: Vec<(u8, u8, u16)> = Vec::new();
    let mut mrus: [Mru; NUM_PTR_ROLES] = std::array::from_fn(|_| Mru::new(MRU_CAP_MAX));
    let mut sp_fn = SpineTable::for_objs(n_total_objs);
    let mut sp_arg = SpineTable::for_objs(n_total_objs);
    let mut prev_fn_id = 0u32;

    // Reusable flat pools for Pre-Order frames (zero per-node Vec heap allocations!).
    let mut id_pool: Vec<u32> = Vec::with_capacity(4096);
    let mut ref_pool: Vec<RefVal> = Vec::with_capacity(4096);

    for (si, &b) in segs.iter().enumerate() {
        let (seg_start, seg_end) = seg_ranges[si];
        let hdr = &scanned[ref_segs.len() + si].header;
        let word_offs = &seg_word_offs[si];
        let is_std = &seg_is_std[si];
        let arg_inline = &seg_arg_inline[si];

        if use_preorder[si] {
            let cnt = (seg_end - seg_start) as usize;
            let mut visited = vec![false; cnt];
            let root_ptr = r_u64(b, hdr.header_len).unwrap();
            let RefVal::Obj(root_id) = resolve_ptr(&scanned, root_ptr, seg_end) else {
                unreachable!("verified canonical DFS segment");
            };
            visited[(root_id - seg_start) as usize] = true;

            enum EncFrame {
                Spine {
                    id_start: usize,
                    ref_start: usize,
                    k: usize,
                    head_ref: RefVal,
                    h_inline: bool,
                    head_done: bool,
                    raw_head_id: Option<u32>,
                    eff_head: Option<u32>,
                    base_depth: usize,
                    prev_app_id: Option<u32>,
                    next_arg: usize,
                    awaiting_arg: bool,
                },
                Ctor {
                    id: u32,
                    tag: u8,
                    nobj: u8,
                    sc_len: u16,
                    ref_start: usize,
                    next_child: usize,
                    awaiting_child: bool,
                },
                Array {
                    id: u32,
                    n: usize,
                    next_child: usize,
                    awaiting_child: bool,
                    child_shared: usize,
                },
            }

            let mut frames: Vec<EncFrame> = Vec::with_capacity(256);
            id_pool.clear();
            ref_pool.clear();

            let is_foldable_app = |id: u32, visited: &[bool]| -> bool {
                if id < seg_start || id >= seg_end {
                    return false;
                }
                let rel = (id - seg_start) as usize;
                if visited[rel] || noninline_cnt[id as usize] > 0 || is_hot[id as usize] {
                    return false;
                }
                if !is_std.is_empty() && !is_std[rel] {
                    return false;
                }
                let at = obj_offset(word_offs, seg_start, id);
                let tag = b[at + 7];
                let nobj = b[at + 6];
                let sz = u16::from_le_bytes([b[at + 4], b[at + 5]]);
                tag == 5 && nobj == 2 && sz == 32
            };

            let mut cur_id = seg_start;

            #[allow(clippy::too_many_arguments)]
            let enter_node = |id: u32,
                              pctx: ParentCtx,
                              visited: &mut [bool],
                              frames: &mut Vec<EncFrame>,
                              id_pool: &mut Vec<u32>,
                              ref_pool: &mut Vec<RefVal>,
                              cur_id: &mut u32,
                              cur_sid: &mut u32,
                              prev_fn_id: &mut u32,
                              prev_shared_hist: &mut u32,
                              sem: &mut SemState,
                              spine_head: &mut Vec<u32>,
                              spine_depth: &mut Vec<u8>,
                              obj_sid: &mut [u32],
                              is_shared_or_hot: &mut [bool],
                              shape_map: &mut FxHashMap<(u8, u8, u16), u8>,
                              shape_list: &mut Vec<(u8, u8, u16)>,
                              streams: &mut [Vec<u8>],
                              bw_exc: &mut BitWriter,
                              rc_shared: &mut BinRangeEncoder,
                              bm_shared: &mut BinModel,
                              mpz_enc: &mut Option<MpzEncoder>,
                              mrus: &mut [Mru; NUM_PTR_ROLES],
                              sp_fn: &mut SpineTable|
             -> Result<Option<u32>> {
                let at = obj_offset(word_offs, seg_start, id);
                let oh = if has_exceptions {
                    inspect_object(b, at, hdr).expect("segment scanned")
                } else {
                    inspect_object_fast(b, at, hdr)
                };
                if oh.tag <= TAG_MAX_CTOR {
                    let nobj = oh.other;
                    let sc_len = oh.sz - 8 - (nobj as u16) * 8;
                    if oh.tag == 5 && nobj == 2 && sc_len == 8 {
                        let id_start = id_pool.len();
                        let ref_start = ref_pool.len();
                        let mut node = id;
                        let head_ref;
                        loop {
                            let nat = obj_offset(word_offs, seg_start, node);
                            let p_fn = u64::from_le_bytes(b[nat + 8..nat + 16].try_into().unwrap());
                            let p_arg =
                                u64::from_le_bytes(b[nat + 16..nat + 24].try_into().unwrap());
                            let r_fn = resolve_ptr(&scanned, p_fn, node);
                            let r_arg = resolve_ptr(&scanned, p_arg, node);
                            id_pool.push(node);
                            ref_pool.push(r_arg);
                            if id_pool.len() - id_start < MAX_SPINE_LEN {
                                if let RefVal::Obj(fid) = r_fn {
                                    if is_foldable_app(fid, visited) {
                                        visited[(fid - seg_start) as usize] = true;
                                        node = fid;
                                        continue;
                                    }
                                }
                            }
                            head_ref = r_fn;
                            break;
                        }
                        id_pool[id_start..].reverse();
                        ref_pool[ref_start..].reverse();
                        let k = id_pool.len() - id_start;
                        let h_inline = match head_ref {
                            RefVal::Obj(hid) if hid >= seg_start && hid < seg_end => {
                                !visited[(hid - seg_start) as usize]
                            }
                            _ => false,
                        };
                        let tok = &mut streams[STREAM_TOKENS];
                        if k <= 4 {
                            let mut amask = 0u8;
                            for j in 0..k {
                                let aid = id_pool[id_start + j];
                                if arg_inline[(aid - seg_start) as usize] {
                                    amask |= 1u8 << j;
                                }
                            }
                            let code = match k {
                                1 => SPINE1_BASE + ((h_inline as u8) << 1) + amask,
                                2 => SPINE2_BASE + ((h_inline as u8) << 2) + amask,
                                3 => SPINE3_BASE + ((h_inline as u8) << 3) + amask,
                                _ => SPINE4_BASE + ((h_inline as u8) << 4) + amask,
                            };
                            tok.push(code);
                        } else {
                            if k <= 16 {
                                tok.push(SPINE_MID_BASE + (((k - 5) * 2) as u8) + (h_inline as u8));
                            } else {
                                tok.push(SPINE_LONG_BASE + (h_inline as u8));
                                put_uleb(tok, (k - 17) as u64);
                            }
                            let mbytes = k.div_ceil(8);
                            let base_len = tok.len();
                            tok.resize(base_len + mbytes, 0);
                            for j in 0..k {
                                let aid = id_pool[id_start + j];
                                if arg_inline[(aid - seg_start) as usize] {
                                    tok[base_len + (j >> 3)] |= 1u8 << (j & 7);
                                }
                            }
                        }
                        if h_inline {
                            let RefVal::Obj(hid) = head_ref else {
                                unreachable!()
                            };
                            visited[(hid - seg_start) as usize] = true;
                            frames.push(EncFrame::Spine {
                                id_start,
                                ref_start,
                                k,
                                head_ref,
                                h_inline: true,
                                head_done: false,
                                raw_head_id: Some(hid),
                                eff_head: None,
                                base_depth: 0,
                                prev_app_id: None,
                                next_arg: 0,
                                awaiting_arg: false,
                            });
                            return Ok(None);
                        } else {
                            let fn_key = fn_pred_key_preorder(pctx, k, *prev_fn_id);
                            {
                                let (p_ext_split, tail_part) =
                                    streams.split_at_mut(STREAM_PTR_APP_FN_TAIL);
                                let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                                enc_ref_s13(
                                    head_ref,
                                    *cur_sid,
                                    obj_sid,
                                    &ext_ptrs,
                                    &hot_slot,
                                    t0_len,
                                    hot_n,
                                    &mut left[STREAM_PTRS_BASE + 1],
                                    &mut tail_part[0],
                                    &mut right[0],
                                    &mut mrus[1],
                                    Some((sp_fn, Some(fn_key))),
                                );
                            }
                            let (raw_head_id, eff_head, base_depth) = match head_ref {
                                RefVal::Obj(hid) => {
                                    *prev_fn_id = hid;
                                    (
                                        Some(hid),
                                        Some(spine_head[hid as usize]),
                                        spine_depth[hid as usize] as usize,
                                    )
                                }
                                _ => (None, None, 0),
                            };
                            frames.push(EncFrame::Spine {
                                id_start,
                                ref_start,
                                k,
                                head_ref,
                                h_inline: false,
                                head_done: true,
                                raw_head_id,
                                eff_head,
                                base_depth,
                                prev_app_id: None,
                                next_arg: 0,
                                awaiting_arg: false,
                            });
                            return Ok(None);
                        }
                    }

                    // Regular constructor.
                    let code = if let Some(&c) = shape_map.get(&(oh.tag, nobj, sc_len)) {
                        c
                    } else if shape_list.len() < MAX_SHAPES_S13 {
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
                    let ref_start = ref_pool.len();
                    for i in 0..nobj as usize {
                        let p = u64::from_le_bytes(
                            b[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap(),
                        );
                        ref_pool.push(resolve_ptr(&scanned, p, id));
                    }
                    frames.push(EncFrame::Ctor {
                        id,
                        tag: oh.tag,
                        nobj,
                        sc_len,
                        ref_start,
                        next_child: 0,
                        awaiting_child: false,
                    });
                    return Ok(None);
                }

                if oh.tag == TAG_ARRAY {
                    let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                    streams[STREAM_TOKENS].push(TAG_ARRAY);
                    put_uleb(&mut streams[STREAM_ARR_LENS], n as u64);
                    frames.push(EncFrame::Array {
                        id,
                        n,
                        next_child: 0,
                        awaiting_child: false,
                        child_shared: 0,
                    });
                    return Ok(None);
                }

                // 0-child leaf: emit immediately!
                debug_assert_eq!(id, *cur_id);
                sem.push_empty();
                spine_head.push(id);
                spine_depth.push(0);
                let is_exc = !oh.is_standard;
                if has_exceptions {
                    bw_exc.push(is_exc);
                }
                let pad = &b[at + oh.raw_len..at + oh.aligned_len];
                if oh.tag == TAG_SCALAR_ARRAY {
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
                    sem.record_string(id as usize, s);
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
                    sem.record_mpz(id as usize, hdr.is_gmp(), meta8, limbs);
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
                let is_sh = noninline_cnt[id as usize] > 0;
                let sctx = shared_ctx_obj(oh.tag, 0, 0, *prev_shared_hist);
                rc_shared.encode_bit(is_sh, bm_shared.prob_mut(sctx));
                *prev_shared_hist = (*prev_shared_hist << 1) | (is_sh as u32);
                is_shared_or_hot[id as usize] = is_sh || is_hot[id as usize];
                if is_sh {
                    obj_sid[id as usize] = *cur_sid;
                    *cur_sid += 1;
                }
                *cur_id += 1;
                Ok(Some(id))
            };

            let mut pending_enter: Option<(u32, ParentCtx)> = Some((root_id, ParentCtx::Root));

            loop {
                if let Some((nid, pctx)) = pending_enter.take() {
                    let leaf = enter_node(
                        nid,
                        pctx,
                        &mut visited,
                        &mut frames,
                        &mut id_pool,
                        &mut ref_pool,
                        &mut cur_id,
                        &mut cur_sid,
                        &mut prev_fn_id,
                        &mut prev_shared_hist,
                        &mut sem,
                        &mut spine_head,
                        &mut spine_depth,
                        &mut obj_sid,
                        &mut is_shared_or_hot,
                        &mut shape_map,
                        &mut shape_list,
                        &mut streams,
                        &mut bw_exc,
                        &mut rc_shared,
                        &mut bm_shared,
                        &mut mpz_enc,
                        &mut mrus,
                        &mut sp_fn,
                    )?;
                    if leaf.is_some() {
                        continue;
                    }
                    if let Some(EncFrame::Spine {
                        h_inline: true,
                        head_done: false,
                        raw_head_id: Some(hid),
                        ..
                    }) = frames.last()
                    {
                        pending_enter = Some((*hid, ParentCtx::Root));
                        continue;
                    }
                }

                let Some(top) = frames.last_mut() else {
                    break;
                };

                match top {
                    EncFrame::Spine {
                        id_start,
                        ref_start,
                        k,
                        head_ref,
                        h_inline,
                        head_done,
                        raw_head_id,
                        eff_head,
                        base_depth,
                        prev_app_id,
                        next_arg,
                        awaiting_arg,
                    } => {
                        if *h_inline && !*head_done {
                            *head_done = true;
                            if let Some(hid) = *raw_head_id {
                                prev_fn_id = hid;
                                *eff_head = Some(spine_head[hid as usize]);
                                *base_depth = spine_depth[hid as usize] as usize;
                            }
                            continue;
                        }
                        if *awaiting_arg {
                            *awaiting_arg = false;
                            let j = *next_arg - 1;
                            let aid = id_pool[*id_start + j];
                            debug_assert_eq!(aid, cur_id);
                            let fn_val = if j == 0 {
                                *head_ref
                            } else {
                                RefVal::Obj(prev_app_id.unwrap())
                            };
                            let arg_val = ref_pool[*ref_start + j];
                            let refs2 = [fn_val, arg_val];
                            let at = obj_offset(word_offs, seg_start, aid);
                            let is_last = j + 1 == *k;
                            let oh = if has_exceptions && is_last {
                                inspect_object(b, at, hdr).expect("segment scanned")
                            } else {
                                inspect_object_fast(b, at, hdr)
                            };
                            sem.push_empty();
                            spine_head.push(eff_head.unwrap_or(aid));
                            spine_depth.push((*base_depth + j + 1).min(255) as u8);
                            let is_exc = is_last && !oh.is_standard;
                            if has_exceptions && is_last {
                                bw_exc.push(is_exc);
                            }
                            let sc = &b[at + 24..at + 32];
                            let mut handled = false;
                            let (cands, nc) = sem.predict(5, 2, 8, &refs2);
                            if nc > 0 {
                                let actual = u64::from_le_bytes(sc.try_into().unwrap());
                                let mut matched = None;
                                for (ci, &(_, v)) in cands[..nc].iter().enumerate() {
                                    if v == actual {
                                        matched = Some(ci);
                                        break;
                                    }
                                }
                                if let Some(ci) = matched {
                                    bw_pred.push(true);
                                    if nc == 2 {
                                        bw_pred.push(ci == 1);
                                    }
                                    sem.flags[aid as usize] |= cands[ci].0;
                                    sem.val[aid as usize] = actual;
                                    handled = true;
                                } else {
                                    bw_pred.push(false);
                                }
                            }
                            if !handled {
                                streams[STREAM_SCALARS_8].extend_from_slice(sc);
                            }
                            sem.record_aux_ctor(aid as usize, 5, 2, 8, &refs2);
                            if is_exc {
                                streams[STREAM_EXC_BYTES].extend_from_slice(&b[at..at + 8]);
                            }
                            if is_last {
                                let mut cs = 0usize;
                                for &r in &refs2 {
                                    if let RefVal::Obj(cid) = r {
                                        if is_shared_or_hot[cid as usize] {
                                            cs += 1;
                                        }
                                    }
                                }
                                let is_sh = noninline_cnt[aid as usize] > 0;
                                let sctx = shared_ctx_obj(5, 2, cs, prev_shared_hist);
                                rc_shared.encode_bit(is_sh, bm_shared.prob_mut(sctx));
                                prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                                is_shared_or_hot[aid as usize] = is_sh || is_hot[aid as usize];
                                if is_sh {
                                    obj_sid[aid as usize] = cur_sid;
                                    cur_sid += 1;
                                }
                            } else {
                                debug_assert_eq!(noninline_cnt[aid as usize], 0);
                                debug_assert!(!is_hot[aid as usize]);
                                is_shared_or_hot[aid as usize] = false;
                            }
                            *prev_app_id = Some(aid);
                            cur_id += 1;
                            if is_last {
                                let ids_tr = *id_start;
                                let refs_tr = *ref_start;
                                id_pool.truncate(ids_tr);
                                ref_pool.truncate(refs_tr);
                                frames.pop();
                            }
                            continue;
                        }

                        // Advance to next argument j = *next_arg.
                        let j = *next_arg;
                        let arg_ref = ref_pool[*ref_start + j];
                        let a_inline = match arg_ref {
                            RefVal::Obj(cid) if cid >= seg_start && cid < seg_end => {
                                !visited[(cid - seg_start) as usize]
                            }
                            _ => false,
                        };
                        debug_assert_eq!(
                            a_inline,
                            arg_inline[(id_pool[*id_start + j] - seg_start) as usize]
                        );
                        *next_arg = j + 1;
                        *awaiting_arg = true;
                        let depth_j = *base_depth + j;
                        if a_inline {
                            let RefVal::Obj(cid) = arg_ref else {
                                unreachable!()
                            };
                            visited[(cid - seg_start) as usize] = true;
                            let pctx = ParentCtx::SpineArg {
                                head_id: *eff_head,
                                arg_pos: depth_j.min(255) as u8,
                            };
                            pending_enter = Some((cid, pctx));
                        } else {
                            let sp_key = if depth_j < 255 {
                                eff_head.map(|h| ((h as u64) << 8) | (depth_j as u64))
                            } else {
                                None
                            };
                            let (p_ext_split, tail_part) =
                                streams.split_at_mut(STREAM_PTR_APP_ARG_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s13(
                                arg_ref,
                                cur_sid,
                                &obj_sid,
                                &ext_ptrs,
                                &hot_slot,
                                t0_len,
                                hot_n,
                                &mut left[STREAM_PTRS_BASE + 2],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[2],
                                Some((&mut sp_arg, sp_key)),
                            );
                        }
                    }

                    EncFrame::Ctor {
                        id,
                        tag,
                        nobj,
                        sc_len,
                        ref_start,
                        next_child,
                        awaiting_child,
                    } => {
                        if *awaiting_child {
                            *awaiting_child = false;
                        }
                        if *next_child < (*nobj as usize) {
                            let i = *next_child;
                            let r = ref_pool[*ref_start + i];
                            let c_inline = match r {
                                RefVal::Obj(cid) if cid >= seg_start && cid < seg_end => {
                                    !visited[(cid - seg_start) as usize]
                                }
                                _ => false,
                            };
                            bw_top.push(c_inline);
                            *next_child = i + 1;
                            if c_inline {
                                let RefVal::Obj(cid) = r else { unreachable!() };
                                visited[(cid - seg_start) as usize] = true;
                                *awaiting_child = true;
                                pending_enter = Some((
                                    cid,
                                    ParentCtx::Ctor {
                                        tag: *tag,
                                        field: i.min(255) as u8,
                                    },
                                ));
                            } else {
                                let role = ptr_role(*tag, *nobj, *sc_len, i);
                                let tail_idx = tail_stream_for_role(role);
                                let (p_ext_split, tail_part) = streams.split_at_mut(tail_idx);
                                let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                                enc_ref_s13(
                                    r,
                                    cur_sid,
                                    &obj_sid,
                                    &ext_ptrs,
                                    &hot_slot,
                                    t0_len,
                                    hot_n,
                                    &mut left[STREAM_PTRS_BASE + role],
                                    &mut tail_part[0],
                                    &mut right[0],
                                    &mut mrus[role],
                                    None,
                                );
                            }
                            continue;
                        }

                        // Finish Ctor in exact post-order!
                        let cid = *id;
                        let tag_v = *tag;
                        let nobj_v = *nobj;
                        let sc_len_v = *sc_len;
                        let rs = *ref_start;
                        let refs = &ref_pool[rs..rs + nobj_v as usize];
                        debug_assert_eq!(cid, cur_id);
                        let at = obj_offset(word_offs, seg_start, cid);
                        let oh = if has_exceptions {
                            inspect_object(b, at, hdr).expect("segment scanned")
                        } else {
                            inspect_object_fast(b, at, hdr)
                        };
                        sem.push_empty();
                        spine_head.push(cid);
                        spine_depth.push(0);
                        let is_exc = !oh.is_standard;
                        if has_exceptions {
                            bw_exc.push(is_exc);
                        }
                        let pad = &b[at + oh.raw_len..at + oh.aligned_len];
                        let sc = &b[at + 8 + (nobj_v as usize) * 8..at + oh.sz as usize];
                        let mut handled = false;
                        if sc_len_v == 8 || sc_len_v == 16 {
                            let (cands, nc) = sem.predict(tag_v, nobj_v, sc_len_v, refs);
                            if nc > 0 {
                                let actual = u64::from_le_bytes(sc[..8].try_into().unwrap());
                                let zpad_ok = sc_len_v == 8 || sc[9..16].iter().all(|&x| x == 0);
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
                                    if sc_len_v == 16 {
                                        streams[STREAM_EXTRA_BYTE].push(sc[8]);
                                    }
                                    sem.flags[cid as usize] |= cands[ci].0;
                                    sem.val[cid as usize] = actual;
                                    handled = true;
                                } else {
                                    bw_pred.push(false);
                                }
                            }
                        }
                        if !handled && sc_len_v > 0 {
                            let dst_idx = if sc_len_v == 8 {
                                STREAM_SCALARS_8
                            } else {
                                STREAM_SCALARS_OTHER
                            };
                            streams[dst_idx].extend_from_slice(sc);
                        }
                        sem.record_aux_ctor(cid as usize, tag_v, nobj_v, sc_len_v, refs);
                        if is_exc {
                            let exc = &mut streams[STREAM_EXC_BYTES];
                            exc.extend_from_slice(&b[at..at + 8]);
                            exc.extend_from_slice(pad);
                        }
                        let mut cs = 0usize;
                        for &r in refs {
                            if let RefVal::Obj(ch) = r {
                                if is_shared_or_hot[ch as usize] {
                                    cs += 1;
                                }
                            }
                        }
                        let is_sh = noninline_cnt[cid as usize] > 0;
                        let sctx = shared_ctx_obj(tag_v, nobj_v, cs, prev_shared_hist);
                        rc_shared.encode_bit(is_sh, bm_shared.prob_mut(sctx));
                        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                        is_shared_or_hot[cid as usize] = is_sh || is_hot[cid as usize];
                        if is_sh {
                            obj_sid[cid as usize] = cur_sid;
                            cur_sid += 1;
                        }
                        cur_id += 1;
                        ref_pool.truncate(rs);
                        frames.pop();
                    }

                    EncFrame::Array {
                        id,
                        n,
                        next_child,
                        awaiting_child,
                        child_shared,
                    } => {
                        if *awaiting_child {
                            *awaiting_child = false;
                            if is_shared_or_hot[(cur_id - 1) as usize] {
                                *child_shared = child_shared.saturating_add(1);
                            }
                        }
                        if *next_child < *n {
                            let i = *next_child;
                            let at = obj_offset(word_offs, seg_start, *id);
                            let p = u64::from_le_bytes(
                                b[at + 24 + i * 8..at + 32 + i * 8].try_into().unwrap(),
                            );
                            let r = resolve_ptr(&scanned, p, *id);
                            let c_inline = match r {
                                RefVal::Obj(cid) if cid >= seg_start && cid < seg_end => {
                                    !visited[(cid - seg_start) as usize]
                                }
                                _ => false,
                            };
                            bw_top.push(c_inline);
                            *next_child = i + 1;
                            if c_inline {
                                let RefVal::Obj(cid) = r else { unreachable!() };
                                visited[(cid - seg_start) as usize] = true;
                                *awaiting_child = true;
                                pending_enter = Some((cid, ParentCtx::Array));
                            } else {
                                if let RefVal::Obj(ch) = r {
                                    if is_shared_or_hot[ch as usize] {
                                        *child_shared = child_shared.saturating_add(1);
                                    }
                                }
                                let (p_ext_split, tail_part) =
                                    streams.split_at_mut(STREAM_PTR_OTHER_TAIL);
                                let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                                enc_ref_s13(
                                    r,
                                    cur_sid,
                                    &obj_sid,
                                    &ext_ptrs,
                                    &hot_slot,
                                    t0_len,
                                    hot_n,
                                    &mut left[STREAM_PTRS_BASE + 8],
                                    &mut tail_part[0],
                                    &mut right[0],
                                    &mut mrus[8],
                                    None,
                                );
                            }
                            continue;
                        }

                        // Finish Array in exact post-order!
                        let aid = *id;
                        let cs = *child_shared;
                        debug_assert_eq!(aid, cur_id);
                        let at = obj_offset(word_offs, seg_start, aid);
                        let oh = if has_exceptions {
                            inspect_object(b, at, hdr).expect("segment scanned")
                        } else {
                            inspect_object_fast(b, at, hdr)
                        };
                        sem.push_empty();
                        spine_head.push(aid);
                        spine_depth.push(0);
                        let is_exc = !oh.is_standard;
                        if has_exceptions {
                            bw_exc.push(is_exc);
                        }
                        if is_exc {
                            streams[STREAM_EXC_BYTES].extend_from_slice(&b[at..at + 8]);
                        }
                        let is_sh = noninline_cnt[aid as usize] > 0;
                        let sctx = shared_ctx_obj(TAG_ARRAY, 0, cs, prev_shared_hist);
                        rc_shared.encode_bit(is_sh, bm_shared.prob_mut(sctx));
                        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                        is_shared_or_hot[aid as usize] = is_sh || is_hot[aid as usize];
                        if is_sh {
                            obj_sid[aid as usize] = cur_sid;
                            cur_sid += 1;
                        }
                        cur_id += 1;
                        frames.pop();
                    }
                }
            }
            debug_assert_eq!(cur_id, seg_end);
        } else {
            // Post-Order S13 fallback for segments with non-canonical DFS layout.
            let mut stack: Vec<u32> = Vec::with_capacity(4096);
            let mut refs_buf = Vec::with_capacity(16);
            let mut top_buf = Vec::with_capacity(16);
            for cur_id in seg_start..seg_end {
                let at = obj_offset(word_offs, seg_start, cur_id);
                sem.push_empty();
                let oh = if has_exceptions {
                    inspect_object(b, at, hdr).expect("segment scanned")
                } else {
                    inspect_object_fast(b, at, hdr)
                };
                let is_exc = !oh.is_standard;
                if has_exceptions {
                    bw_exc.push(is_exc);
                }
                let pad = &b[at + oh.raw_len..at + oh.aligned_len];
                let mut child_shared = 0usize;

                if oh.tag <= TAG_MAX_CTOR {
                    let nobj = oh.other;
                    let sc_len = oh.sz - 8 - (nobj as u16) * 8;
                    refs_buf.clear();
                    for i in 0..nobj as usize {
                        let p = u64::from_le_bytes(
                            b[at + 8 + i * 8..at + 16 + i * 8].try_into().unwrap(),
                        );
                        let r = resolve_ptr(&scanned, p, cur_id);
                        if let RefVal::Obj(cid) = r {
                            if is_shared_or_hot[cid as usize] {
                                child_shared += 1;
                            }
                        }
                        refs_buf.push(r);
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
                        let arg_head_opt = if top_buf[1] {
                            match refs_buf[1] {
                                RefVal::Obj(aid) => Some(spine_head[aid as usize]),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if !top_buf[0] {
                            let fk = fn_pred_key_postorder(arg_head_opt, prev_fn_id);
                            let (p_ext_split, tail_part) =
                                streams.split_at_mut(STREAM_PTR_APP_FN_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s13(
                                refs_buf[0],
                                cur_sid,
                                &obj_sid,
                                &ext_ptrs,
                                &hot_slot,
                                t0_len,
                                hot_n,
                                &mut left[STREAM_PTRS_BASE + 1],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[1],
                                Some((&mut sp_fn, Some(fk))),
                            );
                        }
                        let (sp_key, new_head, new_depth) = match refs_buf[0] {
                            RefVal::Obj(fid) => {
                                prev_fn_id = fid;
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
                            enc_ref_s13(
                                refs_buf[1],
                                cur_sid,
                                &obj_sid,
                                &ext_ptrs,
                                &hot_slot,
                                t0_len,
                                hot_n,
                                &mut left[STREAM_PTRS_BASE + 2],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[2],
                                Some((&mut sp_arg, sp_key)),
                            );
                        }
                        spine_head.push(new_head);
                        spine_depth.push(new_depth);
                    } else {
                        let code = if let Some(&c) = shape_map.get(&(oh.tag, nobj, sc_len)) {
                            c
                        } else if shape_list.len() < MAX_SHAPES_S13 {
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
                        for i in (0..nobj as usize).rev() {
                            if top_buf[i] {
                                continue;
                            }
                            let role = ptr_role(oh.tag, nobj, sc_len, i);
                            let tail_idx = tail_stream_for_role(role);
                            let (p_ext_split, tail_part) = streams.split_at_mut(tail_idx);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s13(
                                refs_buf[i],
                                cur_sid,
                                &obj_sid,
                                &ext_ptrs,
                                &hot_slot,
                                t0_len,
                                hot_n,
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
                    spine_head.push(cur_id);
                    spine_depth.push(0);
                    if oh.tag == TAG_ARRAY {
                        let n = u64::from_le_bytes(b[at + 8..at + 16].try_into().unwrap()) as usize;
                        streams[STREAM_TOKENS].push(TAG_ARRAY);
                        put_uleb(&mut streams[STREAM_ARR_LENS], n as u64);
                        for i in (0..n).rev() {
                            let p = u64::from_le_bytes(
                                b[at + 24 + i * 8..at + 32 + i * 8].try_into().unwrap(),
                            );
                            let r = resolve_ptr(&scanned, p, cur_id);
                            if let RefVal::Obj(cid) = r {
                                if is_shared_or_hot[cid as usize] {
                                    child_shared += 1;
                                }
                            }
                            let is_t = matches!(r, RefVal::Obj(tid) if stack.last() == Some(&tid));
                            bw_top.push(is_t);
                            if is_t {
                                stack.pop();
                                continue;
                            }
                            let (p_ext_split, tail_part) =
                                streams.split_at_mut(STREAM_PTR_OTHER_TAIL);
                            let (left, right) = p_ext_split.split_at_mut(STREAM_PTR_EXT);
                            enc_ref_s13(
                                r,
                                cur_sid,
                                &obj_sid,
                                &ext_ptrs,
                                &hot_slot,
                                t0_len,
                                hot_n,
                                &mut left[STREAM_PTRS_BASE + 8],
                                &mut tail_part[0],
                                &mut right[0],
                                &mut mrus[8],
                                None,
                            );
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

                let is_sh = noninline_cnt[cur_id as usize] > 0;
                let nobj_ctx = if oh.tag <= TAG_MAX_CTOR { oh.other } else { 0 };
                let sctx = shared_ctx_obj(oh.tag, nobj_ctx, child_shared, prev_shared_hist);
                rc_shared.encode_bit(is_sh, bm_shared.prob_mut(sctx));
                prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                is_shared_or_hot[cur_id as usize] = is_sh || is_hot[cur_id as usize];
                if is_sh {
                    obj_sid[cur_id as usize] = cur_sid;
                    cur_sid += 1;
                }
                stack.push(cur_id);
            }
        }
    }

    streams[STREAM_PRED_FLAGS] = bw_pred.finish();
    streams[STREAM_TOP_BITS] = bw_top.finish();
    streams[STREAM_SHARED_BITS] = rc_shared.finish();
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

/// Stream-decode `S13` columnar streams into caller-provided [`SegmentSink`]s.
#[allow(clippy::too_many_arguments)]
pub fn decode_to_sinks<S: SegmentSink>(
    streams: &[&[u8]],
    expected_seg_lens: &[usize],
    ref_segs: &[&[u8]],
    has_exceptions: bool,
    mpz_adaptive: bool,
    backend: Backend,
    threads: usize,
    sinks: &mut [S],
) -> Result<()> {
    if streams.len() != NUM_STREAMS_S12 {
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

    let preorder_mask = mc.read_uleb()?;
    if nsegs < 64 && (preorder_mask >> nsegs) != 0 {
        return Err(Error::CorruptData("reserved preorder_mask bits set"));
    }

    let n_total_objs = n_ref_objs
        .checked_add(total_enc_objs)
        .ok_or(Error::CorruptData("total object count overflow"))?;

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
    let mut is_hot = vec![false; n_total_objs];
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
            is_hot[prev as usize] = true;
        }
    }

    let nshapes = mc.read_uleb_usize("nshapes")?;
    if nshapes > MAX_SHAPES_S13 {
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

    let mut obj_addrs = Vec::with_capacity(n_total_objs);
    let mut sem = SemState::with_capacity(n_total_objs);
    let mut spine_head = Vec::with_capacity(n_total_objs);
    let mut spine_depth = Vec::with_capacity(n_total_objs);
    populate_ref_semantics(
        ref_segs,
        &scanned_refs,
        &mut sem,
        Some(&mut obj_addrs),
        Some((&mut spine_head, &mut spine_depth)),
    );

    let mut br_pred = BitReader::new(streams[STREAM_PRED_FLAGS]);
    let mut br_top = BitReader::new(streams[STREAM_TOP_BITS]);
    let mut br_exc = BitReader::new(streams[STREAM_EXC_BITS]);
    let mut rc_shared = BinRangeDecoder::new(streams[STREAM_SHARED_BITS]);
    let mut bm_shared = BinModel::new(16384);
    let mut prev_shared_hist = 0u32;

    let mut mpz_dec = if mpz_adaptive {
        Some(MpzDecoder::new_with_threads(backend, threads)?)
    } else {
        None
    };

    let mut sid_to_obj = Vec::new();
    let mut is_shared_or_hot = Vec::with_capacity(n_total_objs);
    for (id, &hot) in is_hot.iter().enumerate().take(n_ref_objs) {
        let ctx = shared_ctx_ref(prev_shared_hist);
        let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(ctx))?;
        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
        is_shared_or_hot.push(is_sh || hot);
        if is_sh {
            sid_to_obj.push(id as u32);
        }
    }

    let mut mrus: [Mru; NUM_PTR_ROLES] = std::array::from_fn(|_| Mru::new(MRU_CAP_MAX));
    let mut sp_fn = SpineTable::for_objs(n_total_objs);
    let mut sp_arg = SpineTable::for_objs(n_total_objs);
    let mut prev_fn_id = 0u32;
    let mut obj_buf = Vec::with_capacity(256);
    let mut ref_pool: Vec<RefVal> = Vec::with_capacity(4096);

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
    let tail_fn_s = streams[STREAM_PTR_APP_FN_TAIL];
    let tail_arg_s = streams[STREAM_PTR_APP_ARG_TAIL];
    let tail_oth_s = streams[STREAM_PTR_OTHER_TAIL];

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

    let mut cur_id = n_ref_objs as u32;

    for si in 0..nsegs {
        let (hdr, cnt, exp_len) = seg_headers[si];
        let sink = &mut sinks[si];
        let is_pre = si < 64 && ((preorder_mask >> si) & 1 != 0);

        if is_pre {
            if cnt == 0 {
                return Err(Error::CorruptData("preorder segment cannot have 0 objects"));
            }

            enum DecFrame<'a> {
                Spine {
                    k: usize,
                    inline_mask_small: u16,
                    inline_mask_slice: &'a [u8],
                    head_ref: Option<RefVal>,
                    eff_head: Option<u32>,
                    base_depth: usize,
                    prev_app_id: Option<u32>,
                    next_arg: usize,
                    awaiting_head: bool,
                    awaiting_arg: bool,
                    cur_arg: Option<RefVal>,
                },
                Ctor {
                    tag: u8,
                    nobj: u8,
                    sc_len: u16,
                    ref_start: usize,
                    awaiting_child: bool,
                },
                Array {
                    n: usize,
                    ref_start: usize,
                    awaiting_child: bool,
                },
            }

            let mut frames: Vec<DecFrame<'_>> = Vec::with_capacity(256);
            ref_pool.clear();
            let mut emitted_in_seg = 0usize;
            let mut reserved_objs = 1usize;
            let mut last_finished_id: Option<u32> = None;
            let mut pending_enter: Option<ParentCtx> = Some(ParentCtx::Root);

            loop {
                if let Some(pctx) = pending_enter.take() {
                    let code = take_u8(tok_s, &mut tp, "tokens")?;
                    if (SPINE1_BASE..=SPINE_LONG_BASE + 1).contains(&code) {
                        let (k, h_inline, inline_mask_small, inline_mask_slice): (
                            usize,
                            bool,
                            u16,
                            &[u8],
                        ) = if code < SPINE2_BASE {
                            let d = code - SPINE1_BASE;
                            (1usize, (d >> 1) != 0, (d & 1) as u16, &[])
                        } else if code < SPINE3_BASE {
                            let d = code - SPINE2_BASE;
                            (2usize, (d >> 2) != 0, (d & 3) as u16, &[])
                        } else if code < SPINE4_BASE {
                            let d = code - SPINE3_BASE;
                            (3usize, (d >> 3) != 0, (d & 7) as u16, &[])
                        } else if code < SPINE_MID_BASE {
                            let d = code - SPINE4_BASE;
                            (4usize, (d >> 4) != 0, (d & 15) as u16, &[])
                        } else if code < SPINE_LONG_BASE {
                            let d = (code - SPINE_MID_BASE) as usize;
                            let k = (d >> 1) + 5;
                            let mbytes = k.div_ceil(8);
                            let sl = take_slice(tok_s, &mut tp, mbytes, "spine.amask")?;
                            let rem = k & 7;
                            if rem != 0 && (sl[mbytes - 1] >> rem) != 0 {
                                return Err(Error::CorruptData("reserved spine mask bits set"));
                            }
                            let sm = if mbytes == 1 {
                                sl[0] as u16
                            } else {
                                u16::from_le_bytes([sl[0], sl[1]])
                            };
                            (k, (d & 1) != 0, sm, &[])
                        } else {
                            let extra = usize::try_from(get_uleb(tok_s, &mut tp)?)
                                .map_err(|_| Error::CorruptData("spine len overflow"))?;
                            let k = 17usize
                                .checked_add(extra)
                                .ok_or(Error::CorruptData("spine len overflow"))?;
                            if k > MAX_SPINE_LEN {
                                return Err(Error::CorruptData("invalid spine length"));
                            }
                            let mbytes = k.div_ceil(8);
                            let sl = take_slice(tok_s, &mut tp, mbytes, "spine.long_amask")?;
                            let rem = k & 7;
                            if rem != 0 && (sl[mbytes - 1] >> rem) != 0 {
                                return Err(Error::CorruptData("reserved spine mask bits set"));
                            }
                            (k, (code - SPINE_LONG_BASE) != 0, 0, sl)
                        };
                        if k == 0 || k > MAX_SPINE_LEN {
                            return Err(Error::CorruptData("invalid spine length"));
                        }
                        reserved_objs = reserved_objs
                            .checked_add(k - 1)
                            .ok_or(Error::CorruptData("reserved_objs overflow"))?;
                        if reserved_objs > cnt {
                            return Err(Error::CorruptData("spine exceeds segment obj_count"));
                        }
                        if h_inline {
                            reserved_objs = reserved_objs
                                .checked_add(1)
                                .ok_or(Error::CorruptData("reserved_objs overflow"))?;
                            if reserved_objs > cnt {
                                return Err(Error::CorruptData(
                                    "inline head exceeds segment obj_count",
                                ));
                            }
                            frames.push(DecFrame::Spine {
                                k,
                                inline_mask_small,
                                inline_mask_slice,
                                head_ref: None,
                                eff_head: None,
                                base_depth: 0,
                                prev_app_id: None,
                                next_arg: 0,
                                awaiting_head: true,
                                awaiting_arg: false,
                                cur_arg: None,
                            });
                            pending_enter = Some(ParentCtx::Root);
                            continue;
                        } else {
                            let fn_key = fn_pred_key_preorder(pctx, k, prev_fn_id);
                            let href = dec_ref_s13(
                                cur_id,
                                &sid_to_obj,
                                &ext_ptrs,
                                &hot_ids,
                                t0_len,
                                streams[STREAM_PTRS_BASE + 1],
                                &mut pp[1],
                                tail_fn_s,
                                &mut tail_p[0],
                                ext_s,
                                &mut px,
                                &mut mrus[1],
                                Some((&mut sp_fn, Some(fn_key))),
                            )?;
                            let (eff_head, base_depth) = match href {
                                RefVal::Obj(hid) => {
                                    prev_fn_id = hid;
                                    (
                                        Some(spine_head[hid as usize]),
                                        spine_depth[hid as usize] as usize,
                                    )
                                }
                                _ => (None, 0),
                            };
                            frames.push(DecFrame::Spine {
                                k,
                                inline_mask_small,
                                inline_mask_slice,
                                head_ref: Some(href),
                                eff_head,
                                base_depth,
                                prev_app_id: None,
                                next_arg: 0,
                                awaiting_head: false,
                                awaiting_arg: false,
                                cur_arg: None,
                            });
                            continue;
                        }
                    } else if code <= SHAPE_ESCAPE {
                        let (tag, nobj, sc_len) = if code < SHAPE_ESCAPE {
                            *shapes
                                .get(code as usize)
                                .ok_or(Error::CorruptData("shape code out of range"))?
                        } else {
                            let t = take_u8(tok_s, &mut tp, "esc.tag")?;
                            let no = take_u8(tok_s, &mut tp, "esc.nobj")?;
                            let sc = u16::try_from(get_uleb(tok_s, &mut tp)?)
                                .map_err(|_| Error::CorruptData("esc.sc_len"))?;
                            (t, no, sc)
                        };
                        if tag > TAG_MAX_CTOR {
                            return Err(Error::CorruptData("ctor tag > 243"));
                        }
                        let sz_usize = 8usize + (nobj as usize) * 8 + (sc_len as usize);
                        if sz_usize > u16::MAX as usize {
                            return Err(Error::CorruptData("ctor size overflow"));
                        }
                        frames.push(DecFrame::Ctor {
                            tag,
                            nobj,
                            sc_len,
                            ref_start: ref_pool.len(),
                            awaiting_child: false,
                        });
                        continue;
                    } else if code == TAG_ARRAY {
                        let n = usize::try_from(get_uleb(al_s, &mut alp)?)
                            .map_err(|_| Error::CorruptData("array len overflow"))?;
                        if n > exp_len / 8 || n > streams[STREAM_TOP_BITS].len().saturating_mul(8) {
                            return Err(Error::CorruptData("array len exceeds segment capacity"));
                        }
                        frames.push(DecFrame::Array {
                            n,
                            ref_start: ref_pool.len(),
                            awaiting_child: false,
                        });
                        continue;
                    } else {
                        if emitted_in_seg >= cnt {
                            return Err(Error::CorruptData("emitted objects exceed obj_count"));
                        }
                        let at = sink.len();
                        let addr = hdr.base_addr.wrapping_add(at as u64);
                        obj_addrs.push(addr);
                        sem.push_empty();
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                        let is_exc = if has_exceptions {
                            br_exc.next("exc_bits")?
                        } else {
                            false
                        };
                        let raw_len: usize;
                        if code == TAG_SCALAR_ARRAY {
                            let elem_sz = take_u8(sa_s, &mut sap, "sarr.elem_sz")?;
                            let n = usize::try_from(get_uleb(sa_s, &mut sap)?)
                                .map_err(|_| Error::CorruptData("sarr len overflow"))?;
                            let bl = n
                                .checked_mul(elem_sz as usize)
                                .ok_or(Error::CorruptData("sarr byte overflow"))?;
                            raw_len = 24usize
                                .checked_add(bl)
                                .ok_or(Error::CorruptData("sarr size overflow"))?;
                            let aligned =
                                align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                            if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                                return Err(Error::CorruptData("sarr exceeds segment length"));
                            }
                            let data = take_slice(sa_s, &mut sap, bl, "sarr.data")?;
                            let mut hdr24 = [0u8; 24];
                            if is_exc {
                                hdr24[..8].copy_from_slice(take_slice(
                                    ex_s,
                                    &mut exp,
                                    8,
                                    "exc.sarr_hdr",
                                )?);
                            } else {
                                hdr24[..8].copy_from_slice(&[
                                    0,
                                    0,
                                    0,
                                    0,
                                    1,
                                    0,
                                    elem_sz,
                                    TAG_SCALAR_ARRAY,
                                ]);
                            }
                            hdr24[8..16].copy_from_slice(&(n as u64).to_le_bytes());
                            hdr24[16..24].copy_from_slice(&(n as u64).to_le_bytes());
                            sink.write_bytes(&hdr24)?;
                            sink.write_bytes(data)?;
                            let pad_len = (8 - (raw_len & 7)) & 7;
                            if pad_len > 0 {
                                if is_exc {
                                    sink.write_bytes(take_slice(
                                        ex_s, &mut exp, pad_len, "exc.pad",
                                    )?)?;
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
                            let aligned =
                                align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                            if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                                return Err(Error::CorruptData("string exceeds segment length"));
                            }
                            let s = take_slice(sb_s, &mut sbp, slen, "str_bytes")?;
                            let mut hdr32 = [0u8; 32];
                            let nul: u8;
                            if is_exc {
                                hdr32[..8].copy_from_slice(take_slice(
                                    ex_s,
                                    &mut exp,
                                    8,
                                    "exc.str_hdr",
                                )?);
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
                                    sink.write_bytes(take_slice(
                                        ex_s, &mut exp, pad_len, "exc.pad",
                                    )?)?;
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
                            let aligned =
                                align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                            if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                                return Err(Error::CorruptData("mpz exceeds segment length"));
                            }
                            let mut hdr24 = [0u8; 24];
                            if is_exc {
                                hdr24[..8].copy_from_slice(take_slice(
                                    ex_s,
                                    &mut exp,
                                    8,
                                    "exc.mpz_hdr",
                                )?);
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
                                let (lo8, high_all_zero) = md.decode_limbs_streaming(
                                    mz_s,
                                    &mut mzp,
                                    bl,
                                    |chunk| match chunk {
                                        LimbsChunk::Bytes(b) => sink.write_bytes(b),
                                        LimbsChunk::Zeros(nz) => sink.write_zeros(nz),
                                    },
                                )?;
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
                                    sink.write_bytes(take_slice(
                                        ex_s, &mut exp, pad_len, "exc.pad",
                                    )?)?;
                                } else {
                                    sink.write_bytes(&[0u8; 7][..pad_len])?;
                                }
                            }
                        } else {
                            if code < 244 {
                                return Err(Error::CorruptData("reserved token code"));
                            }
                            let sz = usize::try_from(get_uleb(oo_s, &mut oop)?)
                                .map_err(|_| Error::CorruptData("other_obj len overflow"))?;
                            raw_len = sz;
                            let aligned =
                                align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                            if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                                return Err(Error::CorruptData("other_obj exceeds segment length"));
                            }
                            sink.write_bytes(take_slice(oo_s, &mut oop, sz, "other_obj")?)?;
                            let pad_len = (8 - (raw_len & 7)) & 7;
                            if pad_len > 0 {
                                if is_exc {
                                    sink.write_bytes(take_slice(
                                        ex_s, &mut exp, pad_len, "exc.pad",
                                    )?)?;
                                } else {
                                    sink.write_bytes(&[0u8; 7][..pad_len])?;
                                }
                            }
                        }
                        let sctx = shared_ctx_obj(code, 0, 0, prev_shared_hist);
                        let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(sctx))?;
                        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                        is_shared_or_hot.push(is_sh || is_hot[cur_id as usize]);
                        if is_sh {
                            sid_to_obj.push(cur_id);
                        }
                        last_finished_id = Some(cur_id);
                        cur_id += 1;
                        emitted_in_seg += 1;
                        continue;
                    }
                }

                let Some(top) = frames.last_mut() else {
                    break;
                };

                match top {
                    DecFrame::Spine {
                        k,
                        inline_mask_small,
                        inline_mask_slice,
                        head_ref,
                        eff_head,
                        base_depth,
                        prev_app_id,
                        next_arg,
                        awaiting_head,
                        awaiting_arg,
                        cur_arg,
                    } => {
                        if *awaiting_head {
                            let hid = last_finished_id
                                .take()
                                .ok_or(Error::CorruptData("missing inline spine head"))?;
                            *head_ref = Some(RefVal::Obj(hid));
                            *eff_head = Some(spine_head[hid as usize]);
                            *base_depth = spine_depth[hid as usize] as usize;
                            prev_fn_id = hid;
                            *awaiting_head = false;
                            continue;
                        }
                        if *awaiting_arg {
                            let arg_val = if let Some(v) = cur_arg.take() {
                                v
                            } else {
                                RefVal::Obj(
                                    last_finished_id
                                        .take()
                                        .ok_or(Error::CorruptData("missing inline spine arg"))?,
                                )
                            };
                            *awaiting_arg = false;
                            let j = *next_arg - 1;
                            let is_last = j + 1 == *k;
                            if emitted_in_seg >= cnt {
                                return Err(Error::CorruptData("emitted objects exceed obj_count"));
                            }
                            let at = sink.len();
                            if at.checked_add(32).is_none_or(|e| e > exp_len) {
                                return Err(Error::CorruptData("spine app exceeds segment length"));
                            }
                            let addr = hdr.base_addr.wrapping_add(at as u64);
                            obj_addrs.push(addr);
                            sem.push_empty();
                            spine_head.push(eff_head.unwrap_or(cur_id));
                            spine_depth.push((*base_depth + j + 1).min(255) as u8);
                            let is_exc = if has_exceptions && is_last {
                                br_exc.next("exc_bits")?
                            } else {
                                false
                            };
                            let fn_val = if j == 0 {
                                head_ref.ok_or(Error::CorruptData("missing spine head_ref"))?
                            } else {
                                RefVal::Obj(prev_app_id.unwrap())
                            };
                            let refs2 = [fn_val, arg_val];
                            obj_buf.clear();
                            if is_exc {
                                obj_buf.extend_from_slice(take_slice(
                                    ex_s,
                                    &mut exp,
                                    8,
                                    "exc.ctor_hdr",
                                )?);
                            } else {
                                obj_buf.extend_from_slice(&0u32.to_le_bytes());
                                obj_buf.extend_from_slice(&32u16.to_le_bytes());
                                obj_buf.push(2);
                                obj_buf.push(5);
                            }
                            for &r in &refs2 {
                                let w = match r {
                                    RefVal::Ext(w) => w,
                                    RefVal::Scalar(v) => (v << 1) | 1,
                                    RefVal::Obj(tid) => obj_addrs[tid as usize],
                                };
                                obj_buf.extend_from_slice(&w.to_le_bytes());
                            }
                            let mut handled = false;
                            let (cands, nc) = sem.predict(5, 2, 8, &refs2);
                            if nc > 0 && br_pred.next("pred_flags")? {
                                let ci = if nc == 2 && br_pred.next("pred_flags2")? {
                                    1
                                } else {
                                    0
                                };
                                let (kf, pred) = cands[ci];
                                obj_buf.extend_from_slice(&pred.to_le_bytes());
                                sem.flags[cur_id as usize] |= kf;
                                sem.val[cur_id as usize] = pred;
                                handled = true;
                            }
                            if !handled {
                                obj_buf
                                    .extend_from_slice(take_slice(s8_s, &mut s8p, 8, "scalars_8")?);
                            }
                            sink.write_bytes(&obj_buf)?;
                            sem.record_aux_ctor(cur_id as usize, 5, 2, 8, &refs2);

                            if is_last {
                                let mut cs = 0usize;
                                for &r in &refs2 {
                                    if let RefVal::Obj(cid) = r {
                                        if is_shared_or_hot[cid as usize] {
                                            cs += 1;
                                        }
                                    }
                                }
                                let sctx = shared_ctx_obj(5, 2, cs, prev_shared_hist);
                                let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(sctx))?;
                                prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                                is_shared_or_hot.push(is_sh || is_hot[cur_id as usize]);
                                if is_sh {
                                    sid_to_obj.push(cur_id);
                                }
                            } else {
                                is_shared_or_hot.push(false);
                            }
                            *prev_app_id = Some(cur_id);
                            let finished_id = cur_id;
                            cur_id += 1;
                            emitted_in_seg += 1;
                            if is_last {
                                last_finished_id = Some(finished_id);
                                frames.pop();
                            }
                            continue;
                        }

                        let j = *next_arg;
                        let a_inline = if inline_mask_slice.is_empty() {
                            ((*inline_mask_small >> j) & 1) != 0
                        } else {
                            ((inline_mask_slice[j >> 3] >> (j & 7)) & 1) != 0
                        };
                        *next_arg = j + 1;
                        *awaiting_arg = true;
                        let depth_j = *base_depth + j;
                        if a_inline {
                            reserved_objs = reserved_objs
                                .checked_add(1)
                                .ok_or(Error::CorruptData("reserved_objs overflow"))?;
                            if reserved_objs > cnt {
                                return Err(Error::CorruptData(
                                    "inline arg exceeds segment obj_count",
                                ));
                            }
                            pending_enter = Some(ParentCtx::SpineArg {
                                head_id: *eff_head,
                                arg_pos: depth_j.min(255) as u8,
                            });
                        } else {
                            let sp_key = if depth_j < 255 {
                                eff_head.map(|h| ((h as u64) << 8) | (depth_j as u64))
                            } else {
                                None
                            };
                            let r = dec_ref_s13(
                                cur_id,
                                &sid_to_obj,
                                &ext_ptrs,
                                &hot_ids,
                                t0_len,
                                streams[STREAM_PTRS_BASE + 2],
                                &mut pp[2],
                                tail_arg_s,
                                &mut tail_p[1],
                                ext_s,
                                &mut px,
                                &mut mrus[2],
                                Some((&mut sp_arg, sp_key)),
                            )?;
                            *cur_arg = Some(r);
                        }
                    }

                    DecFrame::Ctor {
                        tag,
                        nobj,
                        sc_len,
                        ref_start,
                        awaiting_child,
                    } => {
                        if *awaiting_child {
                            let cid = last_finished_id
                                .take()
                                .ok_or(Error::CorruptData("missing inline ctor child"))?;
                            ref_pool.push(RefVal::Obj(cid));
                            *awaiting_child = false;
                        }
                        let cur_len = ref_pool.len() - *ref_start;
                        if cur_len < (*nobj as usize) {
                            let i = cur_len;
                            let c_inline = br_top.next("top_bits(ctor)")?;
                            if c_inline {
                                reserved_objs = reserved_objs
                                    .checked_add(1)
                                    .ok_or(Error::CorruptData("reserved_objs overflow"))?;
                                if reserved_objs > cnt {
                                    return Err(Error::CorruptData(
                                        "inline child exceeds segment obj_count",
                                    ));
                                }
                                *awaiting_child = true;
                                pending_enter = Some(ParentCtx::Ctor {
                                    tag: *tag,
                                    field: i.min(255) as u8,
                                });
                            } else {
                                let role = ptr_role(*tag, *nobj, *sc_len, i);
                                let (ts, tp_idx) = match role {
                                    1 => (tail_fn_s, 0),
                                    2 => (tail_arg_s, 1),
                                    _ => (tail_oth_s, 2),
                                };
                                let r = dec_ref_s13(
                                    cur_id,
                                    &sid_to_obj,
                                    &ext_ptrs,
                                    &hot_ids,
                                    t0_len,
                                    streams[STREAM_PTRS_BASE + role],
                                    &mut pp[role],
                                    ts,
                                    &mut tail_p[tp_idx],
                                    ext_s,
                                    &mut px,
                                    &mut mrus[role],
                                    None,
                                )?;
                                ref_pool.push(r);
                            }
                            continue;
                        }

                        // Emit Ctor in exact post-order!
                        if emitted_in_seg >= cnt {
                            return Err(Error::CorruptData("emitted objects exceed obj_count"));
                        }
                        let tag_v = *tag;
                        let nobj_v = *nobj;
                        let sc_len_v = *sc_len;
                        let rs = *ref_start;
                        let refs = &ref_pool[rs..rs + nobj_v as usize];
                        let sz_usize = 8usize + (nobj_v as usize) * 8 + (sc_len_v as usize);
                        let raw_len = sz_usize;
                        let aligned =
                            align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                        let at = sink.len();
                        if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                            return Err(Error::CorruptData("ctor exceeds segment length"));
                        }
                        let addr = hdr.base_addr.wrapping_add(at as u64);
                        obj_addrs.push(addr);
                        sem.push_empty();
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                        let is_exc = if has_exceptions {
                            br_exc.next("exc_bits")?
                        } else {
                            false
                        };
                        obj_buf.clear();
                        if is_exc {
                            obj_buf.extend_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.ctor_hdr",
                            )?);
                        } else {
                            obj_buf.extend_from_slice(&0u32.to_le_bytes());
                            obj_buf.extend_from_slice(&(sz_usize as u16).to_le_bytes());
                            obj_buf.push(nobj_v);
                            obj_buf.push(tag_v);
                        }
                        let mut cs = 0usize;
                        for &r in refs {
                            let w = match r {
                                RefVal::Ext(w) => w,
                                RefVal::Scalar(v) => (v << 1) | 1,
                                RefVal::Obj(tid) => {
                                    if is_shared_or_hot[tid as usize] {
                                        cs += 1;
                                    }
                                    obj_addrs[tid as usize]
                                }
                            };
                            obj_buf.extend_from_slice(&w.to_le_bytes());
                        }
                        let mut handled = false;
                        if sc_len_v == 8 || sc_len_v == 16 {
                            let (cands, nc) = sem.predict(tag_v, nobj_v, sc_len_v, refs);
                            if nc > 0 && br_pred.next("pred_flags")? {
                                let ci = if nc == 2 && br_pred.next("pred_flags2")? {
                                    1
                                } else {
                                    0
                                };
                                let (kf, pred) = cands[ci];
                                obj_buf.extend_from_slice(&pred.to_le_bytes());
                                if sc_len_v == 16 {
                                    obj_buf.push(take_u8(eb_s, &mut ep, "extra_byte")?);
                                    obj_buf.extend_from_slice(&[0u8; 7]);
                                }
                                sem.flags[cur_id as usize] |= kf;
                                sem.val[cur_id as usize] = pred;
                                handled = true;
                            }
                        }
                        if !handled && sc_len_v > 0 {
                            let sl = sc_len_v as usize;
                            if sc_len_v == 8 {
                                obj_buf
                                    .extend_from_slice(take_slice(s8_s, &mut s8p, 8, "scalars_8")?);
                            } else {
                                obj_buf.extend_from_slice(take_slice(
                                    so_s,
                                    &mut sop,
                                    sl,
                                    "scalars_other",
                                )?);
                            }
                        }
                        let pad_len = (8 - (raw_len & 7)) & 7;
                        if pad_len > 0 {
                            if is_exc {
                                obj_buf.extend_from_slice(take_slice(
                                    ex_s, &mut exp, pad_len, "exc.pad",
                                )?);
                            } else {
                                obj_buf.extend_from_slice(&[0u8; 7][..pad_len]);
                            }
                        }
                        sink.write_bytes(&obj_buf)?;
                        sem.record_aux_ctor(cur_id as usize, tag_v, nobj_v, sc_len_v, refs);

                        let sctx = shared_ctx_obj(tag_v, nobj_v, cs, prev_shared_hist);
                        let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(sctx))?;
                        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                        is_shared_or_hot.push(is_sh || is_hot[cur_id as usize]);
                        if is_sh {
                            sid_to_obj.push(cur_id);
                        }
                        last_finished_id = Some(cur_id);
                        cur_id += 1;
                        emitted_in_seg += 1;
                        ref_pool.truncate(rs);
                        frames.pop();
                    }

                    DecFrame::Array {
                        n,
                        ref_start,
                        awaiting_child,
                    } => {
                        if *awaiting_child {
                            let cid = last_finished_id
                                .take()
                                .ok_or(Error::CorruptData("missing inline array child"))?;
                            ref_pool.push(RefVal::Obj(cid));
                            *awaiting_child = false;
                        }
                        let cur_len = ref_pool.len() - *ref_start;
                        if cur_len < *n {
                            let c_inline = br_top.next("top_bits(arr)")?;
                            if c_inline {
                                reserved_objs = reserved_objs
                                    .checked_add(1)
                                    .ok_or(Error::CorruptData("reserved_objs overflow"))?;
                                if reserved_objs > cnt {
                                    return Err(Error::CorruptData(
                                        "inline array elem exceeds segment obj_count",
                                    ));
                                }
                                *awaiting_child = true;
                                pending_enter = Some(ParentCtx::Array);
                            } else {
                                let r = dec_ref_s13(
                                    cur_id,
                                    &sid_to_obj,
                                    &ext_ptrs,
                                    &hot_ids,
                                    t0_len,
                                    streams[STREAM_PTRS_BASE + 8],
                                    &mut pp[8],
                                    tail_oth_s,
                                    &mut tail_p[2],
                                    ext_s,
                                    &mut px,
                                    &mut mrus[8],
                                    None,
                                )?;
                                ref_pool.push(r);
                            }
                            continue;
                        }

                        // Emit Array in exact post-order!
                        if emitted_in_seg >= cnt {
                            return Err(Error::CorruptData("emitted objects exceed obj_count"));
                        }
                        let rs = *ref_start;
                        let elems = &ref_pool[rs..rs + *n];
                        let payload_bytes = (*n)
                            .checked_mul(8)
                            .ok_or(Error::CorruptData("array byte overflow"))?;
                        let raw_len = 24usize
                            .checked_add(payload_bytes)
                            .ok_or(Error::CorruptData("array size overflow"))?;
                        let at = sink.len();
                        if at.checked_add(raw_len).is_none_or(|e| e > exp_len) {
                            return Err(Error::CorruptData("array exceeds segment length"));
                        }
                        let addr = hdr.base_addr.wrapping_add(at as u64);
                        obj_addrs.push(addr);
                        sem.push_empty();
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                        let is_exc = if has_exceptions {
                            br_exc.next("exc_bits")?
                        } else {
                            false
                        };
                        let mut hdr24 = [0u8; 24];
                        if is_exc {
                            hdr24[..8].copy_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.arr_hdr",
                            )?);
                        } else {
                            hdr24[..8].copy_from_slice(&[0, 0, 0, 0, 1, 0, 0, TAG_ARRAY]);
                        }
                        hdr24[8..16].copy_from_slice(&(*n as u64).to_le_bytes());
                        hdr24[16..24].copy_from_slice(&(*n as u64).to_le_bytes());
                        sink.write_bytes(&hdr24)?;
                        let mut cs = 0usize;
                        obj_buf.clear();
                        obj_buf.reserve(payload_bytes);
                        for &r in elems {
                            let w = match r {
                                RefVal::Ext(w) => w,
                                RefVal::Scalar(v) => (v << 1) | 1,
                                RefVal::Obj(tid) => {
                                    if is_shared_or_hot[tid as usize] {
                                        cs += 1;
                                    }
                                    obj_addrs[tid as usize]
                                }
                            };
                            obj_buf.extend_from_slice(&w.to_le_bytes());
                        }
                        sink.write_bytes(&obj_buf)?;

                        let sctx = shared_ctx_obj(TAG_ARRAY, 0, cs, prev_shared_hist);
                        let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(sctx))?;
                        prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                        is_shared_or_hot.push(is_sh || is_hot[cur_id as usize]);
                        if is_sh {
                            sid_to_obj.push(cur_id);
                        }
                        last_finished_id = Some(cur_id);
                        cur_id += 1;
                        emitted_in_seg += 1;
                        ref_pool.truncate(rs);
                        frames.pop();
                    }
                }
            }

            if emitted_in_seg != cnt || sink.len() != exp_len {
                return Err(Error::CorruptData(
                    "preorder decoded segment count/length mismatch",
                ));
            }
        } else {
            // Post-Order S13 fallback decode.
            let mut stack: Vec<u32> = Vec::with_capacity(4096);
            let mut refs_buf = Vec::with_capacity(16);
            let mut arr_buf: Vec<u8> = Vec::new();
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
                let mut child_shared = 0usize;
                let mut tag_ctx = code;
                let mut nobj_ctx = 0u8;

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
                    tag_ctx = tag;
                    nobj_ctx = nobj;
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
                    if is_app {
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
                        let arg_head_opt = if is_top[1] {
                            match refs_buf[1] {
                                RefVal::Obj(aid) => Some(spine_head[aid as usize]),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if !is_top[0] {
                            let fk = fn_pred_key_postorder(arg_head_opt, prev_fn_id);
                            refs_buf[0] = dec_ref_s13(
                                cur_id,
                                &sid_to_obj,
                                &ext_ptrs,
                                &hot_ids,
                                t0_len,
                                streams[STREAM_PTRS_BASE + 1],
                                &mut pp[1],
                                tail_fn_s,
                                &mut tail_p[0],
                                ext_s,
                                &mut px,
                                &mut mrus[1],
                                Some((&mut sp_fn, Some(fk))),
                            )?;
                        }
                        let (sp_key, new_head, new_depth) = match refs_buf[0] {
                            RefVal::Obj(fid) => {
                                prev_fn_id = fid;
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
                            refs_buf[1] = dec_ref_s13(
                                cur_id,
                                &sid_to_obj,
                                &ext_ptrs,
                                &hot_ids,
                                t0_len,
                                streams[STREAM_PTRS_BASE + 2],
                                &mut pp[2],
                                tail_arg_s,
                                &mut tail_p[1],
                                ext_s,
                                &mut px,
                                &mut mrus[2],
                                Some((&mut sp_arg, sp_key)),
                            )?;
                        }
                        spine_head.push(new_head);
                        spine_depth.push(new_depth);
                    } else {
                        spine_head.push(cur_id);
                        spine_depth.push(0);
                        for i in (0..nobj as usize).rev() {
                            if is_top[i] {
                                let tid = stack
                                    .pop()
                                    .ok_or(Error::CorruptData("DFS stack underflow"))?;
                                refs_buf[i] = RefVal::Obj(tid);
                            } else {
                                let role = ptr_role(tag, nobj, sc_len, i);
                                let (ts, tp_idx) = match role {
                                    1 => (tail_fn_s, 0),
                                    2 => (tail_arg_s, 1),
                                    _ => (tail_oth_s, 2),
                                };
                                refs_buf[i] = dec_ref_s13(
                                    cur_id,
                                    &sid_to_obj,
                                    &ext_ptrs,
                                    &hot_ids,
                                    t0_len,
                                    streams[STREAM_PTRS_BASE + role],
                                    &mut pp[role],
                                    ts,
                                    &mut tail_p[tp_idx],
                                    ext_s,
                                    &mut px,
                                    &mut mrus[role],
                                    None,
                                )?;
                            }
                        }
                    }

                    for &r in &refs_buf {
                        let w = match r {
                            RefVal::Ext(w) => w,
                            RefVal::Scalar(v) => (v << 1) | 1,
                            RefVal::Obj(tid) => {
                                if is_shared_or_hot[tid as usize] {
                                    child_shared += 1;
                                }
                                obj_addrs[tid as usize]
                            }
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
                            let (kf, pred) = cands[ci];
                            obj_buf.extend_from_slice(&pred.to_le_bytes());
                            if sc_len == 16 {
                                obj_buf.push(take_u8(eb_s, &mut ep, "extra_byte")?);
                                obj_buf.extend_from_slice(&[0u8; 7]);
                            }
                            sem.flags[cur_id as usize] |= kf;
                            sem.val[cur_id as usize] = pred;
                            handled = true;
                        }
                    }
                    if !handled && sc_len > 0 {
                        let sl = sc_len as usize;
                        if sc_len == 8 {
                            obj_buf.extend_from_slice(take_slice(s8_s, &mut s8p, 8, "scalars_8")?);
                        } else {
                            obj_buf.extend_from_slice(take_slice(
                                so_s,
                                &mut sop,
                                sl,
                                "scalars_other",
                            )?);
                        }
                    }
                    let pad_len = (8 - (raw_len & 7)) & 7;
                    if pad_len > 0 {
                        if is_exc {
                            obj_buf.extend_from_slice(take_slice(
                                ex_s, &mut exp, pad_len, "exc.pad",
                            )?);
                        } else {
                            obj_buf.extend_from_slice(&[0u8; 7][..pad_len]);
                        }
                    }
                    sink.write_bytes(&obj_buf)?;
                    sem.record_aux_ctor(cur_id as usize, tag, nobj, sc_len, &refs_buf);
                } else {
                    spine_head.push(cur_id);
                    spine_depth.push(0);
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
                            hdr24[..8].copy_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.arr_hdr",
                            )?);
                        } else {
                            hdr24[..8].copy_from_slice(&[0, 0, 0, 0, 1, 0, 0, TAG_ARRAY]);
                        }
                        hdr24[8..16].copy_from_slice(&(n as u64).to_le_bytes());
                        hdr24[16..24].copy_from_slice(&(n as u64).to_le_bytes());
                        sink.write_bytes(&hdr24)?;

                        arr_buf.resize(payload_bytes, 0);
                        for i in (0..n).rev() {
                            let is_t = br_top.next("top_bits(arr)")?;
                            let r = if is_t {
                                RefVal::Obj(
                                    stack
                                        .pop()
                                        .ok_or(Error::CorruptData("DFS stack underflow(arr)"))?,
                                )
                            } else {
                                dec_ref_s13(
                                    cur_id,
                                    &sid_to_obj,
                                    &ext_ptrs,
                                    &hot_ids,
                                    t0_len,
                                    streams[STREAM_PTRS_BASE + 8],
                                    &mut pp[8],
                                    tail_oth_s,
                                    &mut tail_p[2],
                                    ext_s,
                                    &mut px,
                                    &mut mrus[8],
                                    None,
                                )?
                            };
                            let w = match r {
                                RefVal::Ext(w) => w,
                                RefVal::Scalar(v) => (v << 1) | 1,
                                RefVal::Obj(tid) => {
                                    if is_shared_or_hot[tid as usize] {
                                        child_shared += 1;
                                    }
                                    obj_addrs[tid as usize]
                                }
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
                        let aligned =
                            align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                        if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                            return Err(Error::CorruptData("sarr exceeds segment length"));
                        }
                        let data = take_slice(sa_s, &mut sap, bl, "sarr.data")?;
                        let mut hdr24 = [0u8; 24];
                        if is_exc {
                            hdr24[..8].copy_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.sarr_hdr",
                            )?);
                        } else {
                            hdr24[..8].copy_from_slice(&[
                                0,
                                0,
                                0,
                                0,
                                1,
                                0,
                                elem_sz,
                                TAG_SCALAR_ARRAY,
                            ]);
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
                        let aligned =
                            align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                        if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                            return Err(Error::CorruptData("string exceeds segment length"));
                        }
                        let s = take_slice(sb_s, &mut sbp, slen, "str_bytes")?;
                        let mut hdr32 = [0u8; 32];
                        let nul: u8;
                        if is_exc {
                            hdr32[..8].copy_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.str_hdr",
                            )?);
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
                        let aligned =
                            align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
                        if at.checked_add(aligned).is_none_or(|e| e > exp_len) {
                            return Err(Error::CorruptData("mpz exceeds segment length"));
                        }
                        let mut hdr24 = [0u8; 24];
                        if is_exc {
                            hdr24[..8].copy_from_slice(take_slice(
                                ex_s,
                                &mut exp,
                                8,
                                "exc.mpz_hdr",
                            )?);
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
                            let (lo8, high_all_zero) = md.decode_limbs_streaming(
                                mz_s,
                                &mut mzp,
                                bl,
                                |chunk| match chunk {
                                    LimbsChunk::Bytes(b) => sink.write_bytes(b),
                                    LimbsChunk::Zeros(nz) => sink.write_zeros(nz),
                                },
                            )?;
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
                        if code < 244 {
                            return Err(Error::CorruptData("reserved token code"));
                        }
                        let sz = usize::try_from(get_uleb(oo_s, &mut oop)?)
                            .map_err(|_| Error::CorruptData("other_obj len overflow"))?;
                        raw_len = sz;
                        let aligned =
                            align8(raw_len).ok_or(Error::CorruptData("align overflow"))?;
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

                let sctx = shared_ctx_obj(tag_ctx, nobj_ctx, child_shared, prev_shared_hist);
                let is_sh = rc_shared.decode_bit(bm_shared.prob_mut(sctx))?;
                prev_shared_hist = (prev_shared_hist << 1) | (is_sh as u32);
                is_shared_or_hot.push(is_sh || is_hot[cur_id as usize]);
                if is_sh {
                    sid_to_obj.push(cur_id);
                }
                stack.push(cur_id);
                cur_id += 1;
            }
            if sink.len() != exp_len {
                return Err(Error::CorruptData("decoded segment shorter than expected"));
            }
        }
    }

    // Verify every stream was completely consumed.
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
    if tail_p[0] != tail_fn_s.len()
        || tail_p[1] != tail_arg_s.len()
        || tail_p[2] != tail_oth_s.len()
    {
        return Err(Error::CorruptData("unconsumed bytes in pointer tail stream"));
    }
    br_pred.finish("trailing bits in pred_flags")?;
    br_top.finish("trailing bits in top_bits")?;
    rc_shared.finish("trailing bytes in shared_bits")?;
    if has_exceptions {
        br_exc.finish("trailing bits in exc_bits")?;
    }

    Ok(())
}
