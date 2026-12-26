//! C-ABI shared library exports (`libpapergraph_nmi.so`) for zero-overhead Python `ctypes`
//! and C/C++ integration without PyO3/NumPy ABI coupling.

use crate::abtt::{apply_abtt_l2norm, fit_abtt};
use crate::f16_simd::{dot_f16_f32, has_avx2_f16c_fma};
use crate::fusion::eval_roc_auc;
use crate::graph::token_jaccard;
use crate::indexer::strip_domain_jargon_full;
use crate::store::search_f16_slice_topk;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CSearchHit {
    pub row_idx: u32,
    pub score: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CRocAucReport {
    pub auroc: f64,
    pub mean_pos: f64,
    pub mean_neg: f64,
    pub separation: f64,
}

#[no_mangle]
pub extern "C" fn pgnmi_has_avx2_f16c() -> i32 {
    if has_avx2_f16c_fma() { 1 } else { 0 }
}

/// Compute cosine dot product between a float16 row and float32 query via AVX2/F16C.
///
/// # Safety
/// `row_f16` and `query_f32` must point to at least `dim` readable elements.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_dot_f16_f32(
    row_f16: *const u16,
    query_f32: *const f32,
    dim: usize,
) -> f32 {
    if row_f16.is_null() || query_f32.is_null() || dim == 0 {
        return f32::NEG_INFINITY;
    }
    let r = slice::from_raw_parts(row_f16, dim);
    let q = slice::from_raw_parts(query_f32, dim);
    dot_f16_f32(r, q)
}

/// Parallel AVX2/F16C Top-K exact cosine search over an in-memory or mmap'd float16 slab.
/// Writes up to `top_k` results into `out_hits` and returns the number of hits written.
///
/// # Safety
/// Caller must ensure `slab_f16` has `count * dim` elements, `query_f32` has `dim` elements,
/// and `out_hits` has space for at least `top_k` `CSearchHit` structs.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_search_f16_slab_topk(
    slab_f16: *const u16,
    count: usize,
    dim: usize,
    query_f32: *const f32,
    top_k: usize,
    min_score: f32,
    num_threads: usize,
    out_hits: *mut CSearchHit,
) -> usize {
    if slab_f16.is_null() || query_f32.is_null() || out_hits.is_null() || count == 0 || dim == 0 || top_k == 0 {
        return 0;
    }
    let total_elems = match count.checked_mul(dim) {
        Some(v) => v,
        None => return 0,
    };
    let slab = slice::from_raw_parts(slab_f16, total_elems);
    let query = slice::from_raw_parts(query_f32, dim);
    let hits = search_f16_slice_topk(slab, count, dim, query, top_k, min_score, num_threads);
    let n_write = hits.len().min(top_k);
    let out = slice::from_raw_parts_mut(out_hits, n_write);
    for (dst, src) in out.iter_mut().zip(hits.iter().take(n_write)) {
        dst.row_idx = src.row_idx;
        dst.score = src.score;
    }
    n_write
}

/// Fit ABTT (mean + top-`n_pcs` PCs) and project + L2-normalize `X [n_rows, dim]` into `out_f32`.
/// Returns 0 on success, non-zero on invalid arguments.
///
/// # Safety
/// `x_f32` and `out_f32` must point to at least `n_rows * dim` floats.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_fit_apply_abtt(
    x_f32: *const f32,
    n_rows: usize,
    dim: usize,
    n_pcs: usize,
    strength: f32,
    num_threads: usize,
    out_f32: *mut f32,
) -> i32 {
    if x_f32.is_null() || out_f32.is_null() || n_rows == 0 || dim == 0 {
        return -1;
    }
    let total = match n_rows.checked_mul(dim) {
        Some(v) => v,
        None => return -2,
    };
    let x = slice::from_raw_parts(x_f32, total);
    let model = fit_abtt(x, n_rows, dim, n_pcs, strength, 24);
    let projected = apply_abtt_l2norm(x, n_rows, &model, num_threads);
    let out = slice::from_raw_parts_mut(out_f32, total);
    out.copy_from_slice(&projected);
    0
}

/// Exact Mann-Whitney U ROC-AUC + pos/neg separation over `f64` score arrays.
///
/// # Safety
/// `pos_ptr` and `neg_ptr` must be valid for `n_pos` and `n_neg` elements respectively.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_eval_roc_auc(
    pos_ptr: *const f64,
    n_pos: usize,
    neg_ptr: *const f64,
    n_neg: usize,
) -> CRocAucReport {
    if pos_ptr.is_null() || neg_ptr.is_null() || n_pos == 0 || n_neg == 0 {
        return CRocAucReport {
            auroc: 0.0,
            mean_pos: 0.0,
            mean_neg: 0.0,
            separation: 0.0,
        };
    }
    let pos = slice::from_raw_parts(pos_ptr, n_pos);
    let neg = slice::from_raw_parts(neg_ptr, n_neg);
    let r = eval_roc_auc(pos, neg);
    CRocAucReport {
        auroc: r.auroc,
        mean_pos: r.mean_pos,
        mean_neg: r.mean_neg,
        separation: r.separation,
    }
}

/// Compute token Jaccard similarity between two NUL-terminated UTF-8 strings.
///
/// # Safety
/// `a` and `b` must be valid NUL-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_token_jaccard(a: *const c_char, b: *const c_char) -> f64 {
    if a.is_null() || b.is_null() {
        return 0.0;
    }
    let sa = CStr::from_ptr(a).to_string_lossy();
    let sb = CStr::from_ptr(b).to_string_lossy();
    token_jaccard(&sa, &sb)
}

/// Strip scientific discipline jargon from `input` into caller-supplied `out_buf` (NUL-terminated).
/// Returns byte length written (excluding NUL), or 0 on null/empty input.
///
/// # Safety
/// `input` must be NUL-terminated and `out_buf` must be writable for `out_cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgnmi_strip_domain_jargon(
    input: *const c_char,
    out_buf: *mut c_char,
    out_cap: usize,
) -> usize {
    if input.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    let s = CStr::from_ptr(input).to_string_lossy();
    let cleaned = strip_domain_jargon_full(&s);
    let bytes = cleaned.as_bytes();
    let mut n = bytes.len().min(out_cap - 1);
    while n > 0 && !cleaned.is_char_boundary(n) {
        n -= 1;
    }
    let dst = slice::from_raw_parts_mut(out_buf as *mut u8, out_cap);
    dst[..n].copy_from_slice(&bytes[..n]);
    dst[n] = 0;
    n
}
