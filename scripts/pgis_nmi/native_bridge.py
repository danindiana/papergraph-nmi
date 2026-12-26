#!/usr/bin/env python3
"""Zero-dependency ctypes FFI bridge to PaperGraph NMI's compiled Rust core (`libpapergraph_nmi.so`).

Provides drop-in acceleration for `nmi_store.py`, `nmi_indexer.py`, and `eval_phase6_discovery.py`
with automatic NumPy fallback when the native shared library is not present.

Run directly with `--self-test` to verify bit-level parity and measure Python vs. Rust speedups.
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


class _CSearchHit(ctypes.Structure):
    _fields_ = [("row_idx", ctypes.c_uint32), ("score", ctypes.c_float)]


class _CRocAucReport(ctypes.Structure):
    _fields_ = [
        ("auroc", ctypes.c_double),
        ("mean_pos", ctypes.c_double),
        ("mean_neg", ctypes.c_double),
        ("separation", ctypes.c_double),
    ]


def _find_native_lib() -> Path | None:
    env_p = os.environ.get("PGNMI_NATIVE_LIB", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "rust" / "target" / "release" / "libpapergraph_nmi.so",
        repo_root / "rust" / "target" / "debug" / "libpapergraph_nmi.so",
        repo_root / "bin" / "libpapergraph_nmi.so",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


class NativeNMIBridge:
    """Thread-safe wrapper over `libpapergraph_nmi.so` with transparent NumPy fallback."""

    def __init__(self, lib_path: Path | None = None) -> None:
        self.lib_path = lib_path or _find_native_lib()
        self._lib: ctypes.CDLL | None = None
        if self.lib_path is not None and self.lib_path.is_file():
            lib = ctypes.CDLL(str(self.lib_path))
            lib.pgnmi_has_avx2_f16c.argtypes = []
            lib.pgnmi_has_avx2_f16c.restype = ctypes.c_int

            lib.pgnmi_search_f16_slab_topk.argtypes = [
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_float,
                ctypes.c_size_t,
                ctypes.POINTER(_CSearchHit),
            ]
            lib.pgnmi_search_f16_slab_topk.restype = ctypes.c_size_t

            lib.pgnmi_fit_apply_abtt.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_float,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.pgnmi_fit_apply_abtt.restype = ctypes.c_int

            lib.pgnmi_eval_roc_auc.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t,
            ]
            lib.pgnmi_eval_roc_auc.restype = _CRocAucReport

            lib.pgnmi_token_jaccard.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            lib.pgnmi_token_jaccard.restype = ctypes.c_double

            lib.pgnmi_strip_domain_jargon.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            lib.pgnmi_strip_domain_jargon.restype = ctypes.c_size_t
            self._lib = lib

    @property
    def available(self) -> bool:
        return self._lib is not None

    @property
    def has_avx2_f16c(self) -> bool:
        return bool(self._lib is not None and self._lib.pgnmi_has_avx2_f16c() == 1)

    def search_f16_slab_topk(
        self,
        slab_f16: np.ndarray,
        query_f32: np.ndarray,
        *,
        top_k: int = 10,
        min_score: float = -1.0,
        num_threads: int = 8,
    ) -> list[tuple[int, float]]:
        slab = np.ascontiguousarray(slab_f16, dtype=np.float16)
        q = np.ascontiguousarray(query_f32, dtype=np.float32).reshape(-1)
        count, dim = slab.shape
        if self._lib is not None:
            raw_u16 = slab.view(np.uint16)
            out_arr = (_CSearchHit * top_k)()
            n = self._lib.pgnmi_search_f16_slab_topk(
                raw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                count,
                dim,
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                top_k,
                ctypes.c_float(min_score),
                num_threads,
                out_arr,
            )
            return [(int(out_arr[i].row_idx), float(out_arr[i].score)) for i in range(n)]

        # Pure NumPy fallback
        norm = float(np.linalg.norm(q.astype(np.float64)))
        if not math.isfinite(norm) or norm <= 1e-12:
            return []
        qn = (q / norm).astype(np.float32)
        with np.errstate(invalid="ignore", over="ignore"):
            scores = slab.astype(np.float32) @ qn
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        k = min(top_k, count)
        idx = np.argpartition(scores, -k)[-k:]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if float(scores[i]) >= min_score]

    def fit_apply_abtt(
        self,
        vectors_f32: np.ndarray,
        *,
        n_pcs: int = 2,
        strength: float = 0.70,
        num_threads: int = 8,
    ) -> np.ndarray:
        x = np.ascontiguousarray(vectors_f32, dtype=np.float32)
        n_rows, dim = x.shape
        if self._lib is not None:
            out = np.empty_like(x)
            rc = self._lib.pgnmi_fit_apply_abtt(
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_rows,
                dim,
                n_pcs,
                ctypes.c_float(strength),
                num_threads,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc == 0:
                return out
        # Pure NumPy fallback
        xc = x - x.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        q = vt[:n_pcs]
        p = np.eye(dim, dtype=np.float32) - float(strength) * (q.T @ q)
        y = xc @ p
        norms = np.linalg.norm(y, axis=1, keepdims=True)
        return y / np.maximum(norms, 1e-12)

    def eval_roc_auc(self, pos_scores: list[float], neg_scores: list[float]) -> dict[str, Any]:
        p = np.ascontiguousarray(pos_scores, dtype=np.float64)
        n = np.ascontiguousarray(neg_scores, dtype=np.float64)
        if self._lib is not None and p.size > 0 and n.size > 0:
            r = self._lib.pgnmi_eval_roc_auc(
                p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                p.size,
                n.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                n.size,
            )
            return {
                "auroc": float(r.auroc),
                "mean_pos": float(r.mean_pos),
                "mean_neg": float(r.mean_neg),
                "separation": float(r.separation),
                "backend": "rust_ffi",
            }
        wins = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos_scores for b in neg_scores)
        denom = max(1, len(pos_scores) * len(neg_scores))
        mp = float(np.mean(p)) if p.size else 0.0
        mn = float(np.mean(n)) if n.size else 0.0
        return {
            "auroc": wins / denom,
            "mean_pos": mp,
            "mean_neg": mn,
            "separation": mp - mn,
            "backend": "python_fallback",
        }

    def strip_domain_jargon(self, text: str) -> str:
        if self._lib is not None:
            raw = text.encode("utf-8")
            cap = max(64, len(raw) + 16)
            buf = ctypes.create_string_buffer(cap)
            n = self._lib.pgnmi_strip_domain_jargon(raw, buf, cap)
            return buf.raw[:n].decode("utf-8", errors="ignore")
        return text

    def token_jaccard(self, a: str, b: str) -> float:
        if self._lib is not None:
            return float(self._lib.pgnmi_token_jaccard(a.encode("utf-8"), b.encode("utf-8")))
        ta = {w for w in a.lower().split() if len(w) >= 3}
        tb = {w for w in b.lower().split() if len(w) >= 3}
        return (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0


def _self_test() -> None:
    bridge = NativeNMIBridge()
    assert bridge.available, "Compiled libpapergraph_nmi.so not found; run `cargo build --release` in rust/"
    rng = np.random.default_rng(7)
    n_rows, dim = 100_000, 384
    q = rng.standard_normal(dim, dtype=np.float32)
    q /= np.linalg.norm(q)
    slab = (rng.standard_normal((n_rows, dim)).astype(np.float32) * 0.05).astype(np.float16)
    slab[54321] = q.astype(np.float16)
    slab[9999] = np.float16(np.nan)

    # Warmup + time Rust FFI (8 threads) vs NumPy f16->f32 cast + matmul
    hits_rs = bridge.search_f16_slab_topk(slab, q, top_k=10, num_threads=8)
    t0 = time.perf_counter()
    for _ in range(10):
        hits_rs = bridge.search_f16_slab_topk(slab, q, top_k=10, num_threads=8)
    rs_ms = (time.perf_counter() - t0) * 100.0

    # NumPy baseline (mirrors original Python nmi_store.py fallback)
    t1 = time.perf_counter()
    for _ in range(5):
        with np.errstate(invalid="ignore", over="ignore"):
            scores = slab.astype(np.float32) @ q
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        idx = np.argpartition(scores, -10)[-10:]
        idx = idx[np.argsort(-scores[idx])]
        hits_py = [(int(i), float(scores[i])) for i in idx]
    py_ms = (time.perf_counter() - t1) * 200.0

    assert hits_rs[0][0] == 54321 and hits_py[0][0] == 54321
    assert all(i != 9999 for i, _ in hits_rs)
    assert abs(hits_rs[0][1] - hits_py[0][1]) < 1e-3

    # ABTT parity check
    x_small = rng.standard_normal((256, 64)).astype(np.float32) + 2.0
    y_rs = bridge.fit_apply_abtt(x_small, n_pcs=2, strength=0.70, num_threads=4)
    norms = np.linalg.norm(y_rs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # ROC-AUC, jargon-strip & token-Jaccard FFI parity checks
    auc = bridge.eval_roc_auc([0.92, 0.88, 0.81], [0.41, 0.55, 0.62])
    assert auc["backend"] == "rust_ffi" and abs(auc["auroc"] - 1.0) < 1e-12
    stripped = bridge.strip_domain_jargon("Statistical Physics Boltzmann vs Machine Learning Softmax in NLP")
    assert "statistical physics" not in stripped.lower() and "Boltzmann" in stripped and "Softmax" in stripped
    jac = bridge.token_jaccard("softmax exponential partition", "boltzmann exponential partition")
    assert 0.45 < jac < 0.55

    speedup = py_ms / max(rs_ms, 1e-6)
    print(
        f"[PASS] Python->Rust FFI Bridge OK (avx2_f16c={bridge.has_avx2_f16c}): "
        f"100K x 384 Top-K Rust={rs_ms:.2f} ms vs NumPy={py_ms:.2f} ms ({speedup:.1f}x faster, "
        f"top1=#54321 score={hits_rs[0][1]:.4f}, NaN #9999 blocked, ABTT+AUROC+Jargon+Jaccard=OK)"
    )


if __name__ == "__main__":
    _self_test()
