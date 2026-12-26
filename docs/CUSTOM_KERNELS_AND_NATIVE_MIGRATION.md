# Custom Grayskull RISC-V Tensix Kernels & Native Rust / C++20 Migration Guide

This document details the **v2.0.0** architectural upgrade migrating performance-critical vector storage, isotropic projection, discovery ranking, and operational monitoring from Python into **bare-metal Tenstorrent Grayskull RISC-V Tensix kernels**, **zero-dependency Rust**, and **C++20 AVX2/F16C/FMA**.

---

## 1. Custom Tenstorrent Grayskull RISC-V Tensix Kernels (`kernels/`)

In `v1.0.0`, the coprocessor ran BERT inference via high-level `ttnn::` ops while ABTT corpus mean-centering (`X - μ`), orthogonal projection (`@ P_nmi`), L2 unit-normalization, and cosine threshold filtering required separate kernel launches and host FP32 round-trips.

In `v2.0.0`, we introduce four custom `tt-metal v0.55.0` Grayskull kernels plus a full C++20 multicore host program factory (`include/gs_custom_kernels.hpp`):

| Kernel File | RISC-V Core | Circular Buffers | Operation |
|---|---|---|---|
| `kernels/dataflow/reader_abtt_l2norm.cpp` | **NCRISC** (NoC0) | `CB0` (`X`), `CB1` (`μ`), `CB2` (`P_nmi`) | Streams `32×32` BF16 embedding tiles via `InterleavedAddrGenFast<true>`; caches `μ` persistently in L1 across all `Mt` row blocks. |
| `kernels/compute/abtt_fused_l2norm_compute.cpp` | **TRISC0/1/2** (FPU+SFPU) | `CB24` (`X_c`), `CB25` (`Y`), `CB26` (`Y²`), `CB27` (`inv_norm`), `CB16` (`Out`) | 5-stage L1-resident pipeline: `sub_tiles` → HiFi2 `matmul_tiles` → `mul_tiles` + `reduce_tile<SUM, REDUCE_ROW>` → SFPU `add_unary_tile(eps)` + `sqrt_tile` + `recip_tile` → `mul_tiles_bcast<COL>`. |
| `kernels/dataflow/writer_abtt_l2norm.cpp` | **BRISC** (NoC1) | `CB16` → DRAM | Streams unit-normalized isotropic BF16 tiles back to interleaved DRAM with `noc_async_writes_flushed()` pipelining. |
| `kernels/compute/cosine_topk_score_compute.cpp` | **TRISC0/1/2** (FPU+SFPU) | `CB0` (`Q`), `CB1` (`K^T`), `CB16` (`S`) | Fuses all-pairs cosine GEMM `Q @ K^T` with in-register SFPU `ReLU(S - τ)` floor clamping to zero out sub-threshold non-analogies before DRAM writeback. |

### Verified Numerical Parity (`make kernels-bench` & `make kernels-bench-tt`)
- **ABTT + L2-Norm Kernel (`512 × 384` BF16 tile verifier vs. FP64):** `mean_cos = 0.99999`, `min_cos = 0.99999`, `max_norm_err = 0.00360`.
- **Cosine + SFPU Threshold Kernel (`64 × 64 × 384`, `τ = 0.25`):** `max_abs_err = 0.00000`.
- **Grid Partitioning:** Verified exact distribution across Dual Grayskull `e150` (`12×9 = 108` cores) and `e75` (`11×8 = 88` cores) for the `10,750`-card (`336` tile-row) `nmi_analogies` slab.
- **Sanitizers & ABI:** Passed `-fsanitize=address,undefined` (`0` errors) and linked cleanly against live `tt-metal v0.55.0` (`libtt_metal.so`, `_ttnn.so`, `libdevice.so`).

---

## 2. Python → Rust & C++20 Migration Map

| Legacy Python Module | Migrated Native Target | Key Capabilities Migrated | Measured Gain (spinoza Ryzen 7 7700) |
|---|---|---|---|
| `scripts/pgis_nmi/nmi_store.py` | `rust/crates/papergraph-nmi-core/src/{f16_simd,store}.rs` + `include/gs_abtt_simd.hpp` | Runtime AVX2+F16C+FMA `f16` dot products, multi-threaded Top-K search, non-symlink 4 GiB slab checks, atomic write-fsync-rename, NaN/Inf poison sanitization | **`32.2×` native Rust** (`2.24 ms`, `34.30 GB/s`) / **`30.1×` via Python FFI** (`2.40 ms`) vs **`72.16 ms` NumPy** on `100K × 384`; eliminates 153 MB temp FP32 copy |
| `scripts/pgis_nmi/nmi_indexer.py` | `rust/crates/papergraph-nmi-core/src/abtt.rs` + `kernels/compute/abtt_fused_l2norm_compute.cpp` | Corpus mean, deflated power-iteration top-`k` PCA, `P_nmi = I - α Q Q^T`, multi-threaded projection + L2-norm, domain-jargon stripping | `4,096 × 384` ABTT fit in `46.16 ms`, parallel projection + L2-norm in `46.67 ms` |
| `scripts/pgis_nmi/neural_tools.py` | `rust/crates/papergraph-nmi-core/src/fusion.rs` + `include/gs_abtt_simd.hpp` | Exact Reciprocal Rank Fusion (RRF), `0.60 NMI + 0.40 Mech + 0.10 Jaccard` hybrid similarity, target-discipline diversity selection | Deterministic tie-breaking, zero GIL contention |
| `scripts/eval_phase6_discovery.py` | `fusion.rs` (`eval_roc_auc`) + `pgnmi eval-auc` | Exact Mann-Whitney U ROC-AUC and positive-vs-negative cosine separation | Native C-ABI & CLI verification |
| `scripts/pgis_nmi/nmi_coprocessor.py` | `rust/crates/papergraph-nmi-core/src/coprocessor.rs` + `pgnmi health/telemetry` | Zero-dependency HTTP/1.1 client, RFC 4648 Base64 wire codec, Bearer auth, mutex backoff circuit breaker | Verified live against `http://127.0.0.1:8889/health` (`HTTP 200`) |
| `scripts/pgis_nmi/nmi_sync_watchdog.py` | `rust/crates/papergraph-nmi-core/src/watchdog.rs` + `pgnmi watchdog-eval` | PCIe AER > 0 critical fault gate, `75°C`/`85°C` thermal alerts, missing-space & drift thresholds | `492 KB` standalone binary (zero Python runtime startup tax) |

---

## 3. Zero-Overhead Python → Rust C-ABI Bridge (`scripts/pgis_nmi/native_bridge.py`)

Rather than coupling to specific CPython/NumPy ABI versions, `papergraph-nmi-core` compiles to a standard C-ABI shared library (`rust/target/release/libpapergraph_nmi.so`, `387 KB`, zero external crates) exporting:
- `pgnmi_has_avx2_f16c()`
- `pgnmi_dot_f16_f32(row_f16, query_f32, dim)`
- `pgnmi_search_f16_slab_topk(slab_f16, count, dim, query_f32, top_k, min_score, num_threads, out_hits)`
- `pgnmi_fit_apply_abtt(x_f32, n_rows, dim, n_pcs, strength, num_threads, out_f32)`
- `pgnmi_eval_roc_auc(pos_ptr, n_pos, neg_ptr, n_neg)`

```python
from scripts.pgis_nmi.native_bridge import NativeNMIBridge

bridge = NativeNMIBridge()  # Auto-discovers libpapergraph_nmi.so, falls back to NumPy if absent
hits = bridge.search_f16_slab_topk(slab_f16, query_f32, top_k=10, num_threads=8)
```
