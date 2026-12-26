<div align="center">

<img src="assets/logo.png" alt="PaperGraph NMI Logo" width="168" />

# PaperGraph Neural Mechanism Index (NMI)

### Dual Tenstorrent Grayskull (`e150 + e75`) Neural Coprocessor, Custom RISC-V Tensix Kernels & Zero-Dependency Rust/C++20 SIMD Vector Engine

[![Release](https://img.shields.io/github/v/release/danindiana/papergraph-nmi?style=for-the-badge&color=7c3aed&logo=github)](https://github.com/danindiana/papergraph-nmi/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/danindiana/papergraph-nmi/ci.yml?branch=main&style=for-the-badge&logo=githubactions&label=CI)](https://github.com/danindiana/papergraph-nmi/actions)
[![Pages](https://img.shields.io/badge/Showcase-GitHub%20Pages-00b4d8?style=for-the-badge&logo=githubpages)](https://danindiana.github.io/papergraph-nmi/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge)](LICENSE)
[![Tenstorrent](https://img.shields.io/badge/Tenstorrent-Grayskull%20e150%20%2B%20e75%20%7C%20tt--metal%20v0.55.0-6d28d9?style=for-the-badge)](docs/papergraph-nmi_spinoza_1797985506_architecture.md)

[![Rust](https://img.shields.io/badge/Rust-1.87%2B%20%7C%200%20Deps%20%7C%20AVX2%2FF16C-f97316?style=flat-square&logo=rust)](rust/)
[![C++20](https://img.shields.io/badge/C%2B%2B20-clang--17%20%7C%20Tensix%20RISC--V-0284c7?style=flat-square&logo=cplusplus)](kernels/)
[![Throughput](https://img.shields.io/badge/Dual%20Grayskull-4%2C130%20pass%2Fs%20%7C%2023.1%20mJ%2Femb-00b4d8?style=flat-square)](docs/papergraph-nmi_spinoza_1797985506_phase1_benchmarks.md)
[![NMI AUROC](https://img.shields.io/badge/NMI%20Discovery%20AUROC-0.9147%20(ABTT)-10b981?style=flat-square)](docs/papergraph-nmi_spinoza_1797985506_model_pareto.md)
[![Vectors](https://img.shields.io/badge/Indexed%20Vectors-439%2C667%20%7C%207%20Spaces-8b5cf6?style=flat-square)](#the-7-persistent-semantic-spaces)
[![MCP Tools](https://img.shields.io/badge/PGIS%20MCP-25%20Live%20Tools-ec4899?style=flat-square)](#pgis-mcp-integration-25-live-tools)
[![PCIe AER](https://img.shields.io/badge/PCIe%20AER%20Errors-0-22c55e?style=flat-square)](docs/papergraph-nmi_spinoza_1797985506_adversarial_audit.md)

<p>
  <a href="#highlights">Highlights</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#custom-tenstorrent-grayskull-risc-v-tensix-kernels">Custom Kernels</a> •
  <a href="#python--rust--c20-native-migration">Rust &amp; C++20 Migration</a> •
  <a href="#encoder-pareto--precision-ablation">Benchmarks</a> •
  <a href="#the-7-persistent-semantic-spaces">7-Space NMI</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#documentation--dossiers">Docs</a>
</p>

</div>

---

## Highlights

**PaperGraph NMI** turns a pair of **Tenstorrent Grayskull** accelerators (`e150` 108-core + `e75` 88-core = **196 Tensix cores**, **196 MiB on-chip L1 SRAM**) into a dedicated, low-energy **Neural Mechanism Index** coprocessor for scientific knowledge-graph discovery across **49,150 papers**, **681,541 Neo4j nodes**, and **13.19M relationships** — while keeping host NVIDIA GPUs (`RTX 5080 + RTX 3080`) **100% free** for LLM ingestion and reasoning.

- **4,037–4,130 pass/s** (`all-MiniLM-L6-v2`, `23.1–25.4 mJ/emb`) and **2,814 pass/s** (`bge-small-en-v1.5`, `38.8 mJ/emb`) on Dual Grayskull `e150 + e75` (`bfp8_hifi2`, `cos = 0.9970–0.9983` vs FP32) — matching/exceeding an **NVIDIA RTX 3080** (`2,784 pass/s`, `88.7 mJ/emb`) at **`2.28×` lower energy** and **`67×` faster** than a 16-core Ryzen 9 5950X CPU.
- **439,667 neural vectors** indexed across **7 persistent float16 mmap semantic spaces** (`622.5 MB`) in **3 min 10 s (`190.46 s`)** using just **`4.81 Wh` (`$0.00058`)** of total card energy (`0` PCIe AER errors).
- **`0.9147` distinct-pair cross-domain AUROC** (`0.9120` in live Phase VI eval) across 46 ground-truth PGIS scientific discovery pairs via **All-but-the-Top (ABTT)** isotropic projection executed directly on Grayskull silicon — vs `0.4693` lexical BM25 and `0.7600–0.8093` raw embeddings (`+3.7×` pos/neg cosine separation).
- **v2.0.0 Custom Bare-Metal Grayskull RISC-V Tensix Kernels (`kernels/`):** Fused NCRISC/TRISC/BRISC `abtt_fused_l2norm_compute.cpp` (mean-centering + HiFi2 ABTT matmul + row squared-norm reduction + SFPU `sqrt`/`recip` + broadcast L2 unit scaling strictly in L1 SRAM, `mean_cos = 0.99999`) and `cosine_topk_score_compute.cpp` (fused `Q @ K^T` + SFPU ReLU floor clamp, `max_abs_err = 0.00000`).
- **v2.0.0 Zero-Dependency Rust Core, CLI & C++20 SIMD Engine (`rust/`, `include/gs_abtt_simd.hpp`):** Migrates hot Python `nmi_store.py`, `nmi_indexer.py`, `neural_tools.py`, `nmi_coprocessor.py`, `nmi_sync_watchdog.py`, and `eval_phase6_discovery.py` routines into native AVX2/F16C/FMA Rust (`2.24 ms/query`, `34.30 GB/s`, **`30.1×–32.2×` faster** than NumPy on `100K × 384` float16 slabs) with a C-ABI `libpapergraph_nmi.so` drop-in Python bridge (`native_bridge.py`) and standalone `492 KB` `pgnmi` CLI.
- **25 Live PGIS MCP Tools** (7 new neural tools integrated into `pgis.service`, `69/69` pytest PASS, `501.2 MiB` live RSS) + native **Rust Ratatui `paper-wizard` Neural NMI TUI tab**.

---

## System Architecture

### 1. Dual Grayskull (`e150 + e75`) Silicon Transformer Pipeline

Passing 4D `[B, 1, S, H]` tensors naively into `ttnn::linear` severely under-utilizes Grayskull's 196 Tensix cores (`257–494 pass/s`). Zero-copy 2D full-grid flattening (`[B, 1, S, H] → [1, 1, B·S, H]`), L1 SRAM residency (`B=32, S=128`), fused QKV/GELU/Residual-LayerNorm ops, and on-device pooling + row-0 slice readback (**`128×` less PCIe traffic**, `6.3 MB → 24 KB` in `0.16 ms`) deliver an **`8.2×–10.9×` speedup** and **`99.9%` linear dual-card scaling**.

<p align="center">
  <img src="diagrams/01_dual_grayskull_silicon_pipeline.png" alt="Dual Grayskull Silicon Transformer Pipeline" width="100%" />
</p>

### 2. Cross-Host Hybrid Neural-Symbolic PGIS MCP Workflow (`worlock ↔ spinoza`)

<p align="center">
  <img src="diagrams/05_hybrid_mcp_retrieval_pipeline.png" alt="Hybrid Neural-Symbolic PGIS MCP Workflow" width="100%" />
</p>

<details>
<summary>View original Graphviz topology diagram (<code>diagrams/papergraph_nmi_architecture.png</code>)</summary>
<p align="center">
  <img src="diagrams/papergraph_nmi_architecture.png" alt="Original PaperGraph NMI Topology" width="95%" />
</p>
</details>

---

## Custom Tenstorrent Grayskull RISC-V Tensix Kernels

In `v2.0.0`, ABTT isotropic projection, L2 unit-normalization, and all-pairs cosine floor filtering move off the host CPU into dedicated bare-metal **Grayskull RISC-V Tensix kernels** (`tt-metal v0.55.0`):

<p align="center">
  <img src="diagrams/02_custom_tensix_abtt_l2norm_kernel.png" alt="Custom Bare-Metal Grayskull RISC-V Tensix Kernel" width="100%" />
</p>

| Kernel Source | RISC-V Core | Circular Buffers | Role & Verified Parity |
|---|---|---|---|
| [`kernels/dataflow/reader_abtt_l2norm.cpp`](kernels/dataflow/reader_abtt_l2norm.cpp) | **NCRISC** (NoC0) | `CB0` (`X`), `CB1` (`μ`), `CB2` (`P_nmi`), `CB3` (`1.0f`) | Async `InterleavedAddrGenFast<true>` tile DMA; caches `μ` and initializes `0x3F80` BF16 reduction scaler tile in L1. |
| [`kernels/compute/abtt_fused_l2norm_compute.cpp`](kernels/compute/abtt_fused_l2norm_compute.cpp) | **TRISC0/1/2** (FPU+SFPU) | `CB24`–`CB27`, `CB16` | 5-stage fused pipeline: `sub_tiles` → HiFi2 `matmul_tiles` → `reduce_tile<SUM, ROW>` → SFPU `sqrt_tile` + `recip_tile` → `mul_tiles_bcast<COL>`. **`mean_cos = 0.99999`**, **`min_cos = 0.99999`**. |
| [`kernels/dataflow/writer_abtt_l2norm.cpp`](kernels/dataflow/writer_abtt_l2norm.cpp) | **BRISC** (NoC1) | `CB16` → DRAM | Pipelined `noc_async_write_tile` + `noc_async_writes_flushed()` unit-vector writer. |
| [`kernels/dataflow/reader_cosine_topk.cpp`](kernels/dataflow/reader_cosine_topk.cpp) | **NCRISC** (NoC0) | `CB0` (`Q`), `CB1` (`K^T`) | Blocked tile streaming for multicore all-pairs NMI cosine similarity (`build_cosine_topk_program`). |
| [`kernels/compute/cosine_topk_score_compute.cpp`](kernels/compute/cosine_topk_score_compute.cpp) | **TRISC0/1/2** (FPU+SFPU) | `CB0` (`Q`), `CB1` (`K^T`), `CB16` | Fused `Q @ K^T` + in-register SFPU `ReLU(S - τ)` floor clamp for sparse analogy mining. **`max_abs_err = 0.00000`**. |
| [`kernels/compute/fused_mean_pool_l2norm_compute.cpp`](kernels/compute/fused_mean_pool_l2norm_compute.cpp) | **TRISC0/1/2** (FPU+SFPU) | `CB0`–`CB2`, `CB24`–`CB26`, `CB16` | Fused masked Mean/CLS pooling + SFPU L2 unit-normalization directly in L1 SRAM. **`min_cos = 0.999995`**, all-zero mask safe. |
| [`include/gs_custom_kernels.hpp`](include/gs_custom_kernels.hpp) | **Host C++20** | Full `e150`/`e75` grids | `tt-metal v0.55.0` `Program`/`CreateKernel`/`CircularBufferConfig` launchers + standalone BF16 tile verifiers (ASan+UBSan clean). |

---

## Python → Rust & C++20 Native Migration

To eliminate Python/NumPy memory spikes (e.g., casting a `100K × 384` `float16` slab to `float32` allocates `153 MB` per query) and cut query latency by **`30×`**, `v2.0.0` migrates the core hot paths into a **zero-dependency Rust workspace** (`rust/`) and a **C++20 AVX2/F16C/FMA header library** (`include/gs_abtt_simd.hpp`):

<p align="center">
  <img src="diagrams/04_polyglot_rust_cpp_migration.png" alt="Polyglot Python to Rust and C++20 Migration Architecture" width="100%" />
</p>

### Migration & Measured Performance Matrix (`spinoza` Ryzen 7 7700)

| Legacy Python Module | Native Replacement | Benchmark Task | Legacy Python | Native Rust / C++20 | Speedup |
|---|---|---|---:|---:|---:|
| `scripts/pgis_nmi/nmi_store.py` | [`rust/.../f16_simd.rs`](rust/crates/papergraph-nmi-core/src/f16_simd.rs), [`store.rs`](rust/crates/papergraph-nmi-core/src/store.rs) | Exact Top-K cosine (`100K × 384` `f16`, NaN-safe) | `72.16 ms` (NumPy) | **`2.24 ms`** (`34.30 GB/s`, 8T Rust) / **`2.40 ms`** (Python→Rust FFI) | **`32.2×`** / **`30.1×`** |
| `scripts/pgis_nmi/nmi_store.py` | [`include/gs_abtt_simd.hpp`](include/gs_abtt_simd.hpp) | Exact Top-K cosine (`100K × 384` `f16`, 1T C++20) | `72.16 ms` (NumPy) | **`2.49 ms`** (`30.86 GB/s`, AVX2+F16C+FMA) | **`29.0×`** |
| `scripts/pgis_nmi/nmi_indexer.py` | [`rust/.../abtt.rs`](rust/crates/papergraph-nmi-core/src/abtt.rs), [`indexer.rs`](rust/crates/papergraph-nmi-core/src/indexer.rs) + [`abtt_fused_l2norm_compute.cpp`](kernels/compute/abtt_fused_l2norm_compute.cpp) | ABTT PCA fit + L2 projection (`4,096 × 384`), 46-phrase jargon strip, UTF-8 section chunker, mechanism cards & delta diff | Python/NumPy | **`46.16 ms` fit / `46.67 ms` proj** (8T Rust) + `pgnmi chunk-md` / `strip-jargon` | Zero-GIL native |
| `scripts/pgis_nmi/neural_tools.py` | [`rust/.../fusion.rs`](rust/crates/papergraph-nmi-core/src/fusion.rs), [`graph.rs`](rust/crates/papergraph-nmi-core/src/graph.rs) + `gs_abtt_simd.hpp` | RRF fusion, hybrid mechanism score, cross-domain diversity, citation-hop novelty & novel `f16` analogy mining | Python dicts | Deterministic compiled Rust + C++20 + C-ABI `pgnmi_token_jaccard` | Zero-GIL native |
| `scripts/eval_phase6_discovery.py` | [`fusion.rs`](rust/crates/papergraph-nmi-core/src/fusion.rs) + `pgnmi eval-auc` | Exact Mann-Whitney U ROC-AUC & separation | Python loop | Native Rust + C-ABI `pgnmi_eval_roc_auc` | Native |
| `scripts/pgis_nmi/nmi_coprocessor.py` | [`rust/.../coprocessor.rs`](rust/crates/papergraph-nmi-core/src/coprocessor.rs) + `pgnmi health` | Auth HTTP/1.1 client, Base64 codec, circuit breaker | `urllib` | Zero-dep `TcpStream` client (`492 KB` binary) | Live `HTTP 200` |
| `scripts/pgis_nmi/nmi_sync_watchdog.py` | [`rust/.../watchdog.rs`](rust/crates/papergraph-nmi-core/src/watchdog.rs) + `pgnmi watchdog-eval` | AER > 0 / Thermal `75°C`/`85°C` / Corpus drift alerts | Python CLI | Native binary (`0` interpreter startup tax) | Instant |

See [`docs/CUSTOM_KERNELS_AND_NATIVE_MIGRATION.md`](docs/CUSTOM_KERNELS_AND_NATIVE_MIGRATION.md) for the complete C-ABI symbol reference and kernel design notes.

---

## Encoder Pareto & Precision Ablation

Every number below was measured directly on live Dual Tenstorrent Grayskull silicon (`e150 + e75`, `seq_len=128`, `0` PCIe AER) against 1,512 live PGIS `FormalMechanism` cards and all 46 ground-truth discovery pairs:

<p align="center">
  <img src="diagrams/06_encoder_pareto_precision_ablation.png" alt="Grayskull Encoder Pareto Frontier and Precision Ablation" width="100%" />
</p>

| Model | Dim | Layers | Precision | Throughput (pass/s) | p50 Query (ms) | Energy (mJ/emb) | 440K Reindex | 440K Slab (MB) | Raw AUROC | **ABTT AUROC** | ABTT Sep (Δ) | AER |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all-MiniLM-L6-v2`** | 384 | 6 | `bfp8_hifi2` | **3,720–4,130** | **1.65** | **23.1–27.4** | **118.3 s** | 322.3 | 0.6933 | 0.8533 | +0.2932 | **0** |
| `e5-small-v2` | 384 | 12 | `bfp8_hifi2` | 2,558.1 | 2.59 | 40.65 | 172.0 s | 322.3 | 0.6560 | 0.8427 | +0.2470 | **0** |
| **`bge-small-en-v1.5`** *(prod)* | **384** | **12** | **`bfp8_hifi2`** | **2,631–2,814** | 4.18 | **38.8–42.6** | **167.2 s** | **322.3** | 0.6693 | **0.9147** 🏆 | **+0.3145** 🏆 | **0** |
| `bge-base-en-v1.5` | 768 | 12 | `bfp8_hifi2` | 1,153.0 | 5.08 | 94.54 | 381.6 s | 644.5 | 0.7200 | 0.6511 | +0.0310 | **0** |
| `bge-base-en-v1.5` *(ablation)* | 768 | 12 | **`bf16_hifi2`** | 1,055.4 | 5.42 | — | — | 644.5 | 0.6824 | **0.7765** | **+0.3270** | **0** |
| *Ensemble `0.70 BGE + 0.30 MiniLM`* | 384+384 | — | ABTT fusion | — | — | — | — | 644.6 | — | 0.9013 | +0.3080 | **0** |

**Key Takeaway:** Removing BFP8 from `bge-base-en-v1.5`'s FFN (`bf16_hifi2`) rescued its representation cone **`13×`** (`sep +0.025 → +0.327`), proving FFN quantization was the exact root cause of its BFP8 drop — yet **`bge-small-en-v1.5` @ `bfp8_hifi2`** (`0.9147` AUROC, `2.45×` faster, half the RAM/disk) remains the undisputed Pareto winner.

<details>
<summary>View Phase I &amp; Phase VI high-resolution empirical charts (<code>plots/*.png</code>)</summary>
<p align="center">
  <img src="plots/phase1_hardware_throughput_energy.png" alt="Phase I Hardware Throughput and Energy" width="49%" />
  <img src="plots/phase1_precision_and_optimization.png" alt="Phase I Precision and Optimization" width="49%" />
</p>
<p align="center">
  <img src="plots/phase6_nmi_discovery_and_coverage.png" alt="Phase VI Discovery and Coverage" width="78%" />
</p>
</details>

---

## The 7 Persistent Semantic Spaces

<p align="center">
  <img src="diagrams/03_seven_space_nmi_geometry.png" alt="Seven Persistent Semantic Spaces and ABTT Isotropic Geometry" width="100%" />
</p>

Each space persists atomically (`.tmp` + `fsync` + `os.replace`) as a unit-normalized `float16` mmap vector slab (`vectors_<space>.f16`) paired with an indexed read-only SQLite metadata table (`meta_<space>.sqlite`):

| # | Space | Semantic Representation | Live Vectors | Disk Footprint |
|---:|---|---|---:|---:|
| 1 | `abstracts` | Canonical paper title + motivation / abstract summaries | **46,840** | 54.0 MB |
| 2 | `passages` | Section-aware & symbolic-logic passage chunks | **203,715** | 253.7 MB |
| 3 | `mechanisms` | `FormalMechanism` semantics + auxiliary `mech_inputs` & `mech_outputs` slabs | **1,512** (+3,024 aux) | 11.2 MB |
| 4 | `equations` | Canonical SymPy + alpha-signature + free variables + LaTeX | **60,000** | 79.6 MB |
| 5 | `graph_relations` | Typed `scientific_relationships` edges (`LIMITS`, `USES_MECHANISM`, `COMPOSES_WITH`) | **58,846** | 95.3 MB |
| 6 | `counterevidence` | Negative results, failure modes, counterexamples, replication failures | **54,980** | 109.7 MB |
| 7 | `nmi_analogies` | Domain-stripped structural transformation cards + Grayskull ABTT (`k=2, α=0.70`) | **10,750** | 18.9 MB |
| **Total** | **All 7 + Aux** | **384-d `bge-small-en-v1.5` (`bfp8_hifi2`, `cos=0.9983` vs FP32)** | **439,667** | **622.5 MB** |

---

## PGIS MCP Integration (25 Live Tools)

PaperGraph NMI integrates **7 dedicated neural MCP tools** alongside 18 existing symbolic graph tools inside live `pgis.service` (`69/69` pytest PASS, `501.2 MiB` RSS):

| MCP Tool | Mode | Capability |
|---|---|---|
| `neural_search` | Read-only | Multi-space semantic search fused via Reciprocal Rank Fusion (RRF) with Neo4j/SQLite symbolic retrieval & epistemic eligibility filtering. |
| `mechanism_similarity` | Read-only | Analogous mechanism retrieval combining ABTT NMI structural similarity (`60%`), mechanism semantics (`40%`), invariant Jaccard, and Neo4j edges. |
| `cross_domain_search` | Read-only | Cross-discipline mathematical analogy discovery with strict target-domain disjointness & per-discipline diversity caps. |
| `counterevidence_search` | Read-only | Semantic failure-condition retrieval across 54,980 negative/limitation/counterexample records fused with symbolic `find_counterevidence`. |
| `composition_candidates` | Read-only | Upstream (`outputs(U) ↔ inputs(A)`) & downstream (`outputs(A) ↔ inputs(B)`) mechanism composition cross-checked against `INCOMPATIBLE_ASSUMPTIONS`. |
| `neural_index_status` | Read-only | 7-space coverage, disk footprint, job state, and live `spinoza` Dual Grayskull hwmon power/temp/clock/AER telemetry. |
| `reindex_corpus` | Write-gated | Non-blocking asynchronous rebuild of all 7 (or selected) spaces on Dual Grayskull (`PGIS_READONLY` protected). |

---

## Quickstart

### 1. Build & Run the Zero-Dependency Rust Core & `pgnmi` CLI (Works on Any Linux/macOS CPU)

```bash
cd rust
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --workspace

# Probe a live Dual Grayskull coprocessor & embed live on silicon
./target/release/pgnmi health --url http://127.0.0.1:8889
./target/release/pgnmi telemetry --url http://127.0.0.1:8889
./target/release/pgnmi embed --url http://127.0.0.1:8889 --text "Boltzmann equilibrium normalization"

# Start the native single-binary Rust JSON-RPC 2.0 MCP stdio server (7 tools + 2 resources)
./target/release/pgnmi mcp --url http://127.0.0.1:8889

# Run zero-copy POSIX mmap & AVX2/F16C float16 benchmarks + 46-pair Phase VI evaluator
./target/release/pgnmi bench-mmap --rows 100000 --dim 384 --threads 8
./target/release/pgnmi bench-simd --rows 100000 --dim 384 --threads 8
./target/release/pgnmi bench-abtt --rows 4096 --dim 384 --threads 8
./target/release/pgnmi eval-pairs ../benchmarks/phase6_discovery_eval.json

# Evaluate hardware watchdog thresholds or ROC-AUC directly from CLI
./target/release/pgnmi watchdog-eval --temp 54.2 --aer 0 --unindexed 30 --threshold 25
./target/release/pgnmi eval-auc --pos 0.91,0.85,0.80 --neg 0.42,0.55,0.61
```

### 2. Build & Verify the C++20 Custom Grayskull Kernel & SIMD Suite

```bash
# Portable standalone C++20 AVX2/F16C/FMA verification & ASan+UBSan adversarial fuzz suite
make kernels-bench
make test-adversarial

# Full tt-metal v0.55.0 Grayskull linked build (on Tenstorrent host with TT_METAL_HOME set)
make kernels-bench-tt
make bin/gs_nmi_coprocessor bin/bench_phase1_encoders
```

### 3. Use the Python → Rust C-ABI FFI Bridge (`30.1×` Faster Than NumPy)

```bash
python3 scripts/pgis_nmi/native_bridge.py
```

```python
from scripts.pgis_nmi.native_bridge import NativeNMIBridge

bridge = NativeNMIBridge()  # Auto-loads rust/target/release/libpapergraph_nmi.so
hits = bridge.search_f16_slab_topk(slab_f16, query_f32, top_k=10, num_threads=8)
y_abtt = bridge.fit_apply_abtt(embeddings_f32, n_pcs=2, strength=0.70, num_threads=8)
```

### 4. Query the Live Dual Grayskull Coprocessor API (`spinoza:8889`)

```bash
# Unauthenticated liveness check
curl -s http://127.0.0.1:8889/health

# Live dual-card hwmon power, temperature, AICLK & PCIe AER telemetry
curl -s -H "Authorization: Bearer $PGIS_NMI_COPROCESSOR_TOKEN" http://127.0.0.1:8889/telemetry

# Batch embed passages directly on Grayskull e150 + e75
curl -s -X POST http://127.0.0.1:8889/embed \
  -H "Authorization: Bearer $PGIS_NMI_COPROCESSOR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"texts":["Softmax exponential-family normalization maps logits onto the probability simplex."],"seq_len":128,"format":"f32_b64"}'
```

> **Hardware Locking Rule:** `gs_nmi_coprocessor` holds an exclusive UMD `flock(/tmp/grayskull_tt_metal_umd.lock)` over `/dev/tenstorrent/{0,1}`. Stop `papergraph-nmi-coprocessor.service` before running exclusive standalone silicon benchmarks.

---

## Security & Adversarial Hardening

Every host, kernel, and network boundary was audited across two dedicated red-team & bug-sweep passes (see [`docs/ADVERSARIAL_AUDIT_V2.md`](docs/ADVERSARIAL_AUDIT_V2.md) and [`docs/papergraph-nmi_spinoza_1797985506_adversarial_audit.md`](docs/papergraph-nmi_spinoza_1797985506_adversarial_audit.md)):
- **15/15 v2.1–v2.2 Adversarial Findings Remediated:** Fixed IEEE-754 `f32_to_f16` mantissa carry overflow (`1.999999f → 2.0f`), SafeTensors `uint64` header wraparound & OOB tensor offsets, `cb_scaler` BF16 `0x3F80` circular-buffer deadlock, concurrent `b64_decode` data race, HTTP `Transfer-Encoding` request smuggling, atomic signal fd handling, Rust CRLF header injection, `O_EXCL` concurrent atomic slab writes, `MmapF16Slab` `(dev, ino)` TOCTOU protection, single-line NDJSON MCP framing + string-aware JSON key parsing, and UTF-8 overlong/16 KB boundary truncation.
- **Filesystem & Mmap Safety:** Non-symlink `lstat`/`symlink_metadata` enforcement, `O_NOFOLLOW` lock file, `4 GiB` hard slab cap (`MAX_MMAP_BYTES`), dimension bounds (`<= 16,384`), and atomic temp-file + `fsync` + `rename` writes.
- **Numerical Integrity:** Explicit `NaN` / `±Inf` row sanitization before Top-K heap insertion (verified by poisoned-row & 50,000-sample fuzz regression tests in Rust, C++20 ASan+UBSan, and Python FFI).
- **Network & Hardware Integrity:** Bearer token auth, fail-closed TLS, backoff circuit breaker, `PGIS_READONLY` write gating, and **`0` PCIe AER errors** across all live Dual Grayskull runs.

---

## Repository Layout

```text
papergraph-nmi/
├── assets/                   # Custom hexagonal silicon-die + 7-node graph logo (PNG & SVG)
├── kernels/                  # Custom Tenstorrent Grayskull RISC-V Tensix kernels (tt-metal v0.55.0)
│   ├── dataflow/             #   reader_abtt_l2norm.cpp (NCRISC), writer_abtt_l2norm.cpp (BRISC)
│   └── compute/              #   abtt_fused_l2norm_compute.cpp, cosine_topk_score_compute.cpp (TRISC)
├── include/                  # C++20 headers: gs_bert_encoder.hpp, gs_custom_kernels.hpp,
│                             #   gs_abtt_simd.hpp, gs_safetensors.hpp, gs_wordpiece.hpp
├── src/                      # C++20 binaries: gs_nmi_coprocessor.cpp, bench_phase1_encoders.cpp,
│                             #   bench_custom_kernels.cpp
├── rust/                     # Zero-dependency Rust workspace (v2.0.0)
│   └── crates/
│       ├── papergraph-nmi-core/  # f16_simd, store, abtt, fusion, coprocessor, watchdog, C-ABI ffi
│       └── pgnmi-cli/            # Native `pgnmi` CLI (health, telemetry, bench-simd, watchdog)
├── scripts/
│   ├── pgis_nmi/             # PGIS MCP modules + ctypes `native_bridge.py` + pytest suite
│   ├── wizard_nmi/           # Rust Ratatui `paper-wizard` Neural NMI tab (neural_nmi.rs)
│   └── generate_diagrams.py  # Reproducible generator for all 6 SVG architecture diagrams
├── diagrams/                 # 7 architectural/kernel/geometry/migration/Pareto diagrams (SVG + PNG)
├── plots/                    # Phase I & Phase VI empirical matplotlib charts
├── benchmarks/               # Raw JSON benchmark logs, 46 discovery pairs & ablation results
├── docs/                     # Full architecture, Pareto, custom kernels, audit & runbook dossiers
├── .github/workflows/ci.yml  # GitHub Actions CI (Rust + Clippy, C++20 + ASan/UBSan, Python FFI)
├── CITATION.cff              # Machine-readable academic citation metadata
├── CHANGELOG.md              # Release history (v1.0.0 -> v2.0.0)
└── LICENSE                   # MIT License
```

---

## Documentation & Dossiers

1. [**Custom Grayskull Kernels & Native Rust/C++20 Migration Guide**](docs/CUSTOM_KERNELS_AND_NATIVE_MIGRATION.md)
2. [**Architecture & Design**](docs/papergraph-nmi_spinoza_1797985506_architecture.md)
3. [**Phase I Precision-Aware Hardware Benchmarks**](docs/papergraph-nmi_spinoza_1797985506_phase1_benchmarks.md)
4. [**4-Model Grayskull Pareto & BF16/Ensemble Ablation**](docs/papergraph-nmi_spinoza_1797985506_model_pareto.md)
5. [**Phase VI Scientific Discovery Evaluation**](docs/papergraph-nmi_spinoza_1797985506_phase6_evaluation.md)
6. [**v2.1–v2.2 Adversarial Security, Concurrency & Bug Sweep Report (15/15 Fixed)**](docs/ADVERSARIAL_AUDIT_V2.md)
7. [**Phase VI Adversarial Security & Correctness Audit**](docs/papergraph-nmi_spinoza_1797985506_adversarial_audit.md)
8. [**Executive Session Report & Operations Runbook**](docs/papergraph-nmi_spinoza_1797985506_session_report.md)

---

## Citation & License

Released under the [MIT License](LICENSE). If you use PaperGraph NMI, its custom Grayskull RISC-V Tensix kernels, or its ABTT cross-domain mechanism benchmarks, please cite using [`CITATION.cff`](CITATION.cff) or GitHub's **Cite this repository** button.
