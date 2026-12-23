# PaperGraph Neural Mechanism Index (NMI) — Architecture & Design

**Session ID:** `papergraph-nmi_spinoza_1797985506`  
**Date:** 2026-12-22  
**Systems:** `spinoza` (`192.168.1.204`, Dual Tenstorrent Grayskull `e150` + `e75`, Ryzen 7 7700) ↔ `worlock` (`192.168.1.85`, PGIS MCP + Neo4j + SQLite, Ryzen 9 5950X, RTX 5080 + RTX 3080)

---

## 1. Architectural Separation: Neural Coprocessor vs. Vector & Graph Store

Rather than forcing Tenstorrent Grayskull cards to maintain mutable HNSW graphs or contend with `worlock`'s NVIDIA GPUs (where the live `RTX 5080` was observed at **15,667 / 16,303 MiB VRAM** — only `172 MiB` free due to active Ollama paper ingestion!), the architecture splits responsibilities cleanly across the 0.2 ms LAN:

| Subsystem | Host | Responsibilities |
|---|---|---|
| **Dedicated Neural Coprocessor** (`papergraph-nmi-coprocessor.service`, C++20 `tt-metal v0.55.0`) | `spinoza` (`:8889`) | Dual-card batched transformer encoder inference (`bge-small-en-v1.5`, `all-MiniLM-L6-v2`, `e5-small-v2`), on-device pooling & slice readback, batched dense similarity GEMM (`Q @ K^T`), and on-device orthogonal ABTT projection (`X @ P_nmi`). |
| **PGIS Intelligence & Hybrid Retrieval Service** (`pgis.service`, Python FastAPI + Rust `paper_accel_rs`) | `worlock` (`:8787`) | WordPiece/corpus extraction, persistent NVMe memory-mapped `float16` vector slabs + SQLite metadata, Neo4j graph traversal (`681,541` nodes / `13.19M` relationships), epistemic eligibility filtering, Reciprocal Rank Fusion (RRF), and all **25 MCP tools**. |
| **LLM Ingestion & Agentic Reasoning** | `worlock` (`RTX 5080` + `RTX 3080`) | Left **100% free** from embedding/indexing VRAM and compute contention. |

---

## 2. Tenstorrent Grayskull C++20 BERT Encoder Engine (`include/gs_bert_encoder.hpp`)

All three candidate BERT-family models (`all-MiniLM-L6-v2`, `e5-small-v2`, `bge-small-en-v1.5`) share exact tile-aligned geometry (`H = 384 = 12 × 32`, `FFN = 1536 = 48 × 32`, `num_heads = 12`, `head_dim = 32`), differing only in depth (`6` vs `12` layers) and pooling (`mean` vs `CLS`).

### Key Silicon Optimizations (8.2×–10.9× Speedup Over Naive 4D DRAM)
1. **Zero-Copy 2D Full-Grid Multicore Flattening (`[B, 1, S, H] → [1, 1, B·S, H]`):**  
   In `v1`, passing 4D `[B, 1, S, H]` tensors to `ttnn::linear` forced `B` tiny sequential 4-tile matmuls (`494.5 pass/s` MiniLM / `257.3 pass/s` BGE dual-card). Because row-major tile order for `[B, 1, S, H]` and `[1, 1, B·S, H]` is identical when `S % 32 == 0`, flattening via zero-copy `ttnn::reshape` and passing `CoreGrid(12, 9)` (`e150`) / `CoreGrid(11, 8)` (`e75`) saturates all **108 + 88 = 196 Tensix cores** in parallel.
2. **Tensix L1 SRAM Activation Residency (`B=32, S=128` Sweet Spot):**  
   At `B=32, S=128`, `B·S = 4096` and `B·S² = 524,288`, keeping all linear activations, LayerNorm intermediates, and attention score/probability matrices strictly inside on-chip L1 SRAM (`108 MiB` e150 / `88 MiB` e75), with automatic DRAM fallback for `B·S > 4096` or `B·S² > 600,000`. LayerNorm weights use compact `ROW_MAJOR [1, 1, H/32, 32]` in L1 (`32×` smaller than tiled).
3. **Fused Operator Pipeline:**  
   - `ttnn::linear(..., bias, activation="gelu")` fuses matmul + bias + GELU in one kernel.
   - `ttnn::experimental::nlp_create_qkv_heads(..., transpose_k_heads=true)` splits Q, K^T, V in one kernel.
   - `ttnn::scale_mask_softmax(..., numeric_stable=true)` avoids Grayskull BF16 exponent overflow.
   - `ttnn::layer_norm(..., residual_input_tensor=x)` fuses residual addition + LayerNorm.
4. **On-Device Pooling + Row-0 Slice Readback (128× Less PCIe Traffic):**  
   Instead of transferring `[B, S, 384]` (`6.3 MB`) back over `e75`'s PCIe Gen3 ×4 link, a single on-device matmul `[B, 1, 32, S] @ [B, 1, S, 384]` computes exact mean or CLS pooling, followed by `ttnn::untilize` + `ttnn::slice(row 0)` — reading back only **`B × 384 × 2 B` (`24 KB` for `B=32`)** in `0.16 ms`.
5. **Single-Process UMD-Safe Dual-Card Work-Stealing:**  
   `gs_nmi_coprocessor` holds an exclusive `flock(/tmp/grayskull_tt_metal_umd.lock)` and opens both cards via `CreateDevices({0, 1})`. Dedicated `e150` and `e75` worker threads steal `B=32` pre-tokenized chunks dynamically (`~58% e150 / ~42% e75`), achieving **~99.9% linear dual-card scaling** with zero UMD contention.

---

## 3. The Seven Persistent Neural Index Spaces (`/mnt/nvme_staging/paper_processor_data/nmi_index/`)

Every space persists atomically (`.tmp` + `os.replace`) as a contiguous unit-normalized `float16` memory-mapped slab (`vectors_<space>.f16`) paired with an indexed read-only SQLite metadata store (`meta_<space>.sqlite`):

| # | Space | Representation | Live Indexed Vectors | Disk Footprint |
|---:|---|---|---:|---:|
| 1 | `abstracts` | Canonical paper title + motivation/abstract summary | **46,840** | 54.0 MB |
| 2 | `passages` | Section-aware summary & symbolic-logic passage chunks | **203,715** | 253.7 MB |
| 3 | `mechanisms` | FormalMechanism name, description, IO types, equations, invariants, ops (+ auxiliary `mech_inputs` & `mech_outputs` slabs for composition) | **1,512** (+3,024 aux) | 11.2 MB |
| 4 | `equations` | Structural canonical SymPy + alpha-signature + free variables + LaTeX + domain assumptions | **60,000** | 79.6 MB |
| 5 | `graph_relations` | Typed `scientific_relationships` edges (`LIMITS_APPLICABILITY_OF`, `USES_MECHANISM`, `COUNTEREXAMPLE_TO`, `COMPOSES_WITH`, etc.) | **58,846** | 95.3 MB |
| 6 | `counterevidence` | Negative experimental findings, limitations, failure modes, counterexamples, replication failures | **54,980** | 109.7 MB |
| 7 | `nmi_analogies` | **Neural Mechanism Index (NMI):** domain-stripped structural transformation cards + Grayskull-projected isotropic ABTT (`k=2, α=0.70`) | **10,750** | 18.9 MB |
| **Total** | **All 7 Spaces + Aux** | **384-d `bge-small-en-v1.5` (`bfp8_hifi2`, cos=0.9983 vs FP32)** | **439,667** | **622.5 MB** |

---

## 4. The Neural Mechanism Index (NMI) Geometry

Phase VI ablation across 37 resolved distinct mechanism pairs from previous PGIS discovery sessions established why ordinary vector indexes underperform for cross-domain mathematical discovery:
- Raw `bge-small-en-v1.5` embeddings occupy a narrow anisotropic cone (`mean positive = 0.796`, `mean negative = 0.713`, separation `+0.083`, `AUROC = 0.7600`).
- Naive SVD subtraction of discipline centroids (`DOM >= 2`) actually **harms** analogy accuracy (`AUROC = 0.5833`) because scientific discipline centroids are collinear with genuine mathematical structures (e.g., statistical physics ↔ exponential families / entropy).
- **Optimal NMI Geometry:** combining (1) **text-level discipline jargon stripping** on structural transformation cards, (2) **isotropic mean-centering + Top-2 All-but-the-Top (ABTT) PC projection** `P_nmi = I - 0.70 Q_abtt Q_abtt^T` executed directly on Grayskull silicon via `/project`, and (3) **explicit target-discipline disjointness & diversity enforcement** in `cross_domain_search` raises distinct-pair **AUROC to `0.9120`** (vs `0.4693` lexical and `0.8093` raw mechanism embeddings) with `3.7×` positive-vs-negative signal-to-noise separation.

---

## 5. Seven New PGIS MCP Tools (25 Total Tools)

| MCP Tool | Mode | Function |
|---|---|---|
| `neural_search` | Read-only | Multi-space semantic search (`all` or any of the 7 spaces) with hybrid Reciprocal Rank Fusion (RRF) against Neo4j/SQLite symbolic PGIS retrieval & epistemic eligibility filtering. |
| `mechanism_similarity` | Read-only | Analogous mechanism retrieval combining ABTT NMI structural similarity (`60%`), mechanism semantics (`40%`), symbolic invariant Jaccard, and existing Neo4j/consolidation edges. |
| `cross_domain_search` | Read-only | Discovers analogous mathematical transformations in *unrelated* scientific disciplines using NMI domain-stripped ABTT embeddings + strict target-domain diversity enforcement. |
| `counterevidence_search` | Read-only | Failure-condition semantic search over 54,980 negative/limitation/counterexample/replication-failure claims fused via RRF with symbolic `find_counterevidence`. |
| `composition_candidates` | Read-only | Identifies complementary downstream (`outputs(A) ↔ inputs(B)`) and upstream (`outputs(U) ↔ inputs(A)`) mechanisms using dedicated `mech_outputs`/`mech_inputs` slabs cross-checked against `COMPOSES_WITH` & `INCOMPATIBLE_ASSUMPTIONS` edges. |
| `neural_index_status` | Read-only | Live 7-space coverage, disk footprint, reindex job state, and live `spinoza` Grayskull `e150`/`e75` hwmon power/temp/clock/AER telemetry. |
| `reindex_corpus` | Write (`PGIS_READONLY` gated) | Starts/cancels an asynchronous non-blocking rebuild of all 7 (or selected) spaces on the Dual Grayskull coprocessor. |
