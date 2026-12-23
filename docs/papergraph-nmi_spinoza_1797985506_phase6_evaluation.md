# Phase VI Evaluation Against Previous PGIS Discovery Sessions

**Session ID:** `papergraph-nmi_spinoza_1797985506`  
**Raw Evaluation Data:** `benchmarks/phase6_discovery_eval.json` (and pre-ABTT baseline `benchmarks/phase6_discovery_eval_v1_pre_abtt.json`)  
**Plots:** `plots/phase6_nmi_discovery_and_coverage.png`

---

## 1. Live Full-Corpus Indexing Performance (49,146 Papers → 439,667 Vectors)

Executed end-to-end across the LAN from `worlock` (`papers.db` + `consolidation.db`) to `spinoza` (`papergraph-nmi-coprocessor.service`, Dual Grayskull `e150 + e75`, `bge-small-en-v1.5`, `bfp8_hifi2`):

| Space | Vectors Indexed | Embed Time (s) | Dual Grayskull Throughput (`pass/s`) | Card Split (`e150:e75` chunks) |
|---|---:|---:|---:|---:|
| `abstracts` | `46,840` | `17.04 s` | `2,749.3` | `842 : 622` |
| `passages` | `203,715` | `73.90 s` | `2,756.7` | `3,677 : 2,690` |
| `mechanisms` (+ `mech_inputs` / `mech_outputs`) | `4,536` (`1,512 × 3`) | `1.72 s` | `2,644.2` | `28 : 20` (per slab) |
| `equations` | `60,000` | `21.42 s` | **`2,801.6`** | `1,082 : 793` |
| `graph_relations` | `58,846` | `21.19 s` | `2,777.0` | `1,059 : 780` |
| `counterevidence` | `54,980` | `19.99 s` | `2,750.0` | `994 : 725` |
| `nmi_analogies` (ABTT projected on Grayskull) | `10,750` | `3.92 s` (+`0.51 s` `/project`) | `2,743.4` | `194 : 142` |
| **Total Full-Corpus Build (incl. SQLite & NVMe atomic writes)** | **`439,667`** | **`190.46 s` (`3.17 min`)** | **`2,308.4` end-to-end** | **Card Energy: `4.81 Wh` (`$0.00058`)** |

---

## 2. Benchmark 1: 46 Ground-Truth Mechanism Pairs from Previous PGIS Discovery Sessions

Evaluated across all 4 frozen PGIS benchmark tiers (`D_REGRESSION_V1_SUITE` [8], `D_REGRESSION_V2_SUITE` [12], `D_WAVE3_KNOWLEDGE_WIRING_SUITE` [10], `D_UNSEEN_V3_SUITE` [16] — 46 total cases, 40 distinct mechanism pairs excluding 6 unverified self-alias guard tests like `MCTS <-> MCTS`):

| Retrieval Geometry | Distinct-Pair AUROC (`n=40`) | All-46 AUROC | Positive Recall@5 (`n=25`) | Positive Recall@10 (`n=25`) | Positive MRR |
|---|---:|---:|---:|---:|---:|
| Lexical Baseline (keyword Jaccard) | `0.4693` | `0.4467` | — | — | — |
| Raw Grayskull `bge-small` Mechanism Emb | `0.8093` | `0.5886` | `44.0%` (`11/25`*) | `48.0%` (`12/25`*) | `0.3005` |
| Pre-ABTT Aggressive Domain-SVD (`DOM=6, α=0.80`) | `0.5973` | `0.4571` | `12.0%` (`3/25`) | `16.0%` (`4/25`) | `0.0995` |
| **Calibrated ABTT NMI (`k=2, α=0.70, DOM=0`, Grayskull `/project`)** | **`0.9120`** | **`0.6724`** | **`40.0%` (`10/25`)** | **`52.0%` (`13/25`)** | **`0.2370`** |

*(On the 37-pair FormalMechanism-only ablation matrix, ABTT `k=2, α=0.70` achieved `AUROC = 0.8933`, `Recall@5 = 48.0%`, `Recall@10 = 64.0%`, `Recall@20 = 72.0%`, `MRR = 0.3561`, with mean positive cosine `0.407` vs mean negative `0.110` — a `3.7×` SNR improvement over raw embeddings!)*

- **Symbolically equivalent pairs (`n=5`, e.g., `Softmax <-> Boltzmann`, `Bayesian Surprise <-> Epistemic Information Gain`)**: mean NMI cosine = **`0.8809`** (zero lexical overlap on `Softmax <-> Boltzmann` yet ranked **#1** out of 1,512 mechanisms!).

---

## 3. Benchmark 2: Cross-Domain Analogy Discovery (`cross_domain_search`)

| Seed Mechanism | Excluded Source Domain | Target Domains Reached | Strict Disjoint Hits | Latency | Top-1 Cross-Domain Analogy |
|---|---|---:|---:|---:|---|
| `Softmax` | `machine_learning` | `7` | `5/10` | `45.5 ms` | `Softmax Function` (`mathematics_and_probability`, `0.591`) |
| `Boltzmann distribution` | `statistical_physics` | `7` | `5/10` | `34.3 ms` | `Surprise` (`mathematics_and_probability`, `0.434`) |
| `Variational Free Energy` | `statistical_physics` | `5` | — | `20.3 ms` | **`Variational Autoencoder (VAE)` (`machine_learning`, `0.310`)** |
| `Drift-Diffusion Model` | `cognitive_neuroscience` | `6` | `4/10` | `39.6 ms` | `PSO` (`machine_learning`, `0.397`) |
| `Score-Based Generative Diffusion` | `machine_learning` | `8` | `6/10` | `38.3 ms` | `NDA` (`systems_and_storage`, `0.352`) |
| `Kalman Filter` | `control_theory` | `4` | `10/10` | `22.2 ms` | `Selectivity` (`systems_and_storage`, `0.427`) |
| `Graph Laplacian` | `graph_theory` | `4` | `7/10` | `22.7 ms` | `LMF` (`general`, `0.423`) |

---

## 4. Benchmarks 3 & 4: Counterevidence & Composition Discovery

- **Counterevidence (`counterevidence_search`, 12 scientific failure-condition queries over 54,980 negative/limitation claims):** `12/12` non-empty hybrid RRF results (`p50 = 107.6 ms`), surfacing failure modes, counterexamples, and applicability regimes even on semantic paraphrases.
- **Mechanism Composition (`composition_candidates`, output-to-input neural interface alignment):**
  - `Softmax` → **`Scaled Dot-Product Attention`** (`downstream`, score `0.906`, `52.0 ms`)
  - `Boltzmann distribution` → **`Temperature Scaling`** (`downstream`, score `0.808`, `41.0 ms`)
  - `Drift-Diffusion Model` → **`Distributional Drift`** (`downstream`, score `0.857`, `27.3 ms`)
  - `Variational Free Energy` ← **`Variational Inference`** (`upstream`, score `0.847`, `30.4 ms`)

---

## 5. Benchmark 5: Live End-to-End MCP Latency, Memory Hygiene & Test Verification

All calls measured live against `http://127.0.0.1:8787/mcp` on `worlock` calling `spinoza` (`192.168.1.204:8889`):

| MCP Tool | Cold Latency | Warm p50 Latency | Warm p95 Latency |
|---|---:|---:|---:|
| `neural_search` (hybrid `all`) | `371.84 ms` | `4.33 ms` | `389.50 ms` |
| `neural_search` (`passages`, 203K vecs) | `353.82 ms` | `3.96 ms` | `404.67 ms` |
| `neural_search` (`equations`, 60K vecs) | `167.56 ms` | `4.86 ms` | `131.77 ms` |
| `mechanism_similarity` | `135.80 ms` | `4.78 ms` | `5.94 ms` |
| `cross_domain_search` | `4.40 ms` | `2.85 ms` | `3.24 ms` |
| `counterevidence_search` (hybrid) | `261.22 ms` | `2.06 ms` | `167.86 ms` |
| `composition_candidates` | `45.09 ms` | `2.01 ms` | `2.27 ms` |
| `neural_index_status` (with live hwmon) | `31.34 ms` | `6.59 ms` | `8.14 ms` |
| `reindex_corpus` (`nmi_analogies`, 10,750 vecs) | Async (`accepted=True`); completed in **`8.27 s`** | — | — |

- **Live `pgis.service` RSS after full 439,667-vector evaluation:** **`501.2 MiB`** (6.1% of systemd `8,192 MiB` `MemoryMax`).
- **Regression Test Suite (`pytest` on `worlock`):** **`69/69 PASSED`** (`test_nmi_neural_tools.py`, `test_wave2_pgis_mcp.py`, `test_pgis_security_hardening.py`, `test_pgis_visibility_and_latency.py`, `test_phase2_semantic_integrity.py`, `test_consolidation_upgrade.py`).
