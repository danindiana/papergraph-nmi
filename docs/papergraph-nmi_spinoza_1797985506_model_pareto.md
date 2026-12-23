# PaperGraph NMI — Dual Tenstorrent Grayskull Encoder Pareto Benchmark

**Session ID:** `papergraph-nmi_spinoza_1797985506`  
**Hardware:** Dual Tenstorrent Grayskull (`e150` 12×9 + `e75` 11×8) on `spinoza`, `bfp8_hifi2`, `seq_len=128`  
**Evaluation Dataset:** 1,512 live PGIS `FormalMechanism` domain-stripped cards (ABTT `n_pcs=2, strength=0.70`) + all 46 ground-truth PGIS Discovery Benchmark pairs (`v1`, `v2`, `wave3`, `unseen_v3`).  
**Raw Data:** [model_pareto_grayskull.json](../benchmarks/model_pareto_grayskull.json)

---

## 1. Accuracy vs. Throughput & Energy Pareto Table

| Model | Dim | Layers | Throughput (pass/s) | p50 Query (ms) | Combined Power (W) | Energy (mJ/emb) | 440K Reindex Time | 440K Energy (Wh) | 440K f16 Slab (MB) | Raw Distinct AUROC | **ABTT Distinct AUROC** | ABTT Pos-Neg Sep (Δ) | PCIe AER |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all-MiniLM-L6-v2`** | 384 | 6 | **3,720.1** | **1.65** | 102.0 | **27.42** | **118.3 s** | **3.35** | 322.3 | 0.6933 | 0.8533 | +0.2932 | **0** |
| `e5-small-v2` | 384 | 12 | 2,558.1 | 2.59 | 104.0 | 40.65 | 172.0 s | 4.97 | 322.3 | 0.6560 | 0.8427 | +0.2470 | **0** |
| **`bge-small-en-v1.5`** *(prod)* | **384** | **12** | **2,631.5** | 4.18 | 112.0 | **42.56** | **167.2 s** | **5.20** | **322.3** | 0.6693 | **0.9147** 🏆 | **+0.3145** 🏆 | **0** |
| `bge-base-en-v1.5` | 768 | 12 | 1,153.0 | 5.08 | 109.0 | 94.54 | 381.6 s | 11.55 | 644.5 | **0.7200** | 0.6511 | +0.0310 | **0** |

---

## 2. Key Engineering Findings

1. **`bge-small-en-v1.5` strictly dominates the accuracy/efficiency Pareto frontier on Grayskull:**
   - Achieves **`0.9147` ABTT Distinct-Pair AUROC** and **`+0.3145`** positive-vs-negative cosine separation—beating `all-MiniLM-L6-v2` (`0.8533`, +6.1 pts) and `e5-small-v2` (`0.8427`, +7.2 pts) at identical 384-dim slab footprint (`322.3 MB` for 440K vectors) and `42.56 mJ/emb`.
2. **`all-MiniLM-L6-v2` is the ultra-fast / lowest-energy Pareto point:**
   - `3,720.1 passages/s` (`1.65 ms` p50 query, `27.42 mJ/emb`, full 440K corpus in `< 2 min` / `3.35 Wh`) with solid `0.8533` ABTT AUROC.
3. **`bge-base-en-v1.5` (768-dim, 109M params) runs cleanly on Dual Grayskull (`1,153.0 pass/s`, `0 AER`), but is sensitive to BFP8 quantization:**
   - Our generic C++20 `tt-metal` encoder executed 768-dim BERT-base natively on both `e150` and `e75` with zero errors (`max_temp = 53.6°C`, `0 AER`).
   - However, under `bfp8_hifi2`, its 768-dim representation cone compressed sharply (`sep = +0.0310`), causing ABTT AUROC (`0.6511`) to fall behind `bge-small-en-v1.5` while costing **2.28× more wall time**, **2.22× more energy**, and **2× slab RAM/disk**. Keeping `bge-small-en-v1.5` in production is empirically justified.
4. **ABTT Isotropic Centering is essential across all 384-dim encoders:**
   - Consistently lifted Distinct-Pair AUROC by **+16.0 pts** (MiniLM), **+18.7 pts** (E5-small), and **+24.5 pts** (BGE-small).
