# PaperGraph Neural Mechanism Index (NMI) — Tenstorrent Grayskull Coprocessor

> **Session:** `papergraph-nmi_spinoza_1797985506`  
> **Hardware:** Dual Tenstorrent Grayskull **e150** (108 cores, 108 MiB L1) + **e75** (88 cores, 88 MiB L1) on `spinoza` (`192.168.1.204`) serving **PGIS MCP** on `worlock` (`192.168.1.85`) over 0.2 ms LAN.

## Highlights

- **4,037–4,130 pass/s** (`all-MiniLM-L6-v2`, `23.1–25.4 mJ/emb`) and **2,814 pass/s** (`bge-small-en-v1.5`, `38.8 mJ/emb`) on Dual Grayskull `e150 + e75` (`bfp8_hifi2`, `cos = 0.9970–0.9983` vs FP32) — matching/exceeding an **NVIDIA RTX 3080** at **`2.28×` lower energy** and **`67×` faster** than `worlock`'s Ryzen 9 5950X CPU, while leaving `worlock`'s **RTX 5080 + RTX 3080 100% free** for LLM ingestion & reasoning.
- **439,667 neural vectors** indexed across all **7 PGIS semantic spaces** (`abstracts`, `passages`, `mechanisms` + aux IO slabs, `equations`, `graph_relations`, `counterevidence`, `nmi_analogies`) in **3 min 10 s** (`190.46 s`) using **`4.81 Wh` (`$0.00058`)** of card energy.
- **7 new MCP tools** (`neural_search`, `mechanism_similarity`, `cross_domain_search`, `counterevidence_search`, `composition_candidates`, `neural_index_status`, `reindex_corpus`) integrated live into `pgis.service` (**25 total MCP tools**, **69/69 pytest PASS**, **501 MiB RSS**).
- **`0.9120` distinct-pair AUROC** on the 46 previous PGIS discovery session benchmark cases via ABTT isotropic NMI geometry projected directly on Grayskull silicon (vs `0.4693` lexical and `0.8093` raw mechanism embeddings).

## Repository Layout

- `include/` — `gs_wordpiece.hpp`, `gs_safetensors.hpp`, `gs_bert_encoder.hpp` (pure C++20 `tt-metal v0.55.0` BERT encoder + similarity + projection engine)
- `src/` — `bench_phase1_encoders.cpp` (Phase I benchmark), `gs_nmi_coprocessor.cpp` (Phase II dual-card HTTP daemon)
- `bin/` — Compiled native binaries (`bench_phase1_encoders`, `gs_nmi_coprocessor`)
- `scripts/pgis_nmi/` — Deployed PGIS modules (`nmi_coprocessor.py`, `nmi_store.py`, `nmi_indexer.py`, `neural_tools.py`, `integrate_pgis.py`, `test_nmi_neural_tools.py`)
- `scripts/` — `generate_golden_ref.py`, `bench_phase1_cpu_gpu.py`, `eval_phase6_discovery.py`, `generate_plots.py`
- `benchmarks/` — Raw JSON benchmark & Phase VI evaluation outputs
- `plots/` — Phase I & Phase VI high-resolution PNG charts
- `diagrams/` — Architecture DOT/SVG/PNG diagram
- `docs/` — Session reports (`papergraph-nmi_spinoza_1797985506_*.md`)

## Session Documents

1. [Architecture & Design](docs/papergraph-nmi_spinoza_1797985506_architecture.md)
2. [Phase I Precision-Aware Benchmarks](docs/papergraph-nmi_spinoza_1797985506_phase1_benchmarks.md)
3. [Phase VI Discovery Session Evaluation](docs/papergraph-nmi_spinoza_1797985506_phase6_evaluation.md)
4. [Executive Session Report & Operations Runbook](docs/papergraph-nmi_spinoza_1797985506_session_report.md)
