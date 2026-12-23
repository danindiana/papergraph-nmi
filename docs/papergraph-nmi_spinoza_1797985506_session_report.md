# PaperGraph Neural Mechanism Index (NMI) — Session Summary & Operations Runbook

**Session Folder:** `/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506`  
**Timestamp:** `1797985506` (`2026-12-22T18:25:06-06:00`)  
**Host Pair:** `spinoza` (`192.168.1.204`, Dual Tenstorrent Grayskull `e150` + `e75`) ↔ `worlock` (`192.168.1.85`, PGIS MCP Server)

---

## Executive Summary

All six phases of the PaperGraph Neural Indexing Coprocessor & Neural Mechanism Index (NMI) roadmap have been built, benchmarked, deployed into production on `spinoza` and `worlock`, populated across the entire 49,146-paper corpus, and rigorously verified:

1. **Phase I (Precision-Aware Benchmarks):** Proved 100% legacy Grayskull `tt-metal v0.55.0` operator support for `all-MiniLM-L6-v2`, `e5-small-v2`, and `bge-small-en-v1.5` (`cos = 0.9970–0.9983` vs FP32 in `bfp8_hifi2`). After applying 2D full-grid multicore flattening + Tensix L1 SRAM residency (`B=32, S=128`) + on-device pooling, Dual Grayskull `e150 + e75` hit **`4,037–4,130 pass/s`** (`all-MiniLM-L6-v2`, `23.1–25.4 mJ/emb`) and **`2,814 pass/s`** (`bge-small-en-v1.5`, `38.8 mJ/emb`) — **matching/beating an NVIDIA RTX 3080 (`2,784 pass/s`, `88.7 mJ/emb`) at `2.28×` lower energy** and beating `worlock`'s 16-core Ryzen 9 5950X by **`67.0×`**.
2. **Phase II (Dual-Card Async Coprocessor):** Deployed `bin/gs_nmi_coprocessor` as `papergraph-nmi-coprocessor.service` on `spinoza:8889`, owning both `e150` and `e75` under a single UMD `flock()`, bearer-authenticated, delivering `3.9 ms` single-query LAN latency and `~2,750–2,802 pass/s` sustained bulk indexing.
3. **Phase III (Persistent 7-Space Index):** Indexed all **7 semantic spaces** (`abstracts`, `passages`, `mechanisms` + aux input/output slabs, `equations`, `graph_relations`, `counterevidence`, `nmi_analogies`) totaling **439,667 float16 mmap vectors (`622.5 MB`)** in **3 min 10 s (`190.46 s`)** for **`4.81 Wh` (`$0.00058`)** while leaving `worlock`'s `RTX 5080` and `RTX 3080` 100% untouched.
4. **Phases IV & V (PGIS MCP + Hybrid Neural-Symbolic Retrieval):** Integrated all **7 new MCP tools** (`neural_search`, `mechanism_similarity`, `cross_domain_search`, `counterevidence_search`, `composition_candidates`, `neural_index_status`, `reindex_corpus`) plus `/api/neural/*` REST endpoints into live `pgis.service` (`25` total MCP tools, `23` read-only, `2` write-gated).
5. **Phase VI (Discovery Evaluation & Regression Verification):** Achieved **`0.9120` distinct-pair AUROC** on the 46 previous PGIS discovery session cases (vs `0.4693` lexical and `0.8093` raw mechanism embeddings), `69/69` pytest pass, and `501.2 MiB` live `pgis.service` RSS.

---

## Operational Runbook

### Services & Health Checks
- **`spinoza` Tenstorrent Coprocessor (`http://192.168.1.204:8889`):**
  ```bash
  sudo systemctl status papergraph-nmi-coprocessor.service
  curl -s http://127.0.0.1:8889/health
  # Auth token (mode 0600): /home/baruch/.config/papergraph_nmi/coprocessor.env
  ```
- **`worlock` PGIS MCP Server (`http://192.168.1.85:8787/mcp`):**
  ```bash
  ssh worlock "sudo systemctl status pgis.service"
  # Coprocessor client token (mode 0600): /home/jeb/.config/paper_processor/nmi_coprocessor.token
  # Persistent 7-space index: /mnt/nvme_staging/paper_processor_data/nmi_index/
  ```

### Deployed Files on `worlock` (`/home/jeb/programs/python_programs/paper_processor/`)
- **Added:** `pgis/nmi_coprocessor.py`, `pgis/nmi_store.py`, `pgis/nmi_indexer.py`, `pgis/retrieval/neural_tools.py`, `tests/test_nmi_neural_tools.py`
- **Updated:** `pgis/config.py`, `pgis/retrieval/base.py`, `pgis/retrieval/__init__.py`, `pgis/mcp_schemas.py`, `pgis/_mcp_dispatch.py`, `pgis/_rest_routes.py`, `tests/test_phase2_semantic_integrity.py`, `tests/test_pgis_security_hardening.py`, `tests/test_consolidation_upgrade.py`

### Rebuilding the Index Anytime
- Via MCP tool: call `reindex_corpus` (optionally with `{"spaces": ["abstracts", "passages"]}` or `{}` for all 7 spaces) and poll `neural_index_status`.
- Never open `/dev/tenstorrent/{0,1}` with a second `tt-metal` process while `papergraph-nmi-coprocessor.service` is active (stop the service first if running standalone benchmarks).
