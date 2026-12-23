# PaperGraph NMI — Adversarial Security, Fuzz & Concurrency Audit

**Session ID:** `papergraph-nmi_spinoza_1797985506`  
**Audit Date:** 2026-12-22

---

## Defects Identified & Remediated

| # | Severity | Component | Defect Discovered | Verified Fix |
|---:|---|---|---|---|
| 1 | **CRITICAL** | `gs_nmi_coprocessor.cpp` / `gs_bert_encoder.hpp` | `POST /similarity` with `q_rows=0` (or `top_k=0`, `project` `rows=0`) produced `M_pad=0`, triggering **`SIGFPE` core dump** inside `ttnn::matmul` (remote DoS crash). | Added zero-dimension guards in `GrayskullBertEncoder::batched_cosine_matmul` and strict `[1..MAX]` dimension & `top_k` bounds returning HTTP `400` in `/similarity` and `/project`. |
| 2 | **HIGH** | `gs_nmi_coprocessor.cpp` | Unbounded `std::thread(handle_client).detach()` permitted thread exhaustion under request floods. | Added RAII atomic concurrency semaphore `g_active_clients` capped at `MAX_CONCURRENT_CLIENTS = 64` (returns HTTP `503` when saturated). |
| 3 | **HIGH** | `gs_nmi_coprocessor.cpp` | Malformed JSON returned `500`; invalid `format` / `seq_len <= 0` / `NaN`/`Inf` floats were not rejected; negative or conflicting `Content-Length` headers were accepted. | Rejects invalid JSON, invalid `format`, out-of-range `seq_len`, batch > 4096, and non-finite floats with HTTP `400`; rejects non-digit/negative/smuggled `Content-Length` headers; clamps finite f16 overflow cleanly. |
| 4 | **HIGH** | `pgis/nmi_indexer.py` | `_build_domain_stripped_mechanism_card()` only read SQLite `*_json` strings, silently dropping parsed list fields (`input_types`, `equations`, `invariants`) when called on `consolidation.get_mechanism()` dicts. | Added `_safe_field_list()` supporting both parsed Python lists and raw `*_json` strings. |
| 5 | **HIGH** | `pgis/retrieval/neural_tools.py` | Unreachable `spinoza` coprocessor raised unhandled `RuntimeError` instead of structured degraded JSON (`available: False, degraded: True`). | Added clean transport exception guards across all 5 search tools so PGIS never crashes and `_cached()` never caches transient outages. |
| 6 | **HIGH** | `pgis/_rest_routes.py` | `/api/neural/reindex` used `verify_auth` instead of `verify_control_auth`, lacked `config.readonly` check, and `/api/neural/*` lacked `400`/`504`/`diag_auth`-gated `500` error handling. | Switched `/api/neural/reindex` to `verify_control_auth` + explicit `PGIS_READONLY` `403`, and added G5-compliant error sanitization on all 4 `/api/neural/*` routes. |
| 7 | **MEDIUM** | `pgis/nmi_store.py` | Truncated `vectors_*.f16` slab could raise `ValueError` in `np.memmap`; `NaN`/`Inf` query vectors corrupted `argpartition`. | Clamps `count` safely against actual file bytes with warning log; rejects non-finite or wrong-dim query vectors cleanly. |
| 8 | **MEDIUM** | `pgis/_mcp_dispatch.py` & `pgis/retrieval/neural_tools.py` | `cross_domain_search` accepted `min_score="NaN"` (non-finite float); crashed reindex left `job_status.json` stuck in `"running"`; duplicate `spaces` rebuilt twice; 2 `ruff RUF059` warnings. | Added `math.isfinite()` validation on `min_score`; automatic `"interrupted"` (`stale_job_recovered: true`) detection; `dict.fromkeys` deduplication; **0 `ruff` warnings**. |

---

## Post-Fix Verification Summary

- **`spinoza` C++20 Coprocessor Live Fuzz & Concurrency Suite:** All DoS/SIGFPE, NaN/Inf, smuggling, auth (`401`), and malformed JSON (`400`) probes cleanly rejected; **24/24 concurrent mixed `/embed + /similarity + /project + /telemetry` burst returned `200 OK`** with **`0` PCIe AER errors** on both Grayskull cards.
- **`worlock` PGIS Full Repository Test Suite:** **`623 passed, 6 xfailed, 0 failed`** + **36/36** security/MCP/adversarial NMI unit tests + **0 `ruff` errors** + all live PGIS MCP/REST adversarial checks passed.
