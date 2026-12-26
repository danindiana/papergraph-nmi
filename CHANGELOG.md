# Changelog

All notable changes to **PaperGraph NMI** are documented in this file.

## [2.2.0] — 2026-12-26

### Added
- **Zero-Copy POSIX `mmap` Float16 Slab Engine (`MmapF16Slab` in `rust/.../store.rs`):**
  - Zero-dependency POSIX `mmap`/`munmap` read-only slab mapping with `lstat`+`fstat` `(dev, ino)` TOCTOU symlink-swap protection (`2.30 ms` / `33.40 GB/s` on `100K × 384`, zero heap copy of 622 MB slabs).
- **Native Rust MCP JSON-RPC 2.0 `stdio` Server (`pgnmi mcp` in `rust/.../mcp.rs`):**
  - Single-binary `~500 KB` MCP server exposing 7 tools (`nmi_coprocessor_health`, `nmi_coprocessor_telemetry`, `nmi_embed_texts`, `nmi_strip_domain_jargon`, `nmi_token_jaccard`, `nmi_eval_roc_auc`, `nmi_watchdog_eval`) and 2 resources (`nmi://architecture/overview`, `nmi://benchmarks/pareto`) with 1 MiB DoS cap, single-line NDJSON framing, and string-aware JSON key parsing.
- **Native Rust 46-Pair Phase VI Evaluator (`pgnmi eval-pairs`):**
  - Reproduces `Distinct AUROC = 0.9120` (NMI) vs `0.8093` (Mech) vs `0.4693` (Lexical) natively in `< 1 ms`.
- **Multi-Arch Release Pipeline, Dockerfile & Interactive GitHub Pages Showcase:**
  - `.github/workflows/release.yml` (`linux-x86_64`, `linux-aarch64`, `macos-arm64`), `Dockerfile`, and `site/` deployed via `.github/workflows/pages.yml` (`https://danindiana.github.io/papergraph-nmi/`).
- **Live Hardened Coprocessor Rollout (`spinoza:8889`):**
  - Atomically deployed hardened `gs_nmi_coprocessor` live on Dual Grayskull (`e150 + e75`) and verified authenticated `/telemetry`, `/embed`, and HTTP `Transfer-Encoding` smuggling rejection.

### Fixed (Round-2 Adversarial Findings `ADV-11`..`ADV-15`)
- **ADV-11:** Compacted `TOOLS_LIST_JSON` & `RESOURCES_LIST_JSON` to strict single-line NDJSON for MCP `stdio` transport compliance.
- **ADV-12:** Unified `--token` / `PGIS_NMI_COPROCESSOR_TOKEN` / `PGNMI_COPROCESSOR_TOKEN` resolution across all `pgnmi` CLI subcommands.
- **ADV-13:** Hardened `mcp.rs::extract_json_string` to tokenize outside string literals so spoofed `"method":"evil"` inside user text cannot hijack JSON-RPC dispatch.
- **ADV-14:** Closed `MmapF16Slab::open` TOCTOU window by asserting `fstat(fd)` `(dev, ino)` matches `lstat(path)`.
- **ADV-15:** Enforced strict `Content-Security-Policy` on the GitHub Pages showcase (`site/index.html`).

## [2.1.0] — 2026-12-26

### Added
- **2 Additional Custom Grayskull RISC-V Tensix Kernels (6 Total Kernels in `kernels/`):**
  - `kernels/dataflow/reader_cosine_topk.cpp` (NCRISC blocked `Q` & `K^T` tile reader + `build_cosine_topk_program()` host factory in `include/gs_custom_kernels.hpp`).
  - `kernels/compute/fused_mean_pool_l2norm_compute.cpp` (TRISC fused masked Mean/CLS pooling + SFPU L2 unit-normalization in L1 SRAM, verified at `min_cos = 0.999995` + all-zero mask finite safety).
- **Deeper Python → Rust Migration (`rust/crates/papergraph-nmi-core`):**
  - `src/indexer.rs`: 46-phrase word-boundary discipline jargon stripper, UTF-8 safe markdown cleaner & section chunker, domain-stripped mechanism card builder, and incremental delta diffing (`nmi_indexer.py`).
  - `src/graph.rs`: Citation-hop distance (`0`/`1`/`2`/`3+` novelty bonuses), upper-triangle AVX2/F16C `f16` novel cross-domain analogy miner, and token Jaccard (`neural_tools.py`).
  - `src/coprocessor.rs`: Completed `embed_texts_json()`, `similarity_json()`, and `project_json()` endpoints (`nmi_coprocessor.py`).
  - `src/ffi.rs` + `scripts/pgis_nmi/native_bridge.py`: Added `pgnmi_strip_domain_jargon` & `pgnmi_token_jaccard` C-ABI exports + `pgnmi strip-jargon` and `pgnmi chunk-md` CLI subcommands.
- **Adversarial Security, Concurrency & Fuzz Suite:**
  - `tests/test_adversarial_cpp.cpp` (`make test-adversarial` under ASan + UBSan) and `docs/ADVERSARIAL_AUDIT_V2.md`.

### Fixed (10/10 Adversarial Audit Findings)
- **ADV-01 (Critical):** Fixed IEEE-754 `f32_to_f16` mantissa rounding carry corruption (`1.999999f → 1.0f` bug) in `src/gs_nmi_coprocessor.cpp`.
- **ADV-02 (Critical):** Fixed `uint64` header-length wraparound, unvalidated tensor `data_offsets`, `num_attention_heads == 0` div-by-zero, and missing `O_NOFOLLOW` lock flag in `include/gs_safetensors.hpp`.
- **ADV-03 (High):** Fixed live-silicon circular buffer deadlock by initializing `CBIndex::c_3` (`cb_scaler = 1.0f` BF16 `0x3F80`) in `kernels/dataflow/reader_abtt_l2norm.cpp` & `include/gs_custom_kernels.hpp`.
- **ADV-04..ADV-06 (High):** Eliminated concurrent `b64_decode` data race (`constexpr` lookup table + strict validation), rejected HTTP `Transfer-Encoding` request smuggling, and made `g_listen_fd` atomic in `src/gs_nmi_coprocessor.cpp`.
- **ADV-07..ADV-10 (Medium):** Blocked CRLF header injection in Rust `CoprocessorClient`, switched Rust `write_atomic` to `O_EXCL` atomic-counter temp files (`8`-thread race safe), fixed UTF-8 overlong/16KB boundary truncation in `include/gs_wordpiece.hpp`, and made `pgnmi chunk-md` UTF-8 char-safe.

## [2.0.0] — 2026-12-26

### Added
- **Custom Tenstorrent Grayskull RISC-V Tensix Kernels (`kernels/` + `include/gs_custom_kernels.hpp`):**
  - `kernels/dataflow/reader_abtt_l2norm.cpp` (NCRISC async tile reader for `X`, persistent `μ`, and `P_nmi`)
  - `kernels/compute/abtt_fused_l2norm_compute.cpp` (TRISC fused mean-centering + HiFi2 ABTT matmul + row squared-norm reduction + SFPU `sqrt`/`recip` + broadcast-column L2 normalization in L1 SRAM)
  - `kernels/dataflow/writer_abtt_l2norm.cpp` (BRISC `CB16 → DRAM` tile writer)
  - `kernels/compute/cosine_topk_score_compute.cpp` (TRISC fused `Q @ K^T` + SFPU ReLU threshold floor clamp)
  - Full `tt-metal v0.55.0` host launcher (`build_abtt_l2norm_program`) + portable tile-exact BF16 verifier (`mean_cos = 0.99999`, `min_cos = 0.99999`, `max_abs_err = 0.00000`).
- **Zero-Dependency Rust Workspace (`rust/` — `papergraph-nmi-core` + `pgnmi-cli`):**
  - Migrated hot vector slab search, atomic I/O, ABTT isotropic debiasing, RRF/hybrid mechanism scoring, cross-domain diversity selection, exact Mann-Whitney ROC-AUC, Grayskull HTTP/1.1 coprocessor client, and hardware watchdog from Python into Rust (`30.1×` faster Top-K search via Python `ctypes` FFI: `2.40 ms` vs `72.16 ms` NumPy on `100K × 384`, `34.3 GB/s` native 8-thread AVX2/F16C/FMA).
  - C-ABI shared library (`libpapergraph_nmi.so`) + `scripts/pgis_nmi/native_bridge.py` drop-in Python bridge.
  - Native `pgnmi` CLI (`health`, `telemetry`, `bench-simd`, `bench-abtt`, `eval-auc`, `store-info`, `watchdog-eval`).
- **C++20 AVX2/F16C/FMA SIMD Library (`include/gs_abtt_simd.hpp`, `src/bench_custom_kernels.cpp`):**
  - `2.49 ms/query` (`30.86 GB/s`) exact `f16` Top-K search with NaN poison rejection, verified under ASan + UBSan and full `tt-metal v0.55.0` link.
- **Visual Identity, Diagrams & CI:**
  - Custom hexagonal silicon-die + 7-node neural constellation logo (`assets/logo.png`, `assets/logo.svg`).
  - 6 new technical SVG + 2× PNG architecture/kernel/geometry/migration/MCP/Pareto diagrams in `diagrams/` (`scripts/generate_diagrams.py`).
  - GitHub Actions CI workflow (`.github/workflows/ci.yml`), `LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `docs/CUSTOM_KERNELS_AND_NATIVE_MIGRATION.md`, and massively expanded `README.md`.

## [1.1.0] — 2026-12-22

### Added
- NMI v3 discovery dossier, mathematical atlas, `bge-base-en-v1.5` `bf16_hifi2` vs `mixed_bfp8_ffn` precision & multi-model late-fusion ensemble ablation, and adversarial audit.
- 4-model Dual Grayskull Pareto benchmark (`all-MiniLM-L6-v2`, `e5-small-v2`, `bge-small-en-v1.5`, `bge-base-en-v1.5`) proving `bge-small-en-v1.5` (`0.9147` ABTT AUROC) dominates the accuracy/energy frontier.
- Rust Ratatui `paper-wizard` Neural NMI tab (`scripts/wizard_nmi/neural_nmi.rs`, `ui_neural_nmi.rs`).

## [1.0.0] — 2026-12-22

### Added
- Initial production deployment of Dual Tenstorrent Grayskull (`e150` + `e75`) C++20 `tt-metal v0.55.0` BERT coprocessor (`4,130 pass/s` MiniLM, `2,814 pass/s` BGE-small, `0 AER`).
- 7 persistent float16 mmap semantic spaces (`439,667` vectors, `622.5 MB`, `4.81 Wh` / `$0.00058` build energy).
- 7 live PGIS MCP tools integrated into `pgis.service` (`25` total MCP tools, `69/69` pytest PASS).
