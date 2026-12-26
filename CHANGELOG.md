# Changelog

All notable changes to **PaperGraph NMI** are documented in this file.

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
