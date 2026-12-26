# Contributing to PaperGraph NMI

Thank you for contributing to **PaperGraph NMI**!

## Development Prerequisites
- **Rust:** `rustc 1.87+` & `cargo` (zero external crate dependencies — compiles offline in ~2s)
- **C++20:** `clang++-17` or `g++-12+` (standalone AVX2/F16C mode requires no accelerator SDK; full Grayskull mode requires `tt-metal v0.55.0`)
- **Python:** `python3.10+` with `numpy` (for `scripts/pgis_nmi/native_bridge.py` and benchmark/diagram scripts)

## Local Verification Checklist

```bash
# 1. Rust core + CLI unit tests, strict clippy, and release build
cd rust
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --workspace
cd ..

# 2. C++20 custom-kernel parity & AVX2/F16C verification (standalone, no hardware lock)
make kernels-bench

# 3. Python -> Rust C-ABI FFI parity & benchmark
python3 scripts/pgis_nmi/native_bridge.py

# 4. Regenerate SVG diagrams if you modified scripts/generate_diagrams.py
python3 scripts/generate_diagrams.py
```

## Hardware Safety Rule (Live Grayskull Hosts)
Never open `/dev/tenstorrent/{0,1}` with a second `tt-metal` process while `papergraph-nmi-coprocessor.service` is running. Use `pgnmi health` / `make kernels-bench` for non-disruptive testing, or stop the systemd service before running exclusive silicon benchmarks.
