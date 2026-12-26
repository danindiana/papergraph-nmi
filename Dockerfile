# Multi-stage reproducible build for PaperGraph NMI (Rust AVX2/F16C Core + C++20 Custom Kernel Verifier + Python FFI)
FROM rust:1.93-slim-bookworm AS rust-builder
WORKDIR /src
COPY rust/ ./rust/
RUN cd rust && cargo test --workspace && cargo build --release --workspace

FROM debian:bookworm-slim AS cpp-builder
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY include/ ./include/
COPY src/bench_custom_kernels.cpp ./src/
COPY tests/test_adversarial_cpp.cpp ./tests/
RUN g++ -std=c++20 -O3 -Wall -Wextra -Iinclude -o /tmp/bench_custom_kernels src/bench_custom_kernels.cpp -lm \
 && g++ -std=c++20 -O2 -Wall -Wextra -Iinclude -o /tmp/test_adversarial_cpp tests/test_adversarial_cpp.cpp -lm

FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir numpy
WORKDIR /app
COPY --from=rust-builder /src/rust/target/release/pgnmi /usr/local/bin/pgnmi
COPY --from=rust-builder /src/rust/target/release/libpapergraph_nmi.so /app/bin/libpapergraph_nmi.so
COPY --from=cpp-builder /tmp/bench_custom_kernels /usr/local/bin/bench_custom_kernels
COPY --from=cpp-builder /tmp/test_adversarial_cpp /usr/local/bin/test_adversarial_cpp
COPY scripts/pgis_nmi/native_bridge.py /app/scripts/pgis_nmi/native_bridge.py
COPY benchmarks/phase6_discovery_eval.json /app/benchmarks/phase6_discovery_eval.json
ENV PGNMI_NATIVE_LIB=/app/bin/libpapergraph_nmi.so
ENTRYPOINT ["pgnmi"]
CMD ["--help"]
