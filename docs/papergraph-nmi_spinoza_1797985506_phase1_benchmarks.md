# Phase I Precision-Aware Multi-Hardware Encoder Benchmarks

**Session ID:** `papergraph-nmi_spinoza_1797985506`  
**Raw Data:** `benchmarks/phase1_grayskull_results.json`, `benchmarks/phase1_grayskull_v1_dram4d.json`, `benchmarks/phase1_worlock_results.json`, `benchmarks/phase1_spinoza_cpu_results.json`  
**Plots:** `plots/phase1_hardware_throughput_energy.png`, `plots/phase1_precision_and_optimization.png`

---

## 1. Legacy Grayskull Operator Compatibility Matrix (`tt-metal v0.55.0`)

All required BERT transformer encoder and indexing operators were experimentally validated on both physical **Grayskull e150** (`12×9 = 108` cores) and **Grayskull e75** (`11×8 = 88` cores) with zero PCIe AER errors (`aer_total = 0`):

| Operator | `ttnn` C++20 Call | Status on `e150` & `e75` | Key Engineering Note |
|---|---|---|---|
| WordPiece Tokenizer | Pure C++20 `WordPieceTokenizer` | **PASS (8/8 bit-exact)** | Matches HuggingFace `BertTokenizer` across all 3 models |
| Fused Linear + Bias + GELU | `ttnn::linear(..., bias, activation="gelu", CoreGrid)` | **PASS** | Upload bias via `tilize_with_zero_padding([1,1,1,D])`; flatten `x` to `[1,1,B*S,H]` for full-grid multicore |
| Fused QKV Split + Transpose K | `ttnn::experimental::nlp_create_qkv_heads(..., transpose_k_heads=true)` | **PASS** | Expects concatenated `[Q\|K\|V]` channels |
| Attention Scale+Mask+Softmax | `ttnn::scale_mask_softmax(..., numeric_stable=true)` | **PASS** | Requires tiled `[B, 1, 32, S]` additive mask (`0` / `-10000`) |
| Concat Attention Heads | `ttnn::experimental::nlp_concat_heads` | **PASS** | Zero-copy reshape back to `[1, 1, B*S, H]` |
| Fused Residual + LayerNorm | `ttnn::layer_norm(..., residual_input_tensor=x)` | **PASS** | Compact L1 `ROW_MAJOR [1, 1, H/32, 32]` norm weights |
| On-Device Mean/CLS Pooling | `ttnn::matmul(pool_w, x)` + `untilize` + `slice(row 0)` | **PASS** | Cuts PCIe readback by **128×** (`0.16 ms`) |
| Batched Similarity GEMM (`Q @ K^T`) | `ttnn::matmul` (`64 × 16,384 × 384`) | **PASS** | **`4.73 ms`** (`170.1 GFLOP/s`, **`221.5 M pairs/s`**) on `e150` |
| Dim Reduction / ABTT Projection | `ttnn::matmul` (`4,096 × 384 → 128`) | **PASS** | **`1.10 ms`** (`366.4 GFLOP/s`, **`3.73 M vecs/s`**) on `e150` |

---

## 2. Precision-Aware Numerical Fidelity vs. PyTorch FP32 (`e150`, `B=8, S=128`)

| Model | Precision Profile | Mean Cosine vs FP32 | Min Cosine | Mean PCC | Max Pairwise Err | Top-1 Match | Latency (`B=8`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `all-MiniLM-L6-v2` | `bf16_hifi4` | `0.99574` | `0.99408` | `0.99574` | `0.02958` | `8/8` | `5.60 ms` |
| `all-MiniLM-L6-v2` | `bf16_hifi2` | `0.99690` | `0.99573` | `0.99690` | `0.02179` | `8/8` | `5.51 ms` |
| `all-MiniLM-L6-v2` | `mixed_bfp8_ffn` | `0.99677` | `0.99564` | `0.99677` | `0.02216` | `8/8` | `5.23 ms` |
| `all-MiniLM-L6-v2` | **`bfp8_hifi2`** | **`0.99698`** | **`0.99653`** | **`0.99698`** | **`0.01702`** | **`8/8`** | **`5.05 ms`** |
| `all-MiniLM-L6-v2` | `bfp8_lofi` | `0.99061` | `0.98669` | `0.99062` | `0.03785` | `8/8` | `5.19 ms` |
| `e5-small-v2` | `bf16_hifi4` | `0.99722` | `0.99664` | `0.99722` | `0.01242` | `7/8` | `8.39 ms` |
| `e5-small-v2` | **`bfp8_hifi2`** | **`0.99726`** | **`0.99604`** | **`0.99726`** | **`0.02098`** | **`8/8`** | **`8.29 ms`** |
| `e5-small-v2` | `bfp8_lofi` | `0.99311` | `0.99223` | `0.99311` | `0.06341` | `7/8` | `8.02 ms` |
| `bge-small-en-v1.5` | `bf16_hifi4` | `0.99777` | `0.99741` | `0.99777` | `0.02928` | `8/8` | `8.44 ms` |
| `bge-small-en-v1.5` | `mixed_bfp8_ffn` | `0.99831` | `0.99785` | `0.99831` | `0.01308` | `8/8` | `8.27 ms` |
| `bge-small-en-v1.5` | **`bfp8_hifi2`** *(Production)* | **`0.99826`** | **`0.99771`** | **`0.99826`** | **`0.01319`** | `7/8` | **`8.18 ms`** |
| `bge-small-en-v1.5` | `bfp8_lofi` | `0.99520` | `0.99423` | `0.99520` | `0.03510` | `7/8` | `8.17 ms` |

**Takeaway:** `bfp8_hifi2` achieves **>0.997–0.9983 cosine fidelity vs FP32** across all three encoders at full speed; `bfp8_lofi` degrades fidelity slightly (`0.990–0.995`) for `<2%` throughput gain, so **`bfp8_hifi2`** is the clear Pareto winner.

---

## 3. Multi-Hardware Throughput, Latency & Energy Efficiency (`S=128`)

| Hardware Target | Model | Batch / Mode | Throughput (`pass/s`) | p50 Latency | Measured Power | **Energy (`mJ/emb`)** | Est. 456K Corpus Time |
|---|---|---|---:|---:|---:|---:|---:|
| **Dual Grayskull `e150 + e75`** | `all-MiniLM-L6-v2` | `B=32` L1 `bfp8_lofi` | **`4,130.2`** | — | `95.4 W` (`58.7+36.8`) | **`23.11 mJ`** | **`1.8 min`** |
| **Dual Grayskull `e150 + e75`** | `all-MiniLM-L6-v2` | `B=32` L1 `bfp8_hifi2` | **`4,037.3`** | — | `102.3 W` (`60.8+41.6`) | **`25.35 mJ`** | **`1.9 min`** |
| **Dual Grayskull `e150 + e75`** | **`bge-small-en-v1.5`** | **`B=32` L1 `bfp8_hifi2`** | **`2,813.9`** | — | **`109.2 W`** (`67.0+42.2`) | **`38.82 mJ`** | **`2.7 min`** |
| **Dual Grayskull `e150 + e75`** | `e5-small-v2` | `B=32` L1 `bfp8_hifi2` | **`2,798.5`** | — | `108.9 W` (`67.0+41.9`) | **`38.92 mJ`** | **`2.7 min`** |
| Solo Grayskull `e150` | `all-MiniLM-L6-v2` | `B=32` L1 `bfp8_hifi2` | `2,216.8` | `14.3 ms` | `56.5 W` (`33.7°C`) | `25.49 mJ` | `3.4 min` |
| Solo Grayskull `e150` | `all-MiniLM-L6-v2` | `B=32, S=64` L1 | `3,765.0` | `8.3 ms` | `53.0 W` (`33.2°C`) | `14.08 mJ` | `2.0 min` |
| Solo Grayskull `e150` | `bge-small-en-v1.5` | `B=32` L1 `bfp8_hifi2` | `1,713.1` | `18.6 ms` | `65.2 W` (`35.1°C`) | `38.04 mJ` | `4.4 min` |
| Solo Grayskull `e75` | `all-MiniLM-L6-v2` | `B=32` L1 `bfp8_hifi2` | `1,772.9` | `17.9 ms` | **`35.8 W`** (`46.0°C`) | **`20.21 mJ`** | `4.3 min` |
| Solo Grayskull `e75` | `all-MiniLM-L6-v2` | `B=32, S=64` L1 | `3,159.0` | `10.0 ms` | **`27.0 W`** (`46.1°C`) | **`8.55 mJ`** | `2.4 min` |
| Solo Grayskull `e75` | `bge-small-en-v1.5` | `B=32` L1 `bfp8_hifi2` | `1,213.6` | `26.1 ms` | `42.2 W` (`47.3°C`) | **`34.75 mJ`** | `6.3 min` |
| NVIDIA RTX 3080 (`worlock`) | `all-MiniLM-L6-v2` | `B=64` BF16 | `4,047.3` | `7.95 ms` | `169.6 W` | `41.89 mJ` | `1.9 min` |
| NVIDIA RTX 3080 (`worlock`) | `bge-small-en-v1.5` | `B=64` BF16 | `2,783.5` | `15.26 ms` | `246.9 W` | `88.69 mJ` | `2.7 min` |
| NVIDIA RTX 3080 (`worlock`) | `e5-small-v2` | `B=64` BF16 | `2,773.6` | `15.33 ms` | `291.1 W` | `104.95 mJ` | `2.7 min` |
| NVIDIA RTX 5080 (`worlock`) | All 3 models | Live Production | **OOM (Busy)** | — | `100.1 W` | **Only `172 MiB` free VRAM** (active Ollama ingestion!) | N/A |
| AMD Ryzen 7 7700 (`spinoza`) | `all-MiniLM-L6-v2` | `B=64` FP32 | `97.9` | `653.6 ms` | `65.0 W` | `664.00 mJ` | `77.6 min` |
| AMD Ryzen 7 7700 (`spinoza`) | `bge-small-en-v1.5` | `B=64` FP32 | `49.7` | `1,285.5 ms` | `65.0 W` | `1,306.56 mJ` | `152.9 min` |
| AMD Ryzen 9 5950X (`worlock`) | `all-MiniLM-L6-v2` | `B=64` FP32 | `80.0` | `803.3 ms` | `105.0 W` | `1,313.02 mJ` | `95.0 min` |
| AMD Ryzen 9 5950X (`worlock`) | `bge-small-en-v1.5` | `B=64` FP32 | `42.0` | `1,515.3 ms` | `105.0 W` | `2,498.08 mJ` | `181.0 min` |

### Key Phase I Takeaways
1. **Dual Grayskull (`e150 + e75`) outperforms an NVIDIA RTX 3080 on `bge-small-en-v1.5` (`2,813.9` vs `2,783.5 pass/s`) while using `2.28×` less energy per embedding (`38.82` vs `88.69 mJ/emb`)!**
2. **Compared to `worlock`'s 16-core Ryzen 9 5950X CPU:** Dual Grayskull is **`67.0×` faster** and **`64.4×` more energy-efficient** on `bge-small-en-v1.5` (`2.7 min` vs `3.0 hours` for 456K passages).
3. **Live Real-World Validation:** On `worlock`, the `RTX 5080` had only `172 MiB` free VRAM due to continuous Ollama paper ingestion — directly validating the dedicated Tenstorrent Grayskull coprocessor architecture.
4. **Why L1 SRAM Matters (`3.3×` over DRAM at `B=64`):** Keeping `B=32, S=128` inside Grayskull's `108/88 MiB` Tensix L1 SRAM jumped `e150` from `673 → 2,217 pass/s` (`3.3×`) and combined with 2D full-grid flattening jumped Dual Grayskull `bge-small-en-v1.5` from **`257.3 → 2,813.9 pass/s` (`10.9×` speedup!)**.
