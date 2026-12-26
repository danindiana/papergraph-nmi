#pragma once
// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — C++20 Host Program Launcher & Tile-Exact Verifier for Custom
// Tenstorrent Grayskull RISC-V Tensix Kernels (kernels/dataflow/* & kernels/compute/*).
//
// Supports two build modes:
//   - PGNMI_WITH_TT_METAL=1 : Links directly against tt-metal v0.55.0 CreateProgram/CreateKernel
//                             for live Dual Grayskull e150 (12x9) + e75 (11x8) execution.
//   - Standalone (default)  : Exposes exact 32x32 BF16 tile-emulated execution for CI &
//                             numerical parity verification without hardware lock contention.

#include "gs_abtt_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#endif

namespace pgnmi::kernels {

struct GridPartition {
    uint32_t core_x = 0;
    uint32_t core_y = 0;
    uint32_t start_mt = 0;
    uint32_t num_mt = 0;
};

// Distribute Mt embedding tile-rows (32 embeddings each) evenly across Grayskull cores
inline std::vector<GridPartition> partition_rows_across_grid(
    uint32_t Mt, uint32_t grid_x, uint32_t grid_y)
{
    std::vector<GridPartition> parts;
    const uint32_t total_cores = grid_x * grid_y;
    if (Mt == 0 || total_cores == 0) return parts;
    const uint32_t base = Mt / total_cores;
    const uint32_t rem  = Mt % total_cores;
    uint32_t cur = 0;
    for (uint32_t idx = 0; idx < total_cores && cur < Mt; ++idx) {
        const uint32_t take = base + (idx < rem ? 1u : 0u);
        if (take == 0) break;
        parts.push_back({idx % grid_x, idx / grid_x, cur, take});
        cur += take;
    }
    return parts;
}

// Tile-exact 32x32 Grayskull BF16 reference mirroring kernels/compute/abtt_fused_l2norm_compute.cpp
inline std::vector<float> abtt_fused_l2norm_tile_ref(
    const float* X,
    uint32_t N,
    uint32_t D,
    const float* mu,
    const float* P_nmi,
    float eps = 1e-10f)
{
    const uint32_t Mt = (N + 31u) / 32u;
    const uint32_t Kt = (D + 31u) / 32u;
    const uint32_t M_pad = Mt * 32u;
    const uint32_t D_pad = Kt * 32u;

    std::vector<float> X_bf16(static_cast<size_t>(M_pad) * D_pad, 0.0f);
    std::vector<float> mu_bf16(D_pad, 0.0f);
    std::vector<float> P_bf16(static_cast<size_t>(D_pad) * D_pad, 0.0f);

    for (uint32_t c = 0; c < D; ++c) mu_bf16[c] = pgnmi::simd::quantize_bf16_rtn(mu[c]);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            const float xv = pgnmi::simd::quantize_bf16_rtn(X[static_cast<size_t>(r) * D + c]);
            X_bf16[static_cast<size_t>(r) * D_pad + c] = pgnmi::simd::quantize_bf16_rtn(xv - mu_bf16[c]);
        }
    }
    for (uint32_t r = 0; r < D; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            P_bf16[static_cast<size_t>(r) * D_pad + c] =
                pgnmi::simd::quantize_bf16_rtn(P_nmi[static_cast<size_t>(r) * D + c]);
        }
    }

    std::vector<float> out(static_cast<size_t>(N) * D, 0.0f);
    std::vector<float> y_row(D_pad, 0.0f);
    for (uint32_t r = 0; r < N; ++r) {
        const float* xc = X_bf16.data() + static_cast<size_t>(r) * D_pad;
        float sq_sum = 0.0f;
        for (uint32_t nt = 0; nt < Kt; ++nt) {
            for (uint32_t c_in = 0; c_in < 32u; ++c_in) {
                const uint32_t col = nt * 32u + c_in;
                // Grayskull HiFi2 FPU accumulates in FP32-like DST register before BF16 pack
                float acc = 0.0f;
                for (uint32_t k = 0; k < D_pad; ++k) {
                    acc += xc[k] * P_bf16[static_cast<size_t>(k) * D_pad + col];
                }
                const float y_q = pgnmi::simd::quantize_bf16_rtn(acc);
                y_row[col] = y_q;
                sq_sum += pgnmi::simd::quantize_bf16_rtn(y_q * y_q);
            }
        }
        const float inv = pgnmi::simd::quantize_bf16_rtn(1.0f / std::sqrt(sq_sum + eps));
        for (uint32_t c = 0; c < D; ++c) {
            out[static_cast<size_t>(r) * D + c] = pgnmi::simd::quantize_bf16_rtn(y_row[c] * inv);
        }
    }
    return out;
}

// Tile-exact Grayskull BF16 reference mirroring kernels/compute/cosine_topk_score_compute.cpp
inline std::vector<float> cosine_topk_score_tile_ref(
    const float* Q, uint32_t M,
    const float* K, uint32_t N,
    uint32_t D,
    bool apply_thresh = true,
    float tau = 0.55f)
{
    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < D; ++k) {
                const float qv = pgnmi::simd::quantize_bf16_rtn(Q[static_cast<size_t>(r) * D + k]);
                const float kv = pgnmi::simd::quantize_bf16_rtn(K[static_cast<size_t>(c) * D + k]);
                acc += qv * kv;
            }
            float s = pgnmi::simd::quantize_bf16_rtn(acc);
            if (apply_thresh) {
                s = pgnmi::simd::quantize_bf16_rtn(s - tau);
                if (s < 0.0f) s = 0.0f;
            }
            out[static_cast<size_t>(r) * N + c] = s;
        }
    }
    return out;
}

// Tile-exact Grayskull BF16 reference mirroring kernels/compute/fused_mean_pool_l2norm_compute.cpp
inline std::vector<float> fused_mean_pool_l2norm_tile_ref(
    const float* H_seq,
    const uint8_t* mask,
    uint32_t B,
    uint32_t S,
    uint32_t H,
    bool cls_pooling = false,
    float eps = 1e-10f)
{
    std::vector<float> out(static_cast<size_t>(B) * H, 0.0f);
    std::vector<float> pooled(H, 0.0f);
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t valid = 0;
        for (uint32_t s = 0; s < S; ++s) {
            if (mask[static_cast<size_t>(b) * S + s]) ++valid;
        }
        if (valid == 0) valid = 1;
        const float inv_v = pgnmi::simd::quantize_bf16_rtn(1.0f / static_cast<float>(valid));
        float sq_sum = 0.0f;
        for (uint32_t h = 0; h < H; ++h) {
            float acc = 0.0f;
            if (cls_pooling) {
                acc = pgnmi::simd::quantize_bf16_rtn(H_seq[(static_cast<size_t>(b) * S) * H + h]);
            } else {
                for (uint32_t s = 0; s < S; ++s) {
                    if (mask[static_cast<size_t>(b) * S + s]) {
                        const float hv = pgnmi::simd::quantize_bf16_rtn(
                            H_seq[(static_cast<size_t>(b) * S + s) * H + h]);
                        acc += hv * inv_v;
                    }
                }
            }
            const float pq = pgnmi::simd::quantize_bf16_rtn(acc);
            pooled[h] = pq;
            sq_sum += pgnmi::simd::quantize_bf16_rtn(pq * pq);
        }
        const float inv_n = pgnmi::simd::quantize_bf16_rtn(1.0f / std::sqrt(sq_sum + eps));
        for (uint32_t h = 0; h < H; ++h) {
            out[static_cast<size_t>(b) * H + h] = pgnmi::simd::quantize_bf16_rtn(pooled[h] * inv_n);
        }
    }
    return out;
}

#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
// Real tt-metal v0.55.0 Grayskull multicore Program factory for our custom RISC-V Tensix kernels
inline tt::tt_metal::Program build_abtt_l2norm_program(
    tt::tt_metal::IDevice* dev,
    const tt::tt_metal::Buffer* x_buf,
    const tt::tt_metal::Buffer* mu_buf,
    const tt::tt_metal::Buffer* p_buf,
    const tt::tt_metal::Buffer* out_buf,
    uint32_t Mt,
    uint32_t Kt,
    uint32_t Nt,
    const std::string& kernel_root = "kernels",
    float eps = 1e-10f)
{
    using namespace tt;
    using namespace tt::tt_metal;

    Program program = CreateProgram();
    const auto grid = dev->compute_with_storage_grid_size();
    const auto parts = partition_rows_across_grid(Mt, grid.x, grid.y);

    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(parts.size());
    for (const auto& pt : parts) {
        active_ranges.emplace_back(CoreCoord{pt.core_x, pt.core_y}, CoreCoord{pt.core_x, pt.core_y});
    }
    CoreRangeSet cores(active_ranges);

    constexpr uint32_t tile_bytes = sizeof(bfloat16) * constants::TILE_HEIGHT * constants::TILE_WIDTH;
    auto add_cb = [&](CBIndex idx, uint32_t num_tiles) {
        CircularBufferConfig cfg(num_tiles * tile_bytes, {{idx, DataFormat::Float16_b}});
        cfg.set_page_size(idx, tile_bytes);
        CreateCircularBuffer(program, cores, cfg);
    };

    // L1-resident P_nmi cache when Kt * Nt <= 256 (e.g., D=384 -> 144 tiles = 288 KB in L1!)
    const uint32_t cache_p = (static_cast<uint64_t>(Kt) * Nt <= 256u) ? 1u : 0u;
    const uint32_t p_cb_tiles = cache_p ? (Kt * Nt) : 8u;

    // 8 contiguous CBs (CB0..CB7 — zero non-contiguous CB dispatch warnings!)
    add_cb(CBIndex::c_0, Kt);          // X row burst
    add_cb(CBIndex::c_1, Kt);          // Persistent corpus mean mu
    add_cb(CBIndex::c_2, p_cb_tiles);  // Persistent P_nmi [Kt*Nt] or 8-tile stream
    add_cb(CBIndex::c_3, 1);           // Reduction scaler tile (1.0)
    add_cb(CBIndex::c_4, Kt);          // Centered X_c scratch
    add_cb(CBIndex::c_5, Nt);          // Projected Y scratch
    add_cb(CBIndex::c_6, Nt + 1u);     // Y^2 scratch -> reused for inv_norm [1]
    add_cb(CBIndex::c_7, 8);           // Output double-buffer (2 x BLOCK=4)

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps, sizeof(eps_bits));

    KernelHandle reader_id = CreateKernel(
        program,
        kernel_root + "/dataflow/reader_abtt_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_1,
            .noc          = NOC::RISCV_1_default,
            .compile_args = {
                uint32_t(CBIndex::c_0),
                uint32_t(CBIndex::c_1),
                uint32_t(CBIndex::c_2),
                uint32_t(CBIndex::c_3),
            },
        });

    KernelHandle writer_id = CreateKernel(
        program,
        kernel_root + "/dataflow/writer_abtt_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_0,
            .noc          = NOC::RISCV_0_default,
            .compile_args = {uint32_t(CBIndex::c_7), 4u},
        });

    // Single CreateKernel across all cores (eliminates 108x redundant TRISC JIT compilation!)
    KernelHandle compute_id = CreateKernel(
        program,
        kernel_root + "/compute/abtt_fused_l2norm_compute.cpp",
        cores,
        ComputeConfig{
            .math_fidelity    = MathFidelity::HiFi4,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
        });

    for (const auto& pt : parts) {
        CoreCoord c{pt.core_x, pt.core_y};
        SetRuntimeArgs(program, reader_id, c, {
            x_buf->address(), mu_buf->address(), p_buf->address(),
            pt.start_mt, pt.num_mt, Kt, Nt, cache_p
        });
        SetRuntimeArgs(program, compute_id, c, {
            pt.num_mt, Kt, Nt, eps_bits, cache_p
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), pt.start_mt, pt.num_mt, Nt, 0u, Nt
        });
    }
    return program;
}

// Real tt-metal v0.55.0 Grayskull multicore Program factory for fused Cosine + SFPU Threshold kernel
inline tt::tt_metal::Program build_cosine_topk_program(
    tt::tt_metal::IDevice* dev,
    const tt::tt_metal::Buffer* q_buf,
    const tt::tt_metal::Buffer* kt_buf,
    const tt::tt_metal::Buffer* out_buf,
    uint32_t Mt,
    uint32_t Kt,
    uint32_t Nt,
    bool apply_thresh = true,
    float tau = 0.55f,
    const std::string& kernel_root = "kernels")
{
    using namespace tt;
    using namespace tt::tt_metal;

    Program program = CreateProgram();
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t total_cores = grid.x * grid.y;

    // 2D (Mt x Nt) core partitioning: when Mt < total_cores, split Nt across cores
    // so all 96-108 cores (e150) / 64-88 cores (e75) stay saturated simultaneously!
    struct TileWork2D {
        uint32_t core_x, core_y;
        uint32_t start_mt, num_mt;
        uint32_t start_nt, num_nt;
    };
    std::vector<TileWork2D> work;
    if (Mt > 0 && Nt > 0 && total_cores > 0) {
        if (Mt < total_cores) {
            const uint32_t n_splits = std::min(Nt, std::max(1u, total_cores / Mt));
            const uint32_t base_n   = Nt / n_splits;
            const uint32_t rem_n    = Nt % n_splits;
            uint32_t cidx = 0;
            for (uint32_t mt = 0; mt < Mt; ++mt) {
                uint32_t cur_n = 0;
                for (uint32_t s = 0; s < n_splits && cur_n < Nt; ++s) {
                    const uint32_t take_n = base_n + (s < rem_n ? 1u : 0u);
                    if (take_n == 0) break;
                    work.push_back({static_cast<uint32_t>(cidx % grid.x), static_cast<uint32_t>(cidx / grid.x), mt, 1u, cur_n, take_n});
                    cur_n += take_n;
                    ++cidx;
                }
            }
        } else {
            const auto parts = partition_rows_across_grid(Mt, grid.x, grid.y);
            for (const auto& pt : parts) {
                work.push_back({pt.core_x, pt.core_y, pt.start_mt, pt.num_mt, 0u, Nt});
            }
        }
    }

    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(work.size());
    for (const auto& w : work) {
        active_ranges.emplace_back(CoreCoord{w.core_x, w.core_y}, CoreCoord{w.core_x, w.core_y});
    }
    CoreRangeSet cores(active_ranges);

    constexpr uint32_t tile_bytes = sizeof(bfloat16) * constants::TILE_HEIGHT * constants::TILE_WIDTH;
    auto add_cb = [&](CBIndex idx, uint32_t num_tiles) {
        CircularBufferConfig cfg(num_tiles * tile_bytes, {{idx, DataFormat::Float16_b}});
        cfg.set_page_size(idx, tile_bytes);
        CreateCircularBuffer(program, cores, cfg);
    };
    // 3 contiguous CBs (CB0=Q row cache [Kt], CB1=K^T stream [16], CB2=Out stream [16])
    add_cb(CBIndex::c_0, Kt); // L1-resident Q row cache (Nt x DRAM traffic reduction!)
    add_cb(CBIndex::c_1, 16); // Double-buffered 2 x BN=8 K^T stream
    add_cb(CBIndex::c_2, 16); // Double-buffered 2 x BN=8 output stream

    float neg_tau = -tau;
    uint32_t neg_tau_bits = 0;
    std::memcpy(&neg_tau_bits, &neg_tau, sizeof(neg_tau_bits));

    KernelHandle reader_id = CreateKernel(
        program,
        kernel_root + "/dataflow/reader_cosine_topk.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_1,
            .noc          = NOC::RISCV_1_default,
            .compile_args = {uint32_t(CBIndex::c_0), uint32_t(CBIndex::c_1)},
        });

    KernelHandle writer_id = CreateKernel(
        program,
        kernel_root + "/dataflow/writer_abtt_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_0,
            .noc          = NOC::RISCV_0_default,
            .compile_args = {uint32_t(CBIndex::c_2), 8u},
        });

    // Single CreateKernel across all cores (eliminates 108x redundant TRISC JIT compilation!)
    KernelHandle compute_id = CreateKernel(
        program,
        kernel_root + "/compute/cosine_topk_score_compute.cpp",
        cores,
        ComputeConfig{
            .math_fidelity    = MathFidelity::HiFi4,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
        });

    for (const auto& w : work) {
        CoreCoord c{w.core_x, w.core_y};
        SetRuntimeArgs(program, reader_id, c, {
            q_buf->address(), kt_buf->address(), w.start_mt, w.num_mt, Kt, Nt, w.start_nt, w.num_nt
        });
        SetRuntimeArgs(program, compute_id, c, {
            w.num_mt, Kt, w.num_nt, apply_thresh ? 1u : 0u, neg_tau_bits
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), w.start_mt, w.num_mt, Nt, w.start_nt, w.num_nt
        });
    }
    return program;
}

// Real tt-metal v0.55.0 Grayskull multicore Program factory for Fused Masked Mean/CLS Pool + L2Norm
// Distributes B sequences across up to 108 (e150) / 88 (e75) cores in a single L1 pass (CB0..CB6).
inline tt::tt_metal::Program build_mean_pool_l2norm_program(
    tt::tt_metal::IDevice* dev,
    const tt::tt_metal::Buffer* pool_w_buf,
    const tt::tt_metal::Buffer* hseq_buf,
    const tt::tt_metal::Buffer* out_buf,
    uint32_t B,
    uint32_t St,
    uint32_t Ht,
    bool pw_is_dram = true,
    bool hs_is_dram = true,
    const std::string& kernel_root = "kernels",
    float eps = 1e-10f)
{
    using namespace tt;
    using namespace tt::tt_metal;

    Program program = CreateProgram();
    const auto grid = dev->compute_with_storage_grid_size();
    const auto parts = partition_rows_across_grid(B, grid.x, grid.y);

    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(parts.size());
    for (const auto& pt : parts) {
        active_ranges.emplace_back(CoreCoord{pt.core_x, pt.core_y}, CoreCoord{pt.core_x, pt.core_y});
    }
    CoreRangeSet cores(active_ranges);

    constexpr uint32_t tile_bytes = sizeof(bfloat16) * constants::TILE_HEIGHT * constants::TILE_WIDTH;
    auto add_cb = [&](CBIndex idx, uint32_t num_tiles) {
        CircularBufferConfig cfg(num_tiles * tile_bytes, {{idx, DataFormat::Float16_b}});
        cfg.set_page_size(idx, tile_bytes);
        CreateCircularBuffer(program, cores, cfg);
    };

    // 7 contiguous CBs (CB0..CB6): dedicated CB5 inv_norm prevents wraparound on multi-batch cores!
    add_cb(CBIndex::c_0, St);      // pool_w [1, St]
    add_cb(CBIndex::c_1, 8u);      // hseq column strip double-buffer (2 x BLOCK=4)
    add_cb(CBIndex::c_2, 1u);      // 1.0f reduction scaler
    add_cb(CBIndex::c_3, Ht);      // pooled [Ht]
    add_cb(CBIndex::c_4, Ht);      // pooled^2 [Ht]
    add_cb(CBIndex::c_5, 2u);      // inv_norm [1] double-buffered
    add_cb(CBIndex::c_6, 8u);      // out [Ht] double-buffer (2 x BLOCK=4)

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps, sizeof(eps_bits));

    KernelHandle reader_id = CreateKernel(
        program,
        kernel_root + "/dataflow/reader_mean_pool_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_1,
            .noc          = NOC::RISCV_1_default,
            .compile_args = {
                uint32_t(CBIndex::c_0),
                uint32_t(CBIndex::c_1),
                uint32_t(CBIndex::c_2),
                pw_is_dram ? 1u : 0u,
                hs_is_dram ? 1u : 0u,
            },
        });

    KernelHandle writer_id = CreateKernel(
        program,
        kernel_root + "/dataflow/writer_abtt_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_0,
            .noc          = NOC::RISCV_0_default,
            .compile_args = {uint32_t(CBIndex::c_6), 4u},
        });

    KernelHandle compute_id = CreateKernel(
        program,
        kernel_root + "/compute/fused_mean_pool_l2norm_compute.cpp",
        cores,
        ComputeConfig{
            .math_fidelity    = MathFidelity::HiFi4,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
        });

    for (const auto& pt : parts) {
        CoreCoord c{pt.core_x, pt.core_y};
        SetRuntimeArgs(program, reader_id, c, {
            pool_w_buf->address(), hseq_buf->address(), pt.start_mt, pt.num_mt, St, Ht
        });
        SetRuntimeArgs(program, compute_id, c, {
            pt.num_mt, St, Ht, eps_bits
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), pt.start_mt, pt.num_mt, Ht, 0u, Ht
        });
    }
    return program;
}
#endif

// ============================================================================
// Kernel #4: 392-RV32I 1-Bit RaBitQ / Binary-Quantized Hamming Top-K Engine
// Refactors Ascend-RaBitQ (arXiv:2605.16007) & RaBitQCache (arXiv:2606.31519).
// 32x code compression vs FP32 (384 dims -> 12 uint32_t = 48 B + 16 B meta = 64 B).
// Packed entry format: (hamming_dist << 23) | (doc_id & 0x7FFFFF).
// ============================================================================
static constexpr uint32_t RABITQ_PAGE_BYTES    = 4096u;
static constexpr uint32_t RABITQ_DOCS_PER_PAGE = 64u;
static constexpr uint32_t RABITQ_WORDS_PER_DOC = 16u;
static constexpr uint32_t RABITQ_CODE_WORDS    = 12u; // 384 bits
static constexpr uint32_t RABITQ_TOPK_K        = 16u;
static constexpr uint32_t RABITQ_MAX_QUERIES   = 64u;
static constexpr uint32_t RABITQ_SENTINEL      = 0xFFFFFFFFu;

struct RaBitQHit {
    uint32_t doc_id = 0;
    uint32_t hamming_dist = 384;
    float est_cosine = -1.0f;
};

// Quantize a 384-dim float embedding into 16 uint32_t (64 B):
//   words[0..11]: 384-bit sign code (bit=1 iff v >= 0)
//   words[12]:    doc_id
//   words[13]:    popcount of binary code (for asymmetric RaBitQ rescaling)
//   words[14]:    L2 norm bits (float)
//   words[15]:    <x, x_bar> inner product bits (float, RaBitQ rescale factor)
inline void rabitq_quantize_384(const float* v, uint32_t doc_id, uint32_t* out16) {
    for (uint32_t w = 0; w < RABITQ_WORDS_PER_DOC; ++w) out16[w] = 0u;
    double norm2 = 0.0;
    double dot_bar = 0.0;
    uint32_t pop = 0u;
    constexpr double inv_sqrt_d = 1.0 / 19.595917942265423; // 1 / sqrt(384)
    for (uint32_t i = 0; i < 384u; ++i) {
        const float val = std::isfinite(v[i]) ? v[i] : 0.0f;
        norm2 += static_cast<double>(val) * val;
        if (val >= 0.0f) {
            out16[i >> 5] |= (1u << (i & 31u));
            ++pop;
            dot_bar += static_cast<double>(val) * inv_sqrt_d;
        } else {
            dot_bar -= static_cast<double>(val) * inv_sqrt_d;
        }
    }
    const float norm_f = static_cast<float>(std::sqrt(norm2));
    const float dot_f  = static_cast<float>(dot_bar);
    out16[12] = doc_id;
    out16[13] = pop;
    std::memcpy(&out16[14], &norm_f, sizeof(float));
    std::memcpy(&out16[15], &dot_f, sizeof(float));
}

// Pack N x 384 float embeddings into page-aligned 4096 B DRAM corpus words (64 docs/page)
inline std::vector<uint32_t> rabitq_pack_corpus_384(const float* X, uint32_t N) {
    const uint32_t num_pages = (N + RABITQ_DOCS_PER_PAGE - 1u) / RABITQ_DOCS_PER_PAGE;
    std::vector<uint32_t> packed(static_cast<size_t>(num_pages) * (RABITQ_PAGE_BYTES / 4u), 0u);
    for (uint32_t i = 0; i < N; ++i) {
        rabitq_quantize_384(X + static_cast<size_t>(i) * 384u, i,
                            packed.data() + static_cast<size_t>(i) * RABITQ_WORDS_PER_DOC);
    }
    return packed;
}

// Exact CPU reference for 384-bit Hamming Top-K (100% bit-exact match with RV32I CSA kernel)
inline std::vector<uint32_t> rabitq_hamming_topk_cpu_ref(
    const uint32_t* queries_packed,
    uint32_t Q,
    const uint32_t* corpus_packed,
    uint32_t N)
{
    const uint32_t q_clamped = std::min(Q, RABITQ_MAX_QUERIES);
    std::vector<uint32_t> result(static_cast<size_t>(q_clamped) * RABITQ_TOPK_K, RABITQ_SENTINEL);
    for (uint32_t q = 0; q < q_clamped; ++q) {
        const uint32_t* qp = queries_packed + static_cast<size_t>(q) * RABITQ_WORDS_PER_DOC;
        uint32_t* topk = result.data() + static_cast<size_t>(q) * RABITQ_TOPK_K;
        uint32_t worst_val = RABITQ_SENTINEL;
        uint32_t worst_idx = 0u;
        for (uint32_t d = 0; d < N; ++d) {
            const uint32_t* dp = corpus_packed + static_cast<size_t>(d) * RABITQ_WORDS_PER_DOC;
            uint32_t dist = 0u;
            for (uint32_t w = 0; w < RABITQ_CODE_WORDS; ++w) {
                dist += static_cast<uint32_t>(__builtin_popcount(qp[w] ^ dp[w]));
            }
            const uint32_t cand = (dist << 23) | (d & 0x7FFFFFu);
            if (cand < worst_val) {
                topk[worst_idx] = cand;
                worst_val = topk[0];
                worst_idx = 0u;
                for (uint32_t k = 1u; k < RABITQ_TOPK_K; ++k) {
                    if (topk[k] > worst_val) {
                        worst_val = topk[k];
                        worst_idx = k;
                    }
                }
            }
        }
        std::sort(topk, topk + RABITQ_TOPK_K);
    }
    return result;
}

// Merge W worker local Top-K output pages (each 1024 uint32_t = 4096 B) into exact global Top-K
inline std::vector<uint32_t> rabitq_merge_worker_topk(
    const uint32_t* worker_pages,
    uint32_t num_workers,
    uint32_t Q)
{
    const uint32_t q_clamped = std::min(Q, RABITQ_MAX_QUERIES);
    std::vector<uint32_t> global(static_cast<size_t>(q_clamped) * RABITQ_TOPK_K, RABITQ_SENTINEL);
    std::vector<uint32_t> cands;
    cands.reserve(static_cast<size_t>(num_workers) * RABITQ_TOPK_K);
    for (uint32_t q = 0; q < q_clamped; ++q) {
        cands.clear();
        for (uint32_t w = 0; w < num_workers; ++w) {
            const uint32_t* wp = worker_pages + static_cast<size_t>(w) * 1024u
                                              + static_cast<size_t>(q) * RABITQ_TOPK_K;
            for (uint32_t k = 0; k < RABITQ_TOPK_K; ++k) {
                if (wp[k] != RABITQ_SENTINEL) cands.push_back(wp[k]);
            }
        }
        const size_t take = std::min<size_t>(RABITQ_TOPK_K, cands.size());
        if (take > 0) {
            std::partial_sort(cands.begin(), cands.begin() + take, cands.end());
            for (size_t k = 0; k < take; ++k) {
                global[static_cast<size_t>(q) * RABITQ_TOPK_K + k] = cands[k];
            }
        }
    }
    return global;
}

inline RaBitQHit rabitq_unpack_hit(uint32_t packed) {
    const uint32_t dist = packed >> 23;
    const uint32_t id   = packed & 0x7FFFFFu;
    // Unbiased angular cosine estimator from 1-bit Hamming distance: cos(pi * dist / D)
    const float cos_est = std::cos(3.14159265358979323846f * (static_cast<float>(dist) / 384.0f));
    return {id, dist, cos_est};
}

#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
struct RaBitQProgramHandle {
    tt::tt_metal::Program program;
    uint32_t active_workers = 0;
};

// Build Dual-RISC-V (BRISC + NCRISC = 216 RV32I cores on e150, 176 RV32I cores on e75)
// 1-Bit RaBitQ Hamming Top-K Program. Returns program + exact active_workers count.
inline RaBitQProgramHandle build_rabitq_hamming_program(
    tt::tt_metal::IDevice* dev,
    const tt::tt_metal::Buffer* query_buf,
    const tt::tt_metal::Buffer* corpus_buf,
    const tt::tt_metal::Buffer* out_buf,
    uint32_t num_queries,
    uint32_t num_pages,
    uint32_t total_docs,
    const std::string& kernel_root = "kernels")
{
    using namespace tt;
    using namespace tt::tt_metal;

    RaBitQProgramHandle handle{CreateProgram(), 0u};
    const auto grid = dev->compute_with_storage_grid_size();
    const uint32_t total_tensix = grid.x * grid.y;
    const uint32_t max_workers  = total_tensix * 2u; // BRISC + NCRISC per Tensix tile!
    const uint32_t active_w     = std::min(num_pages, max_workers);
    if (active_w == 0u || num_queries == 0u) return handle;
    handle.active_workers = active_w;

    const uint32_t active_tensix = (active_w + 1u) / 2u;
    std::vector<CoreRange> brisc_ranges, ncrisc_ranges;
    brisc_ranges.reserve(active_tensix);
    ncrisc_ranges.reserve(active_tensix);
    for (uint32_t idx = 0; idx < active_tensix; ++idx) {
        CoreCoord c{idx % grid.x, idx / grid.x};
        brisc_ranges.emplace_back(c, c);
        if (idx * 2u + 1u < active_w) ncrisc_ranges.emplace_back(c, c);
    }
    CoreRangeSet all_cores(brisc_ranges);
    CoreRangeSet ncrisc_cores(ncrisc_ranges);

    auto add_raw_cb = [&](const CoreRangeSet& cs, CBIndex idx, uint32_t pages) {
        CircularBufferConfig cfg(pages * RABITQ_PAGE_BYTES, {{idx, DataFormat::RawUInt32}});
        cfg.set_page_size(idx, RABITQ_PAGE_BYTES);
        CreateCircularBuffer(handle.program, cs, cfg);
    };

    // 6 contiguous CBs (CB0..CB5): independent L1 workspaces for BRISC (even) & NCRISC (odd)
    add_raw_cb(all_cores, CBIndex::c_0, 2u); // BRISC query + worst_val/worst_idx scratch
    add_raw_cb(all_cores, CBIndex::c_1, 2u); // NCRISC query + worst_val/worst_idx scratch
    add_raw_cb(all_cores, CBIndex::c_2, 2u); // BRISC double-buffered doc pages
    add_raw_cb(all_cores, CBIndex::c_3, 2u); // NCRISC double-buffered doc pages
    add_raw_cb(all_cores, CBIndex::c_4, 1u); // BRISC local Top-K output page
    add_raw_cb(all_cores, CBIndex::c_5, 1u); // NCRISC local Top-K output page

    KernelHandle brisc_id = CreateKernel(
        handle.program,
        kernel_root + "/dataflow/rabitq_hamming_topk_rv32.cpp",
        all_cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_0,
            .noc          = NOC::RISCV_0_default,
            .compile_args = {uint32_t(CBIndex::c_0), uint32_t(CBIndex::c_2), uint32_t(CBIndex::c_4)},
        });

    KernelHandle ncrisc_id = 0;
    if (!ncrisc_ranges.empty()) {
        ncrisc_id = CreateKernel(
            handle.program,
            kernel_root + "/dataflow/rabitq_hamming_topk_rv32.cpp",
            ncrisc_cores,
            DataMovementConfig{
                .processor    = DataMovementProcessor::RISCV_1,
                .noc          = NOC::RISCV_1_default,
                .compile_args = {uint32_t(CBIndex::c_1), uint32_t(CBIndex::c_3), uint32_t(CBIndex::c_5)},
            });
    }

    const uint32_t base_p = num_pages / active_w;
    const uint32_t rem_p  = num_pages % active_w;
    uint32_t cur_page = 0u;
    for (uint32_t w = 0u; w < active_w; ++w) {
        const uint32_t take = base_p + (w < rem_p ? 1u : 0u);
        const uint32_t tidx = w >> 1;
        CoreCoord c{tidx % grid.x, tidx / grid.x};
        const bool is_ncrisc = (w & 1u) != 0u;
        SetRuntimeArgs(handle.program, is_ncrisc ? ncrisc_id : brisc_id, c, {
            query_buf->address(),
            corpus_buf->address(),
            out_buf->address(),
            num_queries,
            cur_page,
            take,
            w,
            total_docs,
        });
        cur_page += take;
    }
    return handle;
}
#endif

// ============================================================================
// Kernel #5: Single-Pass Fused L1 4-Hop Citation-Graph PPR Diffusion + L2-Norm
//   H^{(k+1)} = (1 - alpha) * A @ H^{(k)} + alpha * H^{(0)},  H_out = L2Norm(H^{(K)})
//   Fuses 48 FPU MatMuls + 170+ FPU/SFPU ops per 32-paper cluster in L1 SRAM!
// ============================================================================
inline std::vector<float> graph_ppr_diffuse_cpu_ref(
    const float* A_clusters,  // [num_clusters, 32, 32]
    const float* H0_clusters, // [num_clusters, 32, D]
    uint32_t num_clusters,
    uint32_t D,
    uint32_t num_hops = 4u,
    float alpha = 0.20f,
    float eps = 1e-10f)
{
    const size_t total = static_cast<size_t>(num_clusters) * 32u * D;
    std::vector<float> out(total, 0.0f);
    if (num_clusters == 0u || D == 0u) return out;
    if (!std::isfinite(alpha) || alpha <= 0.0f || alpha >= 1.0f) alpha = 0.20f;
    std::vector<double> h_cur(static_cast<size_t>(32u) * D), h_nxt(static_cast<size_t>(32u) * D);
    for (uint32_t c = 0u; c < num_clusters; ++c) {
        const float* A  = A_clusters  + static_cast<size_t>(c) * 1024u;
        const float* H0 = H0_clusters + static_cast<size_t>(c) * 32u * D;
        for (size_t i = 0; i < static_cast<size_t>(32u) * D; ++i) {
            h_cur[i] = std::isfinite(H0[i]) ? static_cast<double>(H0[i]) : 0.0;
        }
        for (uint32_t hop = 0u; hop < num_hops; ++hop) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                for (uint32_t d = 0u; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        double av = std::isfinite(A[r * 32u + k]) ? static_cast<double>(A[r * 32u + k]) : 0.0;
                        acc += av * h_cur[static_cast<size_t>(k) * D + d];
                    }
                    double h0v = std::isfinite(H0[static_cast<size_t>(r) * D + d])
                                 ? static_cast<double>(H0[static_cast<size_t>(r) * D + d]) : 0.0;
                    h_nxt[static_cast<size_t>(r) * D + d] = (1.0 - alpha) * acc + alpha * h0v;
                }
            }
            h_cur.swap(h_nxt);
        }
        float* dst = out.data() + static_cast<size_t>(c) * 32u * D;
        for (uint32_t r = 0u; r < 32u; ++r) {
            double sq = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double v = h_cur[static_cast<size_t>(r) * D + d];
                sq += v * v;
            }
            double inv = 1.0 / std::sqrt(sq + static_cast<double>(eps));
            for (uint32_t d = 0u; d < D; ++d) {
                dst[static_cast<size_t>(r) * D + d] =
                    static_cast<float>(h_cur[static_cast<size_t>(r) * D + d] * inv);
            }
        }
    }
    return out;
}

#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
inline tt::tt_metal::Program build_graph_ppr_diffuse_program(
    tt::tt_metal::IDevice* dev,
    const tt::tt_metal::Buffer* a_buf,
    const tt::tt_metal::Buffer* h0_buf,
    const tt::tt_metal::Buffer* out_buf,
    uint32_t num_clusters,
    uint32_t Kt,
    uint32_t num_hops = 4u,
    float alpha = 0.20f,
    float eps = 1e-10f,
    const std::string& kernel_root = "kernels")
{
    using namespace tt;
    using namespace tt::tt_metal;

    Program program = CreateProgram();
    const auto grid = dev->compute_with_storage_grid_size();
    const auto parts = partition_rows_across_grid(num_clusters, grid.x, grid.y);

    std::vector<CoreRange> active_ranges;
    active_ranges.reserve(parts.size());
    for (const auto& pt : parts) {
        active_ranges.emplace_back(CoreCoord{pt.core_x, pt.core_y}, CoreCoord{pt.core_x, pt.core_y});
    }
    CoreRangeSet cores(active_ranges);

    constexpr uint32_t tile_bytes = sizeof(bfloat16) * constants::TILE_HEIGHT * constants::TILE_WIDTH;
    auto add_cb = [&](CBIndex idx, uint32_t num_tiles) {
        CircularBufferConfig cfg(num_tiles * tile_bytes, {{idx, DataFormat::Float16_b}});
        cfg.set_page_size(idx, tile_bytes);
        CreateCircularBuffer(program, cores, cfg);
    };

    // 8 contiguous CBs (CB0..CB7): ~120 KB/core for Kt=12 (D=384)
    add_cb(CBIndex::c_0, 2u);      // Cluster adjacency A
    add_cb(CBIndex::c_1, 2u * Kt); // Initial embeddings H0
    add_cb(CBIndex::c_2, 1u);      // Persistent 1.0f scaler
    add_cb(CBIndex::c_3, Kt);      // Ping H_a
    add_cb(CBIndex::c_4, Kt);      // Pong H_b
    add_cb(CBIndex::c_5, Kt);      // H_final^2
    add_cb(CBIndex::c_6, 2u);      // inv_norm
    add_cb(CBIndex::c_7, 8u);      // Output stream (2 x BLOCK=4)

    float ratio = (1.0f - alpha) / alpha;
    uint32_t alpha_bits = 0, ratio_bits = 0, eps_bits = 0;
    std::memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    std::memcpy(&ratio_bits, &ratio, sizeof(ratio_bits));
    std::memcpy(&eps_bits,   &eps,   sizeof(eps_bits));

    KernelHandle reader_id = CreateKernel(
        program,
        kernel_root + "/dataflow/reader_graph_ppr_diffuse.cpp",
        cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc       = NOC::RISCV_1_default,
        });

    KernelHandle writer_id = CreateKernel(
        program,
        kernel_root + "/dataflow/writer_abtt_l2norm.cpp",
        cores,
        DataMovementConfig{
            .processor    = DataMovementProcessor::RISCV_0,
            .noc          = NOC::RISCV_0_default,
            .compile_args = {uint32_t(CBIndex::c_7), 4u},
        });

    KernelHandle compute_id = CreateKernel(
        program,
        kernel_root + "/compute/graph_ppr_diffuse_compute.cpp",
        cores,
        ComputeConfig{
            .math_fidelity    = MathFidelity::HiFi4,
            .fp32_dest_acc_en = false,
            .math_approx_mode = false,
        });

    for (const auto& pt : parts) {
        CoreCoord c{pt.core_x, pt.core_y};
        SetRuntimeArgs(program, reader_id, c, {
            a_buf->address(), h0_buf->address(), pt.start_mt, pt.num_mt, Kt
        });
        SetRuntimeArgs(program, compute_id, c, {
            pt.num_mt, Kt, num_hops, alpha_bits, ratio_bits, eps_bits
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), pt.start_mt, pt.num_mt, Kt, 0u, Kt
        });
    }
    return program;
}
#endif

} // namespace pgnmi::kernels
