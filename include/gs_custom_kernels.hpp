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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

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
    const std::shared_ptr<tt::tt_metal::Buffer>& x_buf,
    const std::shared_ptr<tt::tt_metal::Buffer>& mu_buf,
    const std::shared_ptr<tt::tt_metal::Buffer>& p_buf,
    const std::shared_ptr<tt::tt_metal::Buffer>& out_buf,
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

    add_cb(CBIndex::c_0,  2);          // X streaming double-buffer
    add_cb(CBIndex::c_1,  Kt);         // Persistent corpus mean mu
    add_cb(CBIndex::c_2,  2);          // P_nmi streaming double-buffer
    add_cb(CBIndex::c_3,  1);          // Reduction scaler tile (1.0)
    add_cb(CBIndex::c_24, Kt);         // Centered X_c scratch
    add_cb(CBIndex::c_25, Nt);         // Projected Y scratch
    add_cb(CBIndex::c_26, Nt);         // Y^2 scratch
    add_cb(CBIndex::c_27, 1);          // Inverse L2 norm column tile
    add_cb(CBIndex::c_16, 2);          // Output double-buffer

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
            .compile_args = {uint32_t(CBIndex::c_16)},
        });

    for (const auto& pt : parts) {
        CoreCoord c{pt.core_x, pt.core_y};
        CreateKernel(
            program,
            kernel_root + "/compute/abtt_fused_l2norm_compute.cpp",
            c,
            ComputeConfig{
                .math_fidelity    = MathFidelity::HiFi2,
                .fp32_dest_acc_en = false,
                .math_approx_mode = false,
                .compile_args     = {pt.num_mt, Kt, Nt, eps_bits},
            });

        SetRuntimeArgs(program, reader_id, c, {
            x_buf->address(), mu_buf->address(), p_buf->address(),
            pt.start_mt, pt.num_mt, Kt, Nt
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), pt.start_mt, pt.num_mt, Nt
        });
    }
    return program;
}

// Real tt-metal v0.55.0 Grayskull multicore Program factory for fused Cosine + SFPU Threshold kernel
inline tt::tt_metal::Program build_cosine_topk_program(
    tt::tt_metal::IDevice* dev,
    const std::shared_ptr<tt::tt_metal::Buffer>& q_buf,
    const std::shared_ptr<tt::tt_metal::Buffer>& kt_buf,
    const std::shared_ptr<tt::tt_metal::Buffer>& out_buf,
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
    add_cb(CBIndex::c_0, 2);
    add_cb(CBIndex::c_1, 2);
    add_cb(CBIndex::c_16, 2);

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
            .compile_args = {uint32_t(CBIndex::c_16)},
        });

    for (const auto& pt : parts) {
        CoreCoord c{pt.core_x, pt.core_y};
        CreateKernel(
            program,
            kernel_root + "/compute/cosine_topk_score_compute.cpp",
            c,
            ComputeConfig{
                .math_fidelity    = MathFidelity::HiFi2,
                .fp32_dest_acc_en = false,
                .math_approx_mode = false,
                .compile_args     = {pt.num_mt, Kt, Nt, apply_thresh ? 1u : 0u, neg_tau_bits},
            });
        SetRuntimeArgs(program, reader_id, c, {
            q_buf->address(), kt_buf->address(), pt.start_mt, pt.num_mt, Kt, Nt
        });
        SetRuntimeArgs(program, writer_id, c, {
            out_buf->address(), pt.start_mt, pt.num_mt, Nt
        });
    }
    return program;
}
#endif

} // namespace pgnmi::kernels
