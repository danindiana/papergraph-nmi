// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — Kernel #5: Single-Pass Fused L1 4-Hop Citation-Graph PPR Diffusion + L2-Norm
//   Compute (TRISC / HiFi4, 8 Contiguous CBs CB0..CB7, ZERO DRAM Intermediates!)
//
// Per 32-paper citation cluster (A [32,32], H0 [32, 384]):
//   H_cur = H0
//   For hop = 0..num_hops-1 (default 4 hops, alpha = 0.20):
//     H_next = alpha * (H0 + ((1 - alpha) / alpha) * (A @ H_cur))   [zero-spill factored DST!]
//   Finally:
//     H_out  = H_final * rsqrt(row_sum(H_final^2) + eps)            [fused L2 unit-norm!]
//
// Eliminates ALL 4 graph-diffusion DRAM passes + L2-norm DRAM pass (48 FPU MatMuls +
// 170+ FPU/SFPU ops fused in ONE launch with strict single-mm_init TRISC sync discipline!).

#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_clusters   = get_arg_val<uint32_t>(0);
    const uint32_t Kt             = get_arg_val<uint32_t>(1); // 12 for D=384
    const uint32_t num_hops       = get_arg_val<uint32_t>(2); // e.g. 4
    const uint32_t alpha_bits     = get_arg_val<uint32_t>(3); // alpha (e.g. 0.20f)
    const uint32_t ratio_bits     = get_arg_val<uint32_t>(4); // (1.0f - alpha) / alpha (e.g. 4.0f)
    const uint32_t eps_bits       = get_arg_val<uint32_t>(5); // 1e-10f
    if (num_clusters == 0u || Kt == 0u || num_hops == 0u) return;

    constexpr uint32_t cb_a       = tt::CBIndex::c_0; // Cluster adjacency A [2]
    constexpr uint32_t cb_h0      = tt::CBIndex::c_1; // Initial embeddings H0 [2*Kt]
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_2; // Persistent 1.0f scaler [1]
    constexpr uint32_t cb_ha      = tt::CBIndex::c_3; // Ping buffer H_a [Kt]
    constexpr uint32_t cb_hb      = tt::CBIndex::c_4; // Pong buffer H_b [Kt]
    constexpr uint32_t cb_sq      = tt::CBIndex::c_5; // H_final^2 [Kt]
    constexpr uint32_t cb_invnorm = tt::CBIndex::c_6; // inv_norm [2]
    constexpr uint32_t cb_out     = tt::CBIndex::c_7; // Output unit-norm diffused embeddings [8]
    constexpr uint32_t BLOCK      = 4u;

    cb_wait_front(cb_scaler, 1u);
    mm_init(cb_a, cb_h0, cb_out, 0);

    for (uint32_t c = 0u; c < num_clusters; ++c) {
        cb_wait_front(cb_a, 1u);
        cb_wait_front(cb_h0, Kt);

        // ====================================================================
        // Stages 1..num_hops: Multi-Hop Personalized PageRank Diffusion in L1!
        //   Hop 0 reads H0 -> writes CB3 (H_a)
        //   Hop 1 reads CB3 -> writes CB4 (H_b)
        //   Hop 2 reads CB4 -> writes CB3 (H_a)
        //   Hop 3 reads CB3 -> writes CB4 (H_b)
        // ====================================================================
        uint32_t cur_cb = cb_h0;
        for (uint32_t hop = 0u; hop < num_hops; ++hop) {
            const uint32_t dst_cb = (hop & 1u) ? cb_hb : cb_ha;
            if (hop > 0u) cb_wait_front(cur_cb, Kt);

            for (uint32_t kt = 0u; kt < Kt; kt += BLOCK) {
                const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
                cb_reserve_back(dst_cb, b);
                tile_regs_acquire();
                mm_init_short(cb_a, cur_cb, 0);
                for (uint32_t j = 0u; j < b; ++j) {
                    matmul_tiles(cb_a, cur_cb, 0, kt + j, j, 0);
                }
                binop_with_scalar_tile_init();
                for (uint32_t j = 0u; j < b; ++j) {
                    mul_unary_tile(j, ratio_bits);
                }
                binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_h0);
                for (uint32_t j = 0u; j < b; ++j) {
                    binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_h0, kt + j, j);
                }
                binop_with_scalar_tile_init();
                for (uint32_t j = 0u; j < b; ++j) {
                    mul_unary_tile(j, alpha_bits);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0u; j < b; ++j) pack_tile(j, dst_cb);
                tile_regs_release();
                cb_push_back(dst_cb, b);
            }

            if (hop > 0u) cb_pop_front(cur_cb, Kt);
            cur_cb = dst_cb;
        }

        // Done with A and H0 for this cluster!
        cb_pop_front(cb_a, 1u);
        cb_pop_front(cb_h0, Kt);

        // ====================================================================
        // Stage Final: Fused Row-Wise L2 Unit-Normalization -> CB7 (DRAM!)
        // ====================================================================
        cb_wait_front(cur_cb, Kt);
        mul_tiles_init(cur_cb, cur_cb);
        for (uint32_t kt = 0u; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_sq, b);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < b; ++j) {
                mul_tiles(cur_cb, cur_cb, kt + j, kt + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < b; ++j) pack_tile(j, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, b);
        }

        cb_wait_front(cb_sq, Kt);
        cb_reserve_back(cb_invnorm, 1u);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_invnorm, cb_sq, cb_scaler);
        tile_regs_acquire();
        for (uint32_t kt = 0u; kt < Kt; ++kt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, kt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_invnorm);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_invnorm);
        cb_pop_front(cb_sq, Kt);
        cb_push_back(cb_invnorm, 1u);

        cb_wait_front(cb_invnorm, 1u);
        mul_bcast_cols_init_short(cur_cb, cb_invnorm);
        for (uint32_t kt = 0u; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_out, BLOCK);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < b; ++j) {
                mul_tiles_bcast_cols(cur_cb, cb_invnorm, kt + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0u; j < b; ++j) pack_tile(j, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, BLOCK);
        }
        cb_pop_front(cb_invnorm, 1u);
        cb_pop_front(cur_cb, Kt);
    }

    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
