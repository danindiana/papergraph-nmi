// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel v2 (tt-metal v0.55.0)
// Fused ABTT Isotropic Projection + SFPU L2 Unit-Normalization in L1 SRAM:
//   - Fixes missing REDUCE_OP/REDUCE_DIM compile defines for real silicon JIT!
//   - Single CreateKernel across all cores via runtime args (no 108x JIT explosion!)
//   - 8 contiguous CBs (CB0..CB7, zero non-contiguous CB dispatch penalty!)
//   - L1-resident P_nmi cache (cache_p=1) + B_n=4 DST-blocked matmul & eltwise
//   - Single-op rsqrt_tile<false> replacing sqrt_tile + recip_tile!

#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/matmul.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(0);
    const uint32_t Kt           = get_arg_val<uint32_t>(1);
    const uint32_t Nt           = get_arg_val<uint32_t>(2);
    const uint32_t eps_f32_bits = get_arg_val<uint32_t>(3);
    const uint32_t cache_p      = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_x      = tt::CBIndex::c_0; // X row [Kt]
    constexpr uint32_t cb_mu     = tt::CBIndex::c_1; // Persistent mean mu [Kt]
    constexpr uint32_t cb_p      = tt::CBIndex::c_2; // Persistent P_nmi [Kt*Nt] or stream [8]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3; // Constant 1.0f scaler [1]
    constexpr uint32_t cb_xc     = tt::CBIndex::c_4; // Centered X_c [Kt]
    constexpr uint32_t cb_y      = tt::CBIndex::c_5; // Projected Y [Nt]
    constexpr uint32_t cb_sq     = tt::CBIndex::c_6; // Y^2 [Nt] -> reused for inv_norm [1]
    constexpr uint32_t cb_out    = tt::CBIndex::c_7; // Output unit-normalized tiles (contiguous CB0..CB7!)
    constexpr uint32_t BLOCK     = 4u;

    cb_wait_front(cb_mu, Kt);
    cb_wait_front(cb_scaler, 1);
    if (cache_p) {
        cb_wait_front(cb_p, Kt * Nt);
    }

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        // ------------------------------------------------------------------
        // Stage 1: Batched Mean-Centering X_c[kt] = X[kt] - mu[kt]
        // ------------------------------------------------------------------
        cb_wait_front(cb_x, Kt);
        binary_op_init_common(cb_x, cb_mu, cb_xc);
        sub_tiles_init(cb_x, cb_mu);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_xc, b);
            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) sub_tiles(cb_x, cb_mu, kt + j, kt + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
            cb_push_back(cb_xc, b);
        }
        cb_pop_front(cb_x, Kt);

        // ------------------------------------------------------------------
        // Stage 2: B_n=4 DST-Blocked Orthogonal ABTT Projection Y = X_c @ P_nmi
        // ------------------------------------------------------------------
        cb_wait_front(cb_xc, Kt);
        mm_init(cb_xc, cb_p, cb_y);
        for (uint32_t nt = 0; nt < Nt; nt += BLOCK) {
            const uint32_t bn = (Nt - nt < BLOCK) ? (Nt - nt) : BLOCK;
            cb_reserve_back(cb_y, bn);
            tile_regs_acquire();
            if (cache_p) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    const uint32_t p_base = kt * Nt + nt;
                    for (uint32_t j = 0; j < bn; ++j) {
                        matmul_tiles(cb_xc, cb_p, kt, p_base + j, j, false);
                    }
                }
            } else {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    cb_wait_front(cb_p, bn);
                    for (uint32_t j = 0; j < bn; ++j) {
                        matmul_tiles(cb_xc, cb_p, kt, j, j, false);
                    }
                    cb_pop_front(cb_p, bn);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < bn; ++j) pack_tile(j, cb_y);
            tile_regs_release();
            cb_push_back(cb_y, bn);
        }
        cb_pop_front(cb_xc, Kt);

        // ------------------------------------------------------------------
        // Stage 3: Batched Squared Norm Y^2 -> CB6
        // ------------------------------------------------------------------
        cb_wait_front(cb_y, Nt);
        binary_op_init_common(cb_y, cb_y, cb_sq);
        mul_tiles_init(cb_y, cb_y);
        for (uint32_t nt = 0; nt < Nt; nt += BLOCK) {
            const uint32_t b = (Nt - nt < BLOCK) ? (Nt - nt) : BLOCK;
            cb_reserve_back(cb_sq, b);
            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) mul_tiles(cb_y, cb_y, nt + j, nt + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, b);
        }

        // ------------------------------------------------------------------
        // Stage 4: Row-Sum Reduction + Single-Op SFPU rsqrt(sum_sq + eps) -> CB6 [1]
        // ------------------------------------------------------------------
        cb_wait_front(cb_sq, Nt);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_sq);
        tile_regs_acquire();
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, nt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_f32_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();

        cb_pop_front(cb_sq, Nt);
        cb_reserve_back(cb_sq, 1);

        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_sq);
        cb_push_back(cb_sq, 1);

        // ------------------------------------------------------------------
        // Stage 5: Batched Broadcast-Column Multiply Out = Y * inv_norm -> CB7
        // ------------------------------------------------------------------
        cb_wait_front(cb_sq, 1);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_y, cb_sq, cb_out);
        for (uint32_t nt = 0; nt < Nt; nt += BLOCK) {
            const uint32_t b = (Nt - nt < BLOCK) ? (Nt - nt) : BLOCK;
            cb_reserve_back(cb_out, BLOCK);
            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles_bcast<BroadcastType::COL>(cb_y, cb_sq, nt + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, BLOCK);
        }
        cb_pop_front(cb_sq, 1);
        cb_pop_front(cb_y,  Nt);
    }

    if (cache_p) cb_pop_front(cb_p, Kt * Nt);
    cb_pop_front(cb_mu, Kt);
    cb_pop_front(cb_scaler, 1);
}

} // namespace NAMESPACE
