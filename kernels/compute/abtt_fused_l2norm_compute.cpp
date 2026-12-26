// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel (tt-metal v0.55.0)
// Fused ABTT Isotropic Projection + SFPU L2 Unit-Normalization strictly inside L1 SRAM:
//   Stage 1: X_c[mt, kt] = X[mt, kt] - mu[0, kt]                   (eltwise sub_tiles)
//   Stage 2: Y[mt, nt]   = sum_{kt=0..Kt-1} X_c[mt, kt] @ P[kt, nt] (Tensix FPU matmul_tiles)
//   Stage 3: n2[mt]      = sum_{nt=0..Nt-1} row_sum(Y[mt, nt]^2)    (mul_tiles + reduce_tile)
//   Stage 4: inv[mt]     = recip(sqrt(n2[mt] + eps))                (SFPU sqrt_tile + recip_tile)
//   Stage 5: Out[mt, nt] = Y[mt, nt] * inv[mt]                      (bcast row-scalar multiply)
//
// Eliminates host PCIe round-trips for ABTT domain-debiasing + L2 normalization on Grayskull.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    constexpr uint32_t onetile     = 1;
    const uint32_t num_mt_core     = get_compile_time_arg_val(0);
    const uint32_t Kt              = get_compile_time_arg_val(1);
    const uint32_t Nt              = get_compile_time_arg_val(2);
    const uint32_t eps_f32_bits    = get_compile_time_arg_val(3); // e.g., 0x2edbe6ff (1e-10f)

    constexpr uint32_t cb_x        = tt::CBIndex::c_0;  // Input X tiles [1..Kt]
    constexpr uint32_t cb_mu       = tt::CBIndex::c_1;  // Persistent corpus mean [Kt]
    constexpr uint32_t cb_p        = tt::CBIndex::c_2;  // Projection tiles P_nmi [Kt x Nt]
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_3;  // Constant 1.0 reduction scaler tile
    constexpr uint32_t cb_xc       = tt::CBIndex::c_24; // L1 scratch: centered X_c [Kt]
    constexpr uint32_t cb_y        = tt::CBIndex::c_25; // L1 scratch: projected Y [Nt]
    constexpr uint32_t cb_sq       = tt::CBIndex::c_26; // L1 scratch: Y^2 tile
    constexpr uint32_t cb_invnorm  = tt::CBIndex::c_27; // L1 scratch: 1/||Y||_2 column tile
    constexpr uint32_t cb_out      = tt::CBIndex::c_16; // Output unit-normalized tiles

    // Wait for persistent mean tiles & reduction scaler to arrive once in L1
    cb_wait_front(cb_mu, Kt);
    cb_wait_front(cb_scaler, onetile);

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        // ------------------------------------------------------------------
        // Stage 1: Mean-Centering X_c[kt] = X[kt] - mu[kt]
        // ------------------------------------------------------------------
        binary_op_init_common(cb_x, cb_mu, cb_xc);
        sub_tiles_init(cb_x, cb_mu);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            cb_wait_front(cb_x, onetile);
            cb_reserve_back(cb_xc, onetile);
            acquire_dst();
            sub_tiles(cb_x, cb_mu, 0, kt, 0);
            pack_tile(0, cb_xc);
            release_dst();
            cb_pop_front(cb_x, onetile);
            cb_push_back(cb_xc, onetile);
        }

        // ------------------------------------------------------------------
        // Stage 2: Orthogonal ABTT Projection Y[nt] = sum_kt X_c[kt] @ P[kt, nt]
        // ------------------------------------------------------------------
        cb_wait_front(cb_xc, Kt);
        mm_init(cb_xc, cb_p, cb_y);
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            acquire_dst();
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_wait_front(cb_p, onetile);
                matmul_tiles(cb_xc, cb_p, kt, 0, 0, false);
                cb_pop_front(cb_p, onetile);
            }
            cb_reserve_back(cb_y, onetile);
            pack_tile(0, cb_y);
            cb_push_back(cb_y, onetile);
            release_dst();
        }
        cb_pop_front(cb_xc, Kt);

        // ------------------------------------------------------------------
        // Stage 3: Row-Wise Squared Norm Reduction across all Nt column tiles
        // ------------------------------------------------------------------
        cb_wait_front(cb_y, Nt);
        cb_reserve_back(cb_invnorm, onetile);

        // Compute Y[nt]^2 and accumulate row sum into dst[0]
        binary_op_init_common(cb_y, cb_y, cb_sq);
        mul_tiles_init(cb_y, cb_y);
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            cb_reserve_back(cb_sq, onetile);
            acquire_dst();
            mul_tiles(cb_y, cb_y, nt, nt, 0);
            pack_tile(0, cb_sq);
            release_dst();
            cb_push_back(cb_sq, onetile);
        }

        cb_wait_front(cb_sq, Nt);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_invnorm);
        acquire_dst();
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, nt, 0, 0);
        }
        // Stage 4: SFPU inverse L2 norm: inv = recip(sqrt(sum_sq + eps))
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_f32_bits);
        sqrt_tile_init();
        sqrt_tile(0);
        recip_tile_init();
        recip_tile(0);
        pack_tile(0, cb_invnorm);
        release_dst();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_invnorm);
        cb_pop_front(cb_sq, Nt);
        cb_push_back(cb_invnorm, onetile);

        // ------------------------------------------------------------------
        // Stage 5: Broadcast-Column Multiply Out[nt] = Y[nt] * inv_norm
        // ------------------------------------------------------------------
        cb_wait_front(cb_invnorm, onetile);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_y, cb_invnorm, cb_out);
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            cb_reserve_back(cb_out, onetile);
            acquire_dst();
            mul_tiles_bcast<BroadcastType::COL>(cb_y, cb_invnorm, nt, 0, 0);
            pack_tile(0, cb_out);
            release_dst();
            cb_push_back(cb_out, onetile);
        }
        cb_pop_front(cb_invnorm, onetile);
        cb_pop_front(cb_y, Nt);
    }

    cb_pop_front(cb_mu, Kt);
    cb_pop_front(cb_scaler, onetile);
}

} // namespace NAMESPACE
