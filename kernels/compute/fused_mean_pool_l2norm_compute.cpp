// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel (tt-metal v0.55.0)
// Fused Masked Mean/CLS Pooling + SFPU L2 Unit-Normalization in Tensix L1 SRAM:
//   Stage 1: P[b, ht] = sum_{st=0..St-1} W_pool[b, st] @ H_seq[b, st, ht]  (32xS @ SxH)
//   Stage 2: n2[b]    = sum_{ht=0..Ht-1} row_sum(P[b, ht]^2)               (mul + reduce_row)
//   Stage 3: inv[b]   = recip(sqrt(n2[b] + eps))                           (SFPU in-register)
//   Stage 4: Out[b,ht]= P[b, ht] * inv[b]                                  (bcast col mul)
//
// Eliminates host FP32 L2-normalization after BERT encoder pooling readback!

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    constexpr uint32_t onetile  = 1;
    const uint32_t num_batches  = get_compile_time_arg_val(0); // B_core
    const uint32_t St           = get_compile_time_arg_val(1); // seq_len / 32 (e.g., 4)
    const uint32_t Ht           = get_compile_time_arg_val(2); // hidden_size / 32 (e.g., 12)
    const uint32_t eps_f32_bits = get_compile_time_arg_val(3); // 0x2edbe6ff (1e-10f)

    constexpr uint32_t cb_pool_w  = tt::CBIndex::c_0;  // Pooling weights [1, St]
    constexpr uint32_t cb_hseq    = tt::CBIndex::c_1;  // Encoder hidden states [St, Ht]
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_2;  // Constant 1.0f BF16 scaler
    constexpr uint32_t cb_pooled  = tt::CBIndex::c_24; // L1 scratch: pooled [Ht]
    constexpr uint32_t cb_sq      = tt::CBIndex::c_25; // L1 scratch: pooled^2 [Ht]
    constexpr uint32_t cb_invnorm = tt::CBIndex::c_26; // L1 scratch: 1/||P||_2
    constexpr uint32_t cb_out     = tt::CBIndex::c_16; // Output unit-normalized pooled tiles

    cb_wait_front(cb_scaler, onetile);

    for (uint32_t b = 0; b < num_batches; ++b) {
        // Stage 1: On-device masked mean/CLS pooling via FPU matmul
        cb_wait_front(cb_pool_w, St);
        mm_init(cb_pool_w, cb_hseq, cb_pooled);
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            acquire_dst();
            for (uint32_t st = 0; st < St; ++st) {
                cb_wait_front(cb_hseq, onetile);
                matmul_tiles(cb_pool_w, cb_hseq, st, 0, 0, false);
                cb_pop_front(cb_hseq, onetile);
            }
            cb_reserve_back(cb_pooled, onetile);
            pack_tile(0, cb_pooled);
            cb_push_back(cb_pooled, onetile);
            release_dst();
        }
        cb_pop_front(cb_pool_w, St);

        // Stage 2: Row-wise squared L2 norm across Ht tiles
        cb_wait_front(cb_pooled, Ht);
        binary_op_init_common(cb_pooled, cb_pooled, cb_sq);
        mul_tiles_init(cb_pooled, cb_pooled);
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            cb_reserve_back(cb_sq, onetile);
            acquire_dst();
            mul_tiles(cb_pooled, cb_pooled, ht, ht, 0);
            pack_tile(0, cb_sq);
            release_dst();
            cb_push_back(cb_sq, onetile);
        }

        // Stage 3: Row sum + SFPU inverse sqrt
        cb_wait_front(cb_sq, Ht);
        cb_reserve_back(cb_invnorm, onetile);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_invnorm);
        acquire_dst();
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, ht, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_f32_bits);
        sqrt_tile_init();
        sqrt_tile(0);
        recip_tile_init();
        recip_tile(0);
        pack_tile(0, cb_invnorm);
        release_dst();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_invnorm);
        cb_pop_front(cb_sq, Ht);
        cb_push_back(cb_invnorm, onetile);

        // Stage 4: Broadcast-column unit normalization directly to CB16
        cb_wait_front(cb_invnorm, onetile);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_pooled, cb_invnorm, cb_out);
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            cb_reserve_back(cb_out, onetile);
            acquire_dst();
            mul_tiles_bcast<BroadcastType::COL>(cb_pooled, cb_invnorm, ht, 0, 0);
            pack_tile(0, cb_out);
            release_dst();
            cb_push_back(cb_out, onetile);
        }
        cb_pop_front(cb_invnorm, onetile);
        cb_pop_front(cb_pooled, Ht);
    }

    cb_pop_front(cb_scaler, onetile);
}

} // namespace NAMESPACE
