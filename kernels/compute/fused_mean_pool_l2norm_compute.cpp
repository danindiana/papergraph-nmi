// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel v2 (tt-metal v0.55.0)
// Fused Masked Mean/CLS Pooling + SFPU L2 Unit-Normalization in Tensix L1 SRAM:
//   - Fixes missing REDUCE_OP/REDUCE_DIM compile defines for real silicon JIT!
//   - Contiguous CB0..CB5 (zero non-contiguous CB dispatch penalty!)
//   - BLOCK=4 DST-blocked pooling, squaring & normalization + rsqrt_tile<false>!

#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/matmul.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    const uint32_t num_batches  = get_arg_val<uint32_t>(0);
    const uint32_t St           = get_arg_val<uint32_t>(1);
    const uint32_t Ht           = get_arg_val<uint32_t>(2);
    const uint32_t eps_f32_bits = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_pool_w = tt::CBIndex::c_0; // Pooling weights [1, St]
    constexpr uint32_t cb_hseq   = tt::CBIndex::c_1; // Encoder hidden states [St, Ht]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2; // Constant 1.0f BF16 scaler
    constexpr uint32_t cb_pooled = tt::CBIndex::c_3; // L1 scratch: pooled [Ht]
    constexpr uint32_t cb_sq     = tt::CBIndex::c_4; // L1 scratch: pooled^2 [Ht] -> reused for inv_norm [1]
    constexpr uint32_t cb_out    = tt::CBIndex::c_5; // Output unit-normalized tiles (contiguous CB0..CB5!)
    constexpr uint32_t BLOCK     = 4u;

    cb_wait_front(cb_scaler, 1);

    for (uint32_t b = 0; b < num_batches; ++b) {
        // Stage 1: On-device masked mean/CLS pooling via FPU matmul
        cb_wait_front(cb_pool_w, St);
        mm_init(cb_pool_w, cb_hseq, cb_pooled);
        for (uint32_t ht = 0; ht < Ht; ht += BLOCK) {
            const uint32_t bn = (Ht - ht < BLOCK) ? (Ht - ht) : BLOCK;
            cb_reserve_back(cb_pooled, bn);
            tile_regs_acquire();
            for (uint32_t st = 0; st < St; ++st) {
                cb_wait_front(cb_hseq, bn);
                for (uint32_t j = 0; j < bn; ++j) {
                    matmul_tiles(cb_pool_w, cb_hseq, st, j, j, false);
                }
                cb_pop_front(cb_hseq, bn);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < bn; ++j) pack_tile(j, cb_pooled);
            tile_regs_release();
            cb_push_back(cb_pooled, bn);
        }
        cb_pop_front(cb_pool_w, St);

        // Stage 2: Batched Row-wise squared L2 norm across Ht tiles
        cb_wait_front(cb_pooled, Ht);
        binary_op_init_common(cb_pooled, cb_pooled, cb_sq);
        mul_tiles_init(cb_pooled, cb_pooled);
        for (uint32_t ht = 0; ht < Ht; ht += BLOCK) {
            const uint32_t bn = (Ht - ht < BLOCK) ? (Ht - ht) : BLOCK;
            cb_reserve_back(cb_sq, bn);
            tile_regs_acquire();
            for (uint32_t j = 0; j < bn; ++j) mul_tiles(cb_pooled, cb_pooled, ht + j, ht + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < bn; ++j) pack_tile(j, cb_sq);
            tile_regs_release();
            cb_push_back(cb_sq, bn);
        }

        // Stage 3: Row sum + single-op SFPU rsqrt(sum_sq + eps)
        cb_wait_front(cb_sq, Ht);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_sq);
        tile_regs_acquire();
        for (uint32_t ht = 0; ht < Ht; ++ht) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, ht, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_f32_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();

        cb_pop_front(cb_sq, Ht);
        cb_reserve_back(cb_sq, 1);

        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_sq);
        cb_push_back(cb_sq, 1);

        // Stage 4: Batched Broadcast-column unit normalization directly to CB5
        cb_wait_front(cb_sq, 1);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_pooled, cb_sq, cb_out);
        for (uint32_t ht = 0; ht < Ht; ht += BLOCK) {
            const uint32_t bn = (Ht - ht < BLOCK) ? (Ht - ht) : BLOCK;
            cb_reserve_back(cb_out, bn);
            tile_regs_acquire();
            for (uint32_t j = 0; j < bn; ++j) {
                mul_tiles_bcast<BroadcastType::COL>(cb_pooled, cb_sq, ht + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < bn; ++j) pack_tile(j, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, bn);
        }
        cb_pop_front(cb_sq, 1);
        cb_pop_front(cb_pooled, Ht);
    }

    cb_pop_front(cb_scaler, 1);
}

} // namespace NAMESPACE
