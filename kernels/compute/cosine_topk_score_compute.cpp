// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel (tt-metal v0.55.0)
// Fused All-Pairs Cosine Similarity Matmul + SFPU Threshold Clamp (S = max(Q @ K^T - tau, 0))
// Accelerates cross-domain NMI analogy mining directly in Tensix L1 SRAM.

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    constexpr uint32_t onetile      = 1;
    const uint32_t num_mt_core      = get_compile_time_arg_val(0);
    const uint32_t Kt               = get_compile_time_arg_val(1);
    const uint32_t Nt               = get_compile_time_arg_val(2);
    const uint32_t apply_thresh     = get_compile_time_arg_val(3);
    const uint32_t neg_tau_f32_bits = get_compile_time_arg_val(4); // IEEE-754 float32 bits of -tau

    constexpr uint32_t cb_q   = tt::CBIndex::c_0;
    constexpr uint32_t cb_kt  = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    mm_init(cb_q, cb_kt, cb_out);

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            acquire_dst();
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_wait_front(cb_q, onetile);
                cb_wait_front(cb_kt, onetile);
                matmul_tiles(cb_q, cb_kt, 0, 0, 0, false);
                cb_pop_front(cb_q, onetile);
                cb_pop_front(cb_kt, onetile);
            }
            if (apply_thresh) {
                // Fuse cosine score floor into SFPU before packing to DRAM:
                // suppresses sub-threshold pairs to exact 0.0 for sparse host extraction.
                binop_with_scalar_tile_init();
                add_unary_tile(0, neg_tau_f32_bits);
                relu_tile_init();
                relu_tile(0);
            }
            cb_reserve_back(cb_out, onetile);
            pack_tile(0, cb_out);
            cb_push_back(cb_out, onetile);
            release_dst();
        }
    }
}

} // namespace NAMESPACE
