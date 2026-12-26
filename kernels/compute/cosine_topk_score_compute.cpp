// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull TRISC Compute Kernel v3 (tt-metal v0.55.0)
// 2D (Mt x Nt) L1-Cached Q-Row + B_n=8 DST-Blocked Cosine + SFPU Threshold:
//   - Wraparound-safe BN=8 CB stride for arbitrary non-multiple num_nt_core!

#include <cstdint>
#include "compute_kernel_api/common.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/eltwise_unary/relu.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {

void MAIN {
    const uint32_t num_mt_core      = get_arg_val<uint32_t>(0);
    const uint32_t Kt               = get_arg_val<uint32_t>(1);
    const uint32_t num_nt_core      = get_arg_val<uint32_t>(2);
    const uint32_t apply_thresh     = get_arg_val<uint32_t>(3);
    const uint32_t neg_tau_f32_bits = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_q   = tt::CBIndex::c_0;
    constexpr uint32_t cb_kt  = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_2;
    constexpr uint32_t BN     = 8u;

    mm_init(cb_q, cb_kt, cb_out);

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        cb_wait_front(cb_q, Kt);

        for (uint32_t n_off = 0; n_off < num_nt_core; n_off += BN) {
            const uint32_t bn = (num_nt_core - n_off < BN) ? (num_nt_core - n_off) : BN;
            cb_reserve_back(cb_out, BN);

            tile_regs_acquire();
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_wait_front(cb_kt, BN);
                for (uint32_t j = 0; j < bn; ++j) {
                    matmul_tiles(cb_q, cb_kt, kt, j, j, false);
                }
                cb_pop_front(cb_kt, BN);
            }
            if (apply_thresh) {
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < bn; ++j) {
                    add_unary_tile(j, neg_tau_f32_bits);
                }
                relu_tile_init();
                for (uint32_t j = 0; j < bn; ++j) {
                    relu_tile(j);
                }
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < bn; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, BN);
        }

        cb_pop_front(cb_q, Kt);
    }
}

} // namespace NAMESPACE
