// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull Dataflow Reader Kernel v3 (tt-metal v0.55.0)
// 2D (Mt x Nt) Core-Parallel L1-Cached Q-Row + B_n=8 Blocked K^T Reader:
//   - Always reserves/pushes exact BN=8 CB stride so 2*BN=16 ring buffer NEVER
//     wraps mid-block even for arbitrary non-multiple num_nt_core (e.g., 11, 10)!

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t q_addr      = get_arg_val<uint32_t>(0);
    const uint32_t kt_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_mt    = get_arg_val<uint32_t>(2);
    const uint32_t num_mt_core = get_arg_val<uint32_t>(3);
    const uint32_t Kt          = get_arg_val<uint32_t>(4);
    const uint32_t Nt_total    = get_arg_val<uint32_t>(5);
    const uint32_t start_nt    = get_arg_val<uint32_t>(6);
    const uint32_t num_nt_core = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_q  = get_compile_time_arg_val(0); // CBIndex::c_0
    constexpr uint32_t cb_kt = get_compile_time_arg_val(1); // CBIndex::c_1
    constexpr uint32_t BN    = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_q);
    const InterleavedAddrGenFast<true> q_gen = {
        .bank_base_address = q_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };
    const InterleavedAddrGenFast<true> kt_gen = {
        .bank_base_address = kt_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        const uint32_t mt = start_mt + m_off;

        // 1. Load entire query row Q[mt, 0..Kt-1] ONCE into L1 CB0
        cb_reserve_back(cb_q, Kt);
        uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc_async_read_tile(mt * Kt + kt, q_gen, q_l1);
            q_l1 += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, Kt);

        // 2. Stream K^T in wraparound-safe BN-aligned ring-buffer slots
        for (uint32_t n_off = 0; n_off < num_nt_core; n_off += BN) {
            const uint32_t bn = (num_nt_core - n_off < BN) ? (num_nt_core - n_off) : BN;
            const uint32_t col_base = start_nt + n_off;
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_reserve_back(cb_kt, BN);
                uint32_t kt_l1 = get_write_ptr(cb_kt);
                const uint32_t row_base = kt * Nt_total + col_base;
                for (uint32_t j = 0; j < bn; ++j) {
                    noc_async_read_tile(row_base + j, kt_gen, kt_l1);
                    kt_l1 += tile_bytes;
                }
                noc_async_read_barrier();
                cb_push_back(cb_kt, BN);
            }
        }
    }
}
