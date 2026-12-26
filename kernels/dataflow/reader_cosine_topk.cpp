// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull NCRISC Dataflow Reader Kernel (tt-metal v0.55.0)
// Streams blocked BF16 query tiles Q [Mt, Kt] and transposed key tiles K^T [Kt, Nt]
// for fused all-pairs NMI cosine similarity + SFPU threshold clamping.

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t q_addr      = get_arg_val<uint32_t>(0);
    const uint32_t kt_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_mt    = get_arg_val<uint32_t>(2);
    const uint32_t num_mt_core = get_arg_val<uint32_t>(3);
    const uint32_t Kt          = get_arg_val<uint32_t>(4);
    const uint32_t Nt          = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_q  = get_compile_time_arg_val(0); // CBIndex::c_0
    constexpr uint32_t cb_kt = get_compile_time_arg_val(1); // CBIndex::c_1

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
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_reserve_back(cb_q, 1);
                cb_reserve_back(cb_kt, 1);
                const uint32_t q_l1  = get_write_ptr(cb_q);
                const uint32_t kt_l1 = get_write_ptr(cb_kt);
                noc_async_read_tile(mt * Kt + kt, q_gen, q_l1);
                noc_async_read_tile(kt * Nt + nt, kt_gen, kt_l1);
                noc_async_read_barrier();
                cb_push_back(cb_q, 1);
                cb_push_back(cb_kt, 1);
            }
        }
    }
}
