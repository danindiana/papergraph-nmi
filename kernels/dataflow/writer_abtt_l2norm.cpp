// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull Dataflow Writer Kernel v3 (tt-metal v0.55.0)
// Wraparound-safe BLOCK-aligned CB stride supporting arbitrary non-multiple
// num_nt_core (e.g. 2D Mt x Nt splits where num_nt_core = 11, 10, etc.).

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t out_addr    = get_arg_val<uint32_t>(0);
    const uint32_t start_mt    = get_arg_val<uint32_t>(1);
    const uint32_t num_mt_core = get_arg_val<uint32_t>(2);
    const uint32_t Nt_total    = get_arg_val<uint32_t>(3);
    const uint32_t start_nt    = get_arg_val<uint32_t>(4);
    const uint32_t num_nt_core = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t BLOCK  = get_compile_time_arg_val(1);
    const uint32_t tile_bytes = get_tile_size(cb_out);

    const InterleavedAddrGenFast<true> out_gen = {
        .bank_base_address = out_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        const uint32_t row_base = (start_mt + m_off) * Nt_total + start_nt;
        for (uint32_t n_off = 0; n_off < num_nt_core; n_off += BLOCK) {
            const uint32_t b = (num_nt_core - n_off < BLOCK) ? (num_nt_core - n_off) : BLOCK;
            cb_wait_front(cb_out, BLOCK);
            uint32_t l1_read_addr = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_write_tile(row_base + n_off + j, out_gen, l1_read_addr);
                l1_read_addr += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, BLOCK);
        }
    }
    noc_async_write_barrier();
}
