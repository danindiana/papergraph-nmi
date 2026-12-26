// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull BRISC Dataflow Writer Kernel (tt-metal v0.55.0)
// Streams L2-normalized ABTT projection tiles from L1 CB16 to interleaved DRAM.

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t out_addr    = get_arg_val<uint32_t>(0);
    const uint32_t start_mt    = get_arg_val<uint32_t>(1);
    const uint32_t num_mt_core = get_arg_val<uint32_t>(2);
    const uint32_t Nt          = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0); // CBIndex::c_16
    const uint32_t tile_bytes = get_tile_size(cb_out);

    const InterleavedAddrGenFast<true> out_gen = {
        .bank_base_address = out_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };

    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        const uint32_t mt = start_mt + m_off;
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            cb_wait_front(cb_out, 1);
            const uint32_t l1_read_addr = get_read_ptr(cb_out);
            noc_async_write_tile(mt * Nt + nt, out_gen, l1_read_addr);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    noc_async_write_barrier();
}
