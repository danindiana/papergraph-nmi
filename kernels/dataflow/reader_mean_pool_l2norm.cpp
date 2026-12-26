// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull Dataflow Reader Kernel (tt-metal v0.55.0):
//   Feeds Fused Masked Mean/CLS Pooling + L2 Normalization compute kernel:
//     - CB0: pool_w [1, St] per batch item (1 row-tile of [B, 1, 32, S])
//     - CB1: hseq   [St, Ht] streamed in BLOCK=4 column strips per batch item
//     - CB2: 1.0f BF16 reduction scaler tile (synthesized in L1 — zero DRAM read!)

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t pool_w_addr   = get_arg_val<uint32_t>(0);
    const uint32_t hseq_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_batch   = get_arg_val<uint32_t>(2);
    const uint32_t num_batches   = get_arg_val<uint32_t>(3);
    const uint32_t St            = get_arg_val<uint32_t>(4);
    const uint32_t Ht            = get_arg_val<uint32_t>(5);
    if (num_batches == 0u || St == 0u || Ht == 0u) return;

    constexpr uint32_t cb_pool_w = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hseq   = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(2);
    constexpr bool pw_is_dram    = get_compile_time_arg_val(3) != 0u;
    constexpr bool hs_is_dram    = get_compile_time_arg_val(4) != 0u;
    constexpr uint32_t BLOCK     = 4u;

    const uint32_t tile_bytes = get_tile_size(cb_pool_w);

    // Synthesize 1.0f BF16 reduction scaler tile directly in L1 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc_ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    constexpr uint32_t PACKED_ONE_BF16 = 0x3F803F80u;
    for (uint32_t i = 0; i < 512u; ++i) sc_ptr[i] = PACKED_ONE_BF16;
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<pw_is_dram> s_pw = {
        .bank_base_address = pool_w_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };
    const InterleavedAddrGenFast<hs_is_dram> s_hs = {
        .bank_base_address = hseq_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };

    for (uint32_t bi = 0; bi < num_batches; ++bi) {
        const uint32_t b = start_batch + bi;

        // 1. Load pool_w[b, 0..St-1] into CB0
        cb_reserve_back(cb_pool_w, St);
        uint32_t l1_pw = get_write_ptr(cb_pool_w);
        const uint32_t pw_base = b * St;
        for (uint32_t st = 0; st < St; ++st) {
            noc_async_read_tile(pw_base + st, s_pw, l1_pw);
            l1_pw += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_pool_w, St);

        // 2. Stream hseq[b, st, ht..ht+bn-1] in column strips matching Stage 1
        const uint32_t hs_base = b * St * Ht;
        for (uint32_t ht = 0; ht < Ht; ht += BLOCK) {
            const uint32_t bn = (Ht - ht < BLOCK) ? (Ht - ht) : BLOCK;
            for (uint32_t st = 0; st < St; ++st) {
                cb_reserve_back(cb_hseq, bn);
                uint32_t l1_hs = get_write_ptr(cb_hseq);
                const uint32_t row_base = hs_base + st * Ht + ht;
                for (uint32_t j = 0; j < bn; ++j) {
                    noc_async_read_tile(row_base + j, s_hs, l1_hs);
                    l1_hs += tile_bytes;
                }
                noc_async_read_barrier();
                cb_push_back(cb_hseq, bn);
            }
        }
    }
}
