// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull Dataflow Reader Kernel v2 (tt-metal v0.55.0)
// L1-Resident P_nmi Matrix Cache + Batched X Streaming for Fused ABTT + L2Norm:
//   - Synthesizes 1.0f BF16 scaler directly in L1 CB3 via 32-bit packed writes
//   - Loads persistent corpus mean mu [Kt] ONCE into L1 CB1
//   - When cache_p == 1 (Kt*Nt <= 256, e.g. BGE-small D=384 -> 288 KB), caches
//     ENTIRE P_nmi [Kt, Nt] ONCE in L1 CB2 (num_mt_core x DRAM traffic reduction!)
//   - Batches X tile reads across all 8 LPDDR4 banks per barrier!

#include "dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t x_addr       = get_arg_val<uint32_t>(0);
    const uint32_t mu_addr      = get_arg_val<uint32_t>(1);
    const uint32_t p_addr       = get_arg_val<uint32_t>(2);
    const uint32_t start_mt     = get_arg_val<uint32_t>(3);
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(4);
    const uint32_t Kt           = get_arg_val<uint32_t>(5);
    const uint32_t Nt           = get_arg_val<uint32_t>(6);
    const uint32_t cache_p      = get_arg_val<uint32_t>(7); // 1 = keep P_nmi in L1 across all rows!

    constexpr uint32_t cb_x      = get_compile_time_arg_val(0); // CBIndex::c_0
    constexpr uint32_t cb_mu     = get_compile_time_arg_val(1); // CBIndex::c_1
    constexpr uint32_t cb_p      = get_compile_time_arg_val(2); // CBIndex::c_2
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(3); // CBIndex::c_3
    constexpr uint32_t BN        = 4u;

    const uint32_t tile_bytes = get_tile_size(cb_x);

    // 1. Initialize constant 1.0f BF16 (0x3F80) reduction scaler tile in L1 CB3 (32-bit packed!)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* scaler_w = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512u; ++i) scaler_w[i] = 0x3F803F80u;
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<true> x_gen  = {.bank_base_address = x_addr,  .page_size = tile_bytes, .data_format = DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> mu_gen = {.bank_base_address = mu_addr, .page_size = tile_bytes, .data_format = DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> p_gen  = {.bank_base_address = p_addr,  .page_size = tile_bytes, .data_format = DataFormat::Float16_b};

    // 2. Load persistent corpus mean mu [0..Kt-1] ONCE into L1 CB1
    cb_reserve_back(cb_mu, Kt);
    uint32_t mu_l1 = get_write_ptr(cb_mu);
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        noc_async_read_tile(kt, mu_gen, mu_l1);
        mu_l1 += tile_bytes;
    }
    noc_async_read_barrier();
    cb_push_back(cb_mu, Kt);

    // 3. If P_nmi fits in L1 SRAM (cache_p == 1), load ONCE in row-major [kt * Nt + nt] order!
    if (cache_p) {
        const uint32_t p_tiles = Kt * Nt;
        cb_reserve_back(cb_p, p_tiles);
        uint32_t p_l1 = get_write_ptr(cb_p);
        for (uint32_t t = 0; t < p_tiles; ++t) {
            noc_async_read_tile(t, p_gen, p_l1);
            p_l1 += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_p, p_tiles);
    }

    // 4. Stream each assigned embedding row-block mt
    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        const uint32_t mt = start_mt + m_off;

        // Load X[mt, 0..Kt-1] in one burst
        cb_reserve_back(cb_x, Kt);
        uint32_t x_l1 = get_write_ptr(cb_x);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc_async_read_tile(mt * Kt + kt, x_gen, x_l1);
            x_l1 += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Kt);

        // Streaming fallback for huge D (Kt * Nt > 256)
        if (!cache_p) {
            for (uint32_t nt = 0; nt < Nt; nt += BN) {
                const uint32_t bn = (Nt - nt < BN) ? (Nt - nt) : BN;
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    cb_reserve_back(cb_p, bn);
                    uint32_t p_l1 = get_write_ptr(cb_p);
                    const uint32_t base = kt * Nt + nt;
                    for (uint32_t j = 0; j < bn; ++j) {
                        noc_async_read_tile(base + j, p_gen, p_l1);
                        p_l1 += tile_bytes;
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_p, bn);
                }
            }
        }
    }
}
