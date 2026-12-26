// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// Custom Tenstorrent Grayskull NCRISC Dataflow Reader Kernel (tt-metal v0.55.0)
// Streams tiled BF16 embeddings X [Mt, Kt], broadcast ABTT corpus mean tile mu [1, Kt],
// ABTT orthogonal projection matrix P_nmi [Kt, Nt], and initializes the 1.0f BF16
// reduction scaler tile in CBIndex::c_3 (fixing potential CB wait deadlock on silicon!).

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

    constexpr uint32_t cb_x      = get_compile_time_arg_val(0); // CBIndex::c_0
    constexpr uint32_t cb_mu     = get_compile_time_arg_val(1); // CBIndex::c_1
    constexpr uint32_t cb_p      = get_compile_time_arg_val(2); // CBIndex::c_2
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(3); // CBIndex::c_3

    const uint32_t tile_bytes = get_tile_size(cb_x);

    // Initialize constant 1.0f BF16 (0x3F80) reduction scaler tile once in L1 CB3
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint16_t* scaler_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_scaler));
    constexpr uint32_t TILE_ELEMS = 32 * 32;
    for (uint32_t i = 0; i < TILE_ELEMS; ++i) {
        scaler_ptr[i] = 0x3F80u; // IEEE-754 BFLOAT16 1.0f
    }
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<true> x_gen = {
        .bank_base_address = x_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };
    const InterleavedAddrGenFast<true> mu_gen = {
        .bank_base_address = mu_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };
    const InterleavedAddrGenFast<true> p_gen = {
        .bank_base_address = p_addr,
        .page_size         = tile_bytes,
        .data_format       = DataFormat::Float16_b,
    };

    // Load the corpus mean row tiles mu [1, Kt] once into L1 CB (reused across all Mt rows)
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        cb_reserve_back(cb_mu, 1);
        const uint32_t mu_l1 = get_write_ptr(cb_mu);
        noc_async_read_tile(kt, mu_gen, mu_l1);
        noc_async_read_barrier();
        cb_push_back(cb_mu, 1);
    }

    // Stream each assigned row-block mt (32 embeddings per tile row)
    for (uint32_t m_off = 0; m_off < num_mt_core; ++m_off) {
        const uint32_t mt = start_mt + m_off;
        // 1. Stream Kt tiles of X[mt, 0..Kt-1] for mean-centering in L1
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            cb_reserve_back(cb_x, 1);
            const uint32_t x_l1 = get_write_ptr(cb_x);
            noc_async_read_tile(mt * Kt + kt, x_gen, x_l1);
            noc_async_read_barrier();
            cb_push_back(cb_x, 1);
        }
        // 2. Stream P_nmi[kt, nt] column-major per output tile nt for Y = X_c @ P_nmi
        for (uint32_t nt = 0; nt < Nt; ++nt) {
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_reserve_back(cb_p, 1);
                const uint32_t p_l1 = get_write_ptr(cb_p);
                noc_async_read_tile(kt * Nt + nt, p_gen, p_l1);
                noc_async_read_barrier();
                cb_push_back(cb_p, 1);
            }
        }
    }
}
