// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — Kernel #5: Single-Pass Fused L1 4-Hop Citation-Graph PPR Diffusion + L2-Norm
//   Reader (NCRISC / NOC_1): Synthesizes 1.0f scaler ONCE in L1 (CB2), streams per-cluster
//   normalized citation adjacency tile A [32, 32] -> CB0 and initial paper embeddings
//   H0 [32, D] -> CB1 for each assigned paper cluster.
//
// Refactors APPNP / PPRGo multi-hop graph diffusion + RedFuser (arXiv:2603.10026) SRAM fusion.

#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr        = get_arg_val<uint32_t>(0);
    const uint32_t h0_addr       = get_arg_val<uint32_t>(1);
    const uint32_t start_cluster = get_arg_val<uint32_t>(2);
    const uint32_t num_clusters  = get_arg_val<uint32_t>(3);
    const uint32_t Kt            = get_arg_val<uint32_t>(4); // D / 32 (12 for BGE-small 384-dim)
    if (num_clusters == 0u || Kt == 0u) return;

    constexpr uint32_t cb_a      = tt::CBIndex::c_0; // Adjacency A [1 tile/cluster]
    constexpr uint32_t cb_h0     = tt::CBIndex::c_1; // Initial embeddings H0 [Kt tiles/cluster]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2; // Persistent 1.0f reduction scaler [1]

    const uint32_t tile_bytes = get_tile_size(cb_a);
    const DataFormat df = get_dataformat(cb_a);

    const InterleavedAddrGenFast<true> s_a  = {.bank_base_address = a_addr,  .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_h0 = {.bank_base_address = h0_addr, .page_size = tile_bytes, .data_format = df};

    // Synthesize 1.0f BF16 reduction scaler ONCE in L1 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1u);
    uint32_t* sc = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0u; i < 512u; ++i) sc[i] = 0x3F803F80u;
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1u);

    uint32_t h_base = 0u;
    for (uint32_t c = 0u; c < start_cluster; ++c) h_base += Kt;

    for (uint32_t c = 0u; c < num_clusters; ++c) {
        cb_reserve_back(cb_a, 1u);
        cb_reserve_back(cb_h0, Kt);
        noc_async_read_tile(start_cluster + c, s_a, get_write_ptr(cb_a));
        const uint32_t h_dst = get_write_ptr(cb_h0);
        for (uint32_t k = 0u; k < Kt; ++k) {
            noc_async_read_tile(h_base + k, s_h0, h_dst + k * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, 1u);
        cb_push_back(cb_h0, Kt);
        h_base += Kt;
    }
}
