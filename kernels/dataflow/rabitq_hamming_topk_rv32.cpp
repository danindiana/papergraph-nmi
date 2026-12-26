// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — Kernel #4: 392-RV32I 1-Bit RaBitQ / Binary-Quantized Hamming Top-K Engine
// Refactors:
//   - Ascend-RaBitQ (arXiv:2605.16007): 1-bit binary quantized vector retrieval (32x compression vs FP32)
//   - RaBitQCache (arXiv:2606.31519): 1-bit binary projection + fast Hamming screening
//
// Hardware Architecture (Dual Tenstorrent Grayskull e150 + e75 = 392 physical RV32I cores):
//   - Runs simultaneously on BOTH BRISC (RISCV_0, NOC_0) and NCRISC (RISCV_1, NOC_1) per Tensix core!
//   - Each 384-dim embedding is quantized to 12 x uint32_t (48 B) + 16 B RaBitQ metadata = 64 B/record.
//   - 64 documents packed per 4096 B DRAM page (zero fragmentation, 64 B NoC/L1 aligned).
//   - Double-buffered ping-pong L1 DRAM prefetch overlaps NoC latency with RV32I compute.
//   - Pure RV32I 2-level Carry-Save Adder (CSA) + 4-bit nibble SWAR 384-bit Hamming distance:
//     * ZERO __mulsi3 software multiplies (Grayskull BRISC/NCRISC lack hardware MUL)
//     * ZERO branch mispredicts inside Hamming kernel
//     * ZERO large stack arrays (respects MEM_BRISC_STACK_SIZE = 752 B; Top-K lives in L1 CBs!)
//   - Packed (dist << 23) | (doc_id & 0x7FFFFF) enables 1-compare deterministic tie-breaking
//     for up to 8.38M papers/shard, writing ONLY 1 page (4 KB) per core back to DRAM.

#include <cstdint>
#include "dataflow_api.h"

#ifndef FORCE_INLINE
#define FORCE_INLINE __attribute__((always_inline)) inline
#endif

static constexpr uint32_t PAGE_BYTES      = 4096u;
static constexpr uint32_t DOCS_PER_PAGE   = 64u;
static constexpr uint32_t WORDS_PER_DOC   = 16u;  // 12 code words (384 bits) + 4 metadata words
static constexpr uint32_t CODE_WORDS      = 12u;
static constexpr uint32_t TOPK_K          = 16u;
static constexpr uint32_t TOPK_K_SHIFT    = 4u;   // 1 << 4 == 16
static constexpr uint32_t MAX_QUERIES     = 64u;  // 64 * 16 = 1024 uint32_t == 4096 B output page
static constexpr uint32_t SENTINEL_ENTRY  = 0xFFFFFFFFu;

// 3:2 Carry-Save Adder: pop(a) + pop(b) + pop(c) == pop(ones) + 2 * pop(twos)
#define CSA32(ones, twos, a, b, c)     \
    do {                               \
        uint32_t _u = (a) ^ (b);       \
        (ones) = _u ^ (c);             \
        (twos) = ((a) & (b)) | (_u & (c)); \
    } while (0)

// Reduce 32-bit word into 8 x 4-bit nibbles (each nibble in 0..4) — 7 pure RV32I ops, ZERO MUL
FORCE_INLINE uint32_t nibble_pop32(uint32_t v) {
    v = v - ((v >> 1) & 0x55555555u);
    return (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
}

// 100% Exact 384-bit (12 x uint32_t) Hamming distance via 2-level CSA + nibble SWAR (~75 RV32I ops)
// Reads q/d directly from 1-cycle L1 SRAM (avoids GCC -Os spilling 12 query words to stack!)
FORCE_INLINE uint32_t hamming_384_csa_rv32i(
    const uint32_t* __restrict__ q,
    const uint32_t* __restrict__ d)
{
    uint32_t o0, t0, o1, t1, o2, t2;
    CSA32(o0, t0, q[0] ^ d[0], q[1] ^ d[1], q[2] ^ d[2]);
    CSA32(o1, t1, q[3] ^ d[3], q[4] ^ d[4], q[5] ^ d[5]);
    CSA32(o2, t2, q[6] ^ d[6], q[7] ^ d[7], q[8] ^ d[8]);

    uint32_t oo, ot, to, f0;
    CSA32(oo, ot, o0, o1, o2);
    CSA32(to, f0, t0, t1, t2);

    uint32_t o3, t3, t_fin, f1;
    CSA32(o3, t3, q[9] ^ d[9], q[10] ^ d[10], q[11] ^ d[11]);
    CSA32(t_fin, f1, to, t3, ot);

    // Total = pop(oo) + pop(o3) + 2*pop(t_fin) + 4*(pop(f0) + pop(f1))
    const uint32_t n1 = nibble_pop32(oo) + nibble_pop32(o3);      // each nibble in 0..8
    const uint32_t n2 = nibble_pop32(t_fin);                      // each nibble in 0..4
    const uint32_t n4 = nibble_pop32(f0) + nibble_pop32(f1);      // each nibble in 0..8

    constexpr uint32_t M4 = 0x0F0F0F0Fu;
    const uint32_t b1 = (n1 & M4) + ((n1 >> 4) & M4);             // each byte in 0..16
    const uint32_t b2 = (n2 & M4) + ((n2 >> 4) & M4);             // each byte in 0..8
    const uint32_t b4 = (n4 & M4) + ((n4 >> 4) & M4);             // each byte in 0..16

    // Max per byte = 16 + 16 + 64 = 96 <= 255 (ZERO byte carry!)
    // Fold 4 bytes into two 16-bit lanes first so bit 8 (dist >= 256) never collides with byte 1!
    const uint32_t acc = b1 + (b2 << 1) + (b4 << 2);
    const uint32_t lo  = (acc & 0x00FF00FFu) + ((acc >> 8) & 0x00FF00FFu);
    return (lo + (lo >> 16)) & 0x1FFu;
}

void kernel_main() {
    constexpr uint32_t cb_query = get_compile_time_arg_val(0); // 2 pages: page0=queries, page1=worst_val/worst_idx
    constexpr uint32_t cb_docs  = get_compile_time_arg_val(1); // 2 pages: double-buffered ping-pong DRAM doc pages
    constexpr uint32_t cb_out   = get_compile_time_arg_val(2); // 1 page:  Q x K packed Top-K entries

    const uint32_t query_addr    = get_arg_val<uint32_t>(0);
    const uint32_t corpus_addr   = get_arg_val<uint32_t>(1);
    const uint32_t out_addr      = get_arg_val<uint32_t>(2);
    const uint32_t num_queries   = get_arg_val<uint32_t>(3);
    const uint32_t start_page    = get_arg_val<uint32_t>(4);
    const uint32_t num_pages     = get_arg_val<uint32_t>(5);
    const uint32_t out_page_id   = get_arg_val<uint32_t>(6);
    const uint32_t total_docs    = get_arg_val<uint32_t>(7);

    if (num_pages == 0u || num_queries == 0u) return;
    const uint32_t Q = (num_queries <= MAX_QUERIES) ? num_queries : MAX_QUERIES;

    const InterleavedAddrGen<true> s_query  = {.bank_base_address = query_addr,  .page_size = PAGE_BYTES};
    const InterleavedAddrGen<true> s_corpus = {.bank_base_address = corpus_addr, .page_size = PAGE_BYTES};
    const InterleavedAddrGen<true> s_out    = {.bank_base_address = out_addr,    .page_size = PAGE_BYTES};

    // L1 buffer pointers (zero large stack arrays — safely well under 752 B BRISC stack limit!)
    const uint32_t q_l1_addr     = get_write_ptr(cb_query);
    const uint32_t docs_l1_ping  = get_write_ptr(cb_docs);
    const uint32_t docs_l1_pong  = docs_l1_ping + PAGE_BYTES;
    const uint32_t out_l1_addr   = get_write_ptr(cb_out);

    volatile uint32_t* q_base     = reinterpret_cast<volatile uint32_t*>(q_l1_addr);
    volatile uint32_t* worst_val  = reinterpret_cast<volatile uint32_t*>(q_l1_addr + PAGE_BYTES);
    volatile uint32_t* worst_idx  = worst_val + MAX_QUERIES;
    volatile uint32_t* out_base   = reinterpret_cast<volatile uint32_t*>(out_l1_addr);

    // 1. Async read query page + first corpus page concurrently!
    noc_async_read_page(0u, s_query, q_l1_addr);
    noc_async_read_page(start_page, s_corpus, docs_l1_ping);

    // Initialize local Top-K L1 table to sentinel (0xFFFFFFFF) while DRAM reads are in flight
    const uint32_t out_words = Q << TOPK_K_SHIFT;
    for (uint32_t i = 0u; i < out_words; ++i) {
        out_base[i] = SENTINEL_ENTRY;
    }
    for (uint32_t q = 0u; q < Q; ++q) {
        worst_val[q] = SENTINEL_ENTRY;
        worst_idx[q] = 0u;
    }

    noc_async_read_barrier();
    asm volatile("" ::: "memory");

    // 2. Double-buffered ping-pong scan over assigned corpus pages
    for (uint32_t p = 0u; p < num_pages; ++p) {
        const uint32_t cur_page_id = start_page + p;
        const uint32_t cur_l1 = (p & 1u) ? docs_l1_pong : docs_l1_ping;
        const uint32_t nxt_l1 = (p & 1u) ? docs_l1_ping : docs_l1_pong;

        // Overlap next DRAM page fetch with current page RV32I Hamming Top-K computation
        if (p + 1u < num_pages) {
            noc_async_read_page(cur_page_id + 1u, s_corpus, nxt_l1);
        }

        const uint32_t page_doc_base = cur_page_id << 6;
        uint32_t valid_docs = DOCS_PER_PAGE;
        if (page_doc_base >= total_docs) {
            valid_docs = 0u;
        } else if (page_doc_base + DOCS_PER_PAGE > total_docs) {
            valid_docs = total_docs - page_doc_base;
        }

        const uint32_t* page_words = reinterpret_cast<const uint32_t*>(cur_l1);

        // Query-outer loop: keeps worst_dist in register; skips bit-packing on >99.9% rejected docs!
        for (uint32_t q = 0u; q < Q; ++q) {
            const uint32_t* q_ptr = reinterpret_cast<const uint32_t*>(q_l1_addr) + (q << 4);
            uint32_t* topk_q      = reinterpret_cast<uint32_t*>(out_l1_addr) + (q << TOPK_K_SHIFT);
            uint32_t w_val  = worst_val[q];
            uint32_t w_dist = w_val >> 23;
            uint32_t w_idx  = worst_idx[q];

            const uint32_t* d_ptr = page_words;
            const uint32_t* d_end = page_words + (valid_docs << 4);
            uint32_t doc_id = page_doc_base;

            for (; d_ptr < d_end; d_ptr += WORDS_PER_DOC, ++doc_id) {
                const uint32_t dist = hamming_384_csa_rv32i(q_ptr, d_ptr);
                if (__builtin_expect(dist <= w_dist, 0)) {
                    const uint32_t cand = (dist << 23) | (doc_id & 0x7FFFFFu);
                    if (cand < w_val) {
                        topk_q[w_idx] = cand;
                        uint32_t new_w = topk_q[0];
                        uint32_t new_i = 0u;
                        for (uint32_t k = 1u; k < TOPK_K; ++k) {
                            const uint32_t v = topk_q[k];
                            if (v > new_w) {
                                new_w = v;
                                new_i = k;
                            }
                        }
                        w_val  = new_w;
                        w_dist = new_w >> 23;
                        w_idx  = new_i;
                    }
                }
            }

            worst_val[q] = w_val;
            worst_idx[q] = w_idx;
        }

        if (p + 1u < num_pages) {
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
        }
    }

    asm volatile("" ::: "memory");
    // 3. Write ONLY 1 single 4096 B page of local Top-K results back to DRAM!
    noc_async_write(out_l1_addr, get_noc_addr(out_page_id, s_out), PAGE_BYTES);
    noc_async_write_barrier();
}
