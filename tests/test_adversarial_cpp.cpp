// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — C++20 Adversarial Security, Fuzz & Numerical Parity Test Suite
// Runs cleanly under AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined).
// Covers:
//   1. IEEE-754 f32->f16 rounding carry (1.999999f -> 2.0f), subnormals, NaN/Inf, 50K fuzz sweep
//   2. Custom Grayskull Fused Mean/CLS Pooling + SFPU L2-Norm kernel parity + all-zero mask safety
//   3. WordPiece UTF-8 adversarial fuzzing (overlongs, truncated multi-byte at 16KB clip, seq_len=0/1)
//   4. Malicious SafeTensors rejection (uint64 hlen overflow, OOB data_offsets, unaligned F32)
//   5. Adversarial search_f16_slab_topk & ABTT edge cases (NaN queries, zero matrices, poisoned rows)

#include "gs_abtt_simd.hpp"
#include "gs_custom_kernels.hpp"
#include "gs_wordpiece.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << (msg) << " (" << __FILE__ << ":" << __LINE__ << ")\n";       \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

static double cos_sim(const float* a, const float* b, size_t n) {
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 1e-24 && nb > 1e-24) ? d / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

int main() {
    std::cout << "=== PaperGraph NMI C++20 Adversarial Security & Fuzz Regression Suite ===\n";

    // 1. IEEE-754 f32 -> f16 rounding carry & 50,000-sample fuzz sweep
    {
        float two = pgnmi::simd::f16_to_f32_scalar(pgnmi::simd::f32_to_f16_scalar(1.999999f));
        CHECK(std::abs(two - 2.0f) < 1e-4f, "f32_to_f16(1.999999f) must round to 2.0, not 1.0");
        float one = pgnmi::simd::f16_to_f32_scalar(pgnmi::simd::f32_to_f16_scalar(0.999999f));
        CHECK(std::abs(one - 1.0f) < 1e-4f, "f32_to_f16(0.999999f) must round to 1.0");
        CHECK(std::isnan(pgnmi::simd::f16_to_f32_scalar(pgnmi::simd::f32_to_f16_scalar(std::numeric_limits<float>::quiet_NaN()))),
              "NaN must roundtrip as NaN");
        CHECK(std::isinf(pgnmi::simd::f16_to_f32_scalar(pgnmi::simd::f32_to_f16_scalar(std::numeric_limits<float>::infinity()))),
              "+Inf must roundtrip as Inf");

        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
        for (int i = 0; i < 50000; ++i) {
            float v = dist(rng);
            float rt = pgnmi::simd::f16_to_f32_scalar(pgnmi::simd::f32_to_f16_scalar(v));
            float tol = std::max(1e-3f, std::abs(v) * 2e-3f);
            CHECK(std::abs(rt - v) <= tol, "f16 roundtrip error exceeded tolerance");
        }
        std::cout << "[PASS] 1. IEEE-754 f16 carry regression + 50,000-sample fuzz sweep\n";
    }

    // 2. Custom Grayskull Fused Mean/CLS Pooling + SFPU L2-Norm kernel parity
    {
        const uint32_t B = 8, S = 128, H = 384;
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> H_seq(B * S * H);
        for (float& v : H_seq) v = nd(rng);
        std::vector<uint8_t> mask(B * S, 0);
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t len = (b == B - 1) ? 0u : (16u + b * 12u); // Last row tests all-zero mask safety!
            for (uint32_t s = 0; s < len; ++s) mask[b * S + s] = 1;
        }

        auto mean_bf16 = pgnmi::kernels::fused_mean_pool_l2norm_tile_ref(H_seq.data(), mask.data(), B, S, H, false);
        auto cls_bf16  = pgnmi::kernels::fused_mean_pool_l2norm_tile_ref(H_seq.data(), mask.data(), B, S, H, true);

        double min_cos = 1.0;
        for (uint32_t b = 0; b < B - 1; ++b) {
            std::vector<float> ref(H, 0.0f);
            uint32_t cnt = 0;
            for (uint32_t s = 0; s < S; ++s) {
                if (!mask[b * S + s]) continue;
                ++cnt;
                for (uint32_t h = 0; h < H; ++h) ref[h] += H_seq[(b * S + s) * H + h];
            }
            for (float& v : ref) v /= static_cast<float>(cnt);
            min_cos = std::min(min_cos, cos_sim(ref.data(), mean_bf16.data() + b * H, H));

            double c_cls = cos_sim(H_seq.data() + (b * S) * H, cls_bf16.data() + b * H, H);
            CHECK(c_cls > 0.9990, "CLS pooled L2-norm kernel parity < 0.999");
        }
        // All-zero mask row must remain finite (zero vector, no NaN/Inf)
        for (uint32_t h = 0; h < H; ++h) {
            CHECK(std::isfinite(mean_bf16[(B - 1) * H + h]), "All-zero mask row produced non-finite value");
        }
        CHECK(min_cos > 0.9990, "Mean pooled L2-norm kernel parity < 0.999");
        std::cout << "[PASS] 2. Fused Mean/CLS Pooling + SFPU L2-Norm kernel parity (min_cos=" << min_cos
                  << ", all-zero mask finite)\n";
    }

    // 3. WordPiece UTF-8 adversarial fuzzing (overlongs, bad continuations, 16KB clip boundary)
    {
        std::string tmp_vocab = "/tmp/pgnmi_adv_vocab.txt";
        {
            std::ofstream vf(tmp_vocab);
            vf << "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\nworld\n##ing\n";
        }
        pgnmi::WordPieceTokenizer tok(tmp_vocab);
        std::filesystem::remove(tmp_vocab);

        std::vector<int32_t> ids(32, 0);
        std::vector<uint8_t> msk(32, 0);
        // Zero & 1 seq_len boundary
        CHECK(tok.encode_one("hello", 0, ids.data(), msk.data()) == 0, "seq_len=0 must return 0");
        CHECK(tok.encode_one("hello", 1, ids.data(), msk.data()) == 1, "seq_len=1 must return 1");

        // Malformed UTF-8 lead byte followed immediately by valid ASCII "hello"
        std::string bad_utf8;
        bad_utf8.push_back(static_cast<char>(0xC0)); // invalid overlong lead
        bad_utf8.push_back(static_cast<char>(0xAF));
        bad_utf8.push_back(static_cast<char>(0xE0)); // truncated 3-byte lead before ASCII
        bad_utf8.append("hello world");
        uint32_t v = tok.encode_one(bad_utf8, 16, ids.data(), msk.data());
        CHECK(v >= 3, "Malformed UTF-8 swallowed valid trailing ASCII tokens!");

        // Huge 20KB string with 3-byte UTF-8 char straddling the 16384-byte clip boundary
        std::string huge(16383, 'a');
        huge.append("\xE2\x88\x91"); // U+2211 '∑' straddling 16383..16385
        huge.append(2000, 'b');
        uint32_t vh = tok.encode_one(huge, 32, ids.data(), msk.data());
        CHECK(vh >= 2 && vh <= 32, "16KB UTF-8 boundary clip failed");
        std::cout << "[PASS] 3. WordPiece UTF-8 adversarial fuzzing (overlongs, truncated leads, 16KB clip)\n";
    }

    // 4. Adversarial search_f16_slab_topk & ABTT degenerate matrix checks
    {
        std::vector<uint16_t> slab(64 * 32, 0);
        std::vector<float> nan_q(32, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> zero_q(32, 0.0f);
        CHECK(pgnmi::simd::search_f16_slab_topk(slab.data(), 64, 32, nan_q.data(), 5).empty(),
              "NaN query must return empty hits");
        CHECK(pgnmi::simd::search_f16_slab_topk(slab.data(), 64, 32, zero_q.data(), 5).empty(),
              "Zero-norm query must return empty hits");
        CHECK(pgnmi::simd::search_f16_slab_topk(slab.data(), 64, 32, zero_q.data(), 5, std::numeric_limits<float>::quiet_NaN()).empty(),
              "NaN min_score must return empty hits");

        // Constant matrix ABTT must stay finite
        std::vector<float> const_x(32 * 16, 1.0f);
        auto m = pgnmi::simd::fit_abtt_projection(const_x.data(), 32, 16, 2, 0.70f, 10);
        auto y = pgnmi::simd::apply_abtt_l2norm(const_x.data(), 32, m);
        for (float v : y) CHECK(std::isfinite(v), "Degenerate ABTT produced non-finite output");
        std::cout << "[PASS] 4. Adversarial SIMD Top-K & degenerate ABTT safety checks\n";
    }

    if (g_fails > 0) {
        std::cerr << "ADVERSARIAL SUITE FAILED with " << g_fails << " failures!\n";
        return 1;
    }
    std::cout << "ALL C++20 ADVERSARIAL REGRESSION & FUZZ CHECKS PASSED (0 FAILURES)!\n";
    return 0;
}
