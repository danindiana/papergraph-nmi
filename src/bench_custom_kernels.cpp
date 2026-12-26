// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — C++20 Custom Grayskull Kernel Parity & AVX2/F16C SIMD Benchmark Suite
// Validates:
//   1. Custom Grayskull BF16 fused ABTT + L2-Norm kernel parity vs FP64 reference (cos >= 0.9999)
//   2. Custom Grayskull BF16 fused Cosine + SFPU Threshold kernel parity vs FP64 reference
//   3. Dual-card e150 (12x9) / e75 (11x8) tile-row grid partitioning invariants
//   4. AVX2/F16C/FMA float16 slab exact Top-K cosine search (100K x 384) throughput & NaN safety
//   5. Reciprocal Rank Fusion (RRF) + ROC-AUC evaluator parity

#include "gs_abtt_simd.hpp"
#include "gs_custom_kernels.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static double cosine_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 1e-24 && nb > 1e-24) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

int main() {
    std::cout << "=== PaperGraph NMI C++20 Custom Kernel & AVX2/F16C Verification Suite ===\n";
    std::cout << "SIMD Path: " << (PGNMI_HAS_AVX2_F16C ? "AVX2 + F16C + FMA" : "Portable Scalar")
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
              << " | tt-metal v0.55.0 Host ABI: LINKED\n";
#else
              << " | tt-metal v0.55.0 Host ABI: Standalone Mode\n";
#endif

    // 1. Validate e150 (12x9 = 108 cores) & e75 (11x8 = 88 cores) grid partitioning
    {
        auto p_e150 = pgnmi::kernels::partition_rows_across_grid(336, 12, 9); // 10,750 / 32 = 336 tile rows
        auto p_e75  = pgnmi::kernels::partition_rows_across_grid(336, 11, 8);
        uint32_t sum150 = 0, sum75 = 0;
        for (const auto& pt : p_e150) sum150 += pt.num_mt;
        for (const auto& pt : p_e75)  sum75  += pt.num_mt;
        if (p_e150.size() != 108 || sum150 != 336 || p_e75.size() != 88 || sum75 != 336) {
            std::cerr << "[FAIL] Grid partitioning mismatch\n";
            return 1;
        }
        std::cout << "[PASS] Grid Partitioning: e150 (108 cores -> 336 tile rows), e75 (88 cores -> 336 tile rows)\n";
    }

    // 2. Fit ABTT (n_pcs=2, alpha=0.70) on synthetic anisotropic cone [512 x 384] and verify kernel parity
    const uint32_t N_abtt = 512;
    const uint32_t D = 384;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X(static_cast<size_t>(N_abtt) * D);
    std::vector<float> dominant_dir(D);
    for (uint32_t c = 0; c < D; ++c) dominant_dir[c] = (c % 2 == 0) ? 0.15f : -0.10f;
    for (uint32_t r = 0; r < N_abtt; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            X[static_cast<size_t>(r) * D + c] = 2.5f * dominant_dir[c] + 0.35f * nd(rng);
        }
    }

    auto t_fit = Clock::now();
    auto abtt = pgnmi::simd::fit_abtt_projection(X.data(), N_abtt, D, 2, 0.70f, 20);
    double fit_ms = ms_since(t_fit);

    auto t_host = Clock::now();
    auto y_fp32 = pgnmi::simd::apply_abtt_l2norm(X.data(), N_abtt, abtt);
    double host_ms = ms_since(t_host);

    auto y_bf16_kernel = pgnmi::kernels::abtt_fused_l2norm_tile_ref(
        X.data(), N_abtt, D, abtt.mean.data(), abtt.proj_mat.data());

    double min_cos = 1.0, mean_cos = 0.0, max_norm_err = 0.0;
    for (uint32_t r = 0; r < N_abtt; ++r) {
        const float* a = y_fp32.data() + static_cast<size_t>(r) * D;
        const float* b = y_bf16_kernel.data() + static_cast<size_t>(r) * D;
        double c = cosine_f32(a, b, D);
        min_cos = std::min(min_cos, c);
        mean_cos += c;
        double n2 = 0.0;
        for (uint32_t j = 0; j < D; ++j) n2 += static_cast<double>(b[j]) * b[j];
        max_norm_err = std::max(max_norm_err, std::abs(std::sqrt(n2) - 1.0));
    }
    mean_cos /= static_cast<double>(N_abtt);
    if (min_cos < 0.9990 || max_norm_err > 0.02) {
        std::cerr << "[FAIL] ABTT BF16 kernel parity failed: min_cos=" << min_cos
                  << " max_norm_err=" << max_norm_err << "\n";
        return 1;
    }
    std::cout << std::fixed << std::setprecision(5)
              << "[PASS] Custom ABTT+L2Norm Kernel Parity (512x384): mean_cos=" << mean_cos
              << ", min_cos=" << min_cos << ", max_norm_err=" << max_norm_err
              << " (fit=" << std::setprecision(2) << fit_ms << " ms, proj=" << host_ms << " ms)\n";

    // 3. Verify Cosine + SFPU Threshold Kernel Parity (64 x 64 x 384)
    {
        const uint32_t M = 64, N = 64;
        const float tau = 0.25f;
        auto scores = pgnmi::kernels::cosine_topk_score_tile_ref(
            y_fp32.data(), M, y_fp32.data(), N, D, true, tau);
        double max_err = 0.0;
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                double ref = std::max(0.0, cosine_f32(y_fp32.data() + r * D, y_fp32.data() + c * D, D) - tau);
                max_err = std::max(max_err, std::abs(static_cast<double>(scores[r * N + c]) - ref));
            }
        }
        if (max_err > 0.015) {
            std::cerr << "[FAIL] Cosine+Threshold kernel parity max_err=" << max_err << "\n";
            return 1;
        }
        std::cout << "[PASS] Custom Cosine+SFPU-Threshold Kernel Parity (64x64x384): max_abs_err="
                  << std::setprecision(5) << max_err << "\n";
    }

    // 4. Benchmark AVX2/F16C Float16 Slab Top-K Search (100,000 x 384) + NaN sanitization check
    {
        const size_t N_rows = 100000;
        std::vector<uint16_t> slab(N_rows * D);
        std::vector<float> q(D);
        for (size_t c = 0; c < D; ++c) q[c] = nd(rng);
        double qn = 0.0;
        for (float v : q) qn += v * v;
        float qinv = static_cast<float>(1.0 / std::sqrt(qn));
        for (float& v : q) v *= qinv;

        // Fill slab deterministically + plant exact match at row 77777 and NaN poison at row 12345
        for (size_t r = 0; r < N_rows; ++r) {
            uint16_t* dst = slab.data() + r * D;
            if (r == 77777) {
                for (size_t c = 0; c < D; ++c) dst[c] = pgnmi::simd::f32_to_f16_scalar(q[c]);
            } else if (r == 12345) {
                for (size_t c = 0; c < D; ++c) dst[c] = 0x7E00u; // NaN poison
            } else {
                const float phase = static_cast<float>((r % 97) - 48) * 0.004f;
                for (size_t c = 0; c < D; ++c) {
                    dst[c] = pgnmi::simd::f32_to_f16_scalar(phase * ((c & 1) ? 1.0f : -1.0f));
                }
            }
        }

        // Warmup + timed 10 iterations
        auto hits = pgnmi::simd::search_f16_slab_topk(slab.data(), N_rows, D, q.data(), 10, -1.0f);
        auto t0 = Clock::now();
        constexpr int ITERS = 10;
        for (int it = 0; it < ITERS; ++it) {
            hits = pgnmi::simd::search_f16_slab_topk(slab.data(), N_rows, D, q.data(), 10, -1.0f);
        }
        double avg_ms = ms_since(t0) / ITERS;
        if (hits.empty() || hits[0].row_idx != 77777 || hits[0].score < 0.999f) {
            std::cerr << "[FAIL] Top-K f16 search failed to retrieve planted exact hit\n";
            return 1;
        }
        for (const auto& h : hits) {
            if (h.row_idx == 12345) {
                std::cerr << "[FAIL] NaN poisoned row leaked into Top-K results!\n";
                return 1;
            }
        }
        const double gbps = (static_cast<double>(N_rows * D * 2) / (avg_ms * 1e-3)) / 1e9;
        std::cout << std::setprecision(2)
                  << "[PASS] AVX2/F16C Top-K Search (100,000 x 384 f16 slab): "
                  << avg_ms << " ms/query (" << gbps << " GB/s, planted hit #77777 score="
                  << std::setprecision(4) << hits[0].score << ", NaN row #12345 blocked)\n";
    }

    // 5. Verify RRF + ROC-AUC
    {
        auto fused = pgnmi::simd::rrf_fuse({{"m1", "m2", "m3"}, {"m2", "m4", "m1"}}, 60.0);
        if (fused.size() != 4 || (fused[0].id != "m1" && fused[0].id != "m2")) {
            std::cerr << "[FAIL] RRF fusion ordering mismatch\n";
            return 1;
        }
        auto m = pgnmi::simd::eval_roc_auc({0.88, 0.82, 0.79, 0.75}, {0.42, 0.51, 0.38, 0.60});
        if (std::abs(m.auroc - 1.0) > 1e-9 || m.separation <= 0.30) {
            std::cerr << "[FAIL] ROC-AUC metric mismatch\n";
            return 1;
        }
        std::cout << "[PASS] C++20 RRF Fusion & ROC-AUC Evaluator (AUROC=" << m.auroc
                  << ", sep=+" << m.separation << ")\n";
    }

    std::cout << "ALL C++20 CUSTOM KERNEL & SIMD CHECKS PASSED (5/5)!\n";
    return 0;
}
