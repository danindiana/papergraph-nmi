#pragma once
// SPDX-FileCopyrightText: © 2026 PaperGraph NMI Contributors
// SPDX-License-Identifier: MIT
//
// PaperGraph NMI — C++20 AVX2/F16C/FMA SIMD Vector Store, ABTT & Discovery Engine
// Migrates performance-critical numerical routines from Python (nmi_store.py,
// nmi_indexer.py, neural_tools.py, eval_phase6_discovery.py) into zero-overhead C++20.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#define PGNMI_HAS_AVX2_F16C 1
#else
#define PGNMI_HAS_AVX2_F16C 0
#endif

namespace pgnmi::simd {

// Exact IEEE-754 binary16 -> binary32 scalar conversion (fallback / edge elements)
inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Exact IEEE-754 binary32 -> binary16 scalar conversion (round-to-nearest-even)
inline uint16_t f32_to_f16_scalar(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        frac = (frac | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((frac + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (((bits >> 23) & 0xFFu) == 0xFFu && frac != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u); // qNaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    const uint32_t round_bit = 0x00001000u;
    uint32_t half_frac = (frac + round_bit) >> 13;
    if (half_frac == 0x0400u) {
        half_frac = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_frac);
}

// IEEE-754 BF16 round-to-nearest-even (matches Tenstorrent Grayskull BFLOAT16 tile format)
inline float quantize_bf16_rtn(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// High-speed AVX2 + F16C + FMA dot product of a float16 slab row against a float32 query vector
inline float dot_f16_f32(const uint16_t* row_f16, const float* q_f32, size_t dim) noexcept {
    size_t i = 0;
    float total = 0.0f;
#if PGNMI_HAS_AVX2_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= dim; i += 16) {
        __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_f16 + i));
        __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_f16 + i + 8));
        __m256 v0  = _mm256_cvtph_ps(h0);
        __m256 v1  = _mm256_cvtph_ps(h1);
        __m256 q0  = _mm256_loadu_ps(q_f32 + i);
        __m256 q1  = _mm256_loadu_ps(q_f32 + i + 8);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(v0, q0, acc0);
        acc1 = _mm256_fmadd_ps(v1, q1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v0, q0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v1, q1));
#endif
    }
    __m256 sum8 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= dim; i += 8) {
        __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_f16 + i));
        __m256 v0  = _mm256_cvtph_ps(h0);
        __m256 q0  = _mm256_loadu_ps(q_f32 + i);
        sum8 = _mm256_add_ps(sum8, _mm256_mul_ps(v0, q0));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, sum8);
    total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + (lanes[4] + lanes[5]) + (lanes[6] + lanes[7]);
#endif
    for (; i < dim; ++i) {
        total += f16_to_f32_scalar(row_f16[i]) * q_f32[i];
    }
    return std::isfinite(total) ? total : -std::numeric_limits<float>::infinity();
}

struct SearchHit {
    uint32_t row_idx;
    float score;
};

// Exact Top-K cosine search over a contiguous float16 slab with NaN/Inf sanitization
inline std::vector<SearchHit> search_f16_slab_topk(
    const uint16_t* slab_f16,
    size_t count,
    size_t dim,
    const float* query_raw,
    size_t top_k,
    float min_score = -1.0f)
{
    if (!slab_f16 || !query_raw || count == 0 || dim == 0 || top_k == 0 || std::isnan(min_score)) {
        return {};
    }
    std::vector<float> q(dim);
    double norm_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(query_raw[i])) return {};
        q[i] = query_raw[i];
        norm_sq += static_cast<double>(query_raw[i]) * query_raw[i];
    }
    if (!std::isfinite(norm_sq) || norm_sq <= 1e-24) return {};
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (size_t i = 0; i < dim; ++i) q[i] *= inv_norm;

    const size_t k = std::min(top_k, count);
    auto cmp = [](const SearchHit& a, const SearchHit& b) {
        return (a.score > b.score) || (a.score == b.score && a.row_idx < b.row_idx);
    };
    std::priority_queue<SearchHit, std::vector<SearchHit>, decltype(cmp)> min_heap(cmp);

    for (size_t r = 0; r < count; ++r) {
        const float s = dot_f16_f32(slab_f16 + r * dim, q.data(), dim);
        if (!std::isfinite(s) || s < min_score) continue;
        if (min_heap.size() < k) {
            min_heap.push({static_cast<uint32_t>(r), s});
        } else if (s > min_heap.top().score) {
            min_heap.pop();
            min_heap.push({static_cast<uint32_t>(r), s});
        }
    }

    std::vector<SearchHit> out;
    out.reserve(min_heap.size());
    while (!min_heap.empty()) {
        out.push_back(min_heap.top());
        min_heap.pop();
    }
    std::sort(out.begin(), out.end(), [](const SearchHit& a, const SearchHit& b) {
        return (a.score > b.score) || (a.score == b.score && a.row_idx < b.row_idx);
    });
    return out;
}

// Fit ABTT isotropic centering mean [D] and orthogonal projection matrix P_nmi = I - alpha * Q Q^T [D x D]
struct ABTTModel {
    size_t dim = 0;
    size_t n_pcs = 2;
    float strength = 0.70f;
    std::vector<float> mean;      // [D]
    std::vector<float> proj_mat;  // [D x D] row-major
};

inline ABTTModel fit_abtt_projection(
    const float* X,
    size_t N,
    size_t D,
    size_t n_pcs = 2,
    float strength = 0.70f,
    size_t power_iters = 24)
{
    ABTTModel m;
    m.dim = D;
    m.n_pcs = std::min(n_pcs, D);
    m.strength = strength;
    m.mean.assign(D, 0.0f);
    m.proj_mat.assign(D * D, 0.0f);
    for (size_t i = 0; i < D; ++i) m.proj_mat[i * D + i] = 1.0f;
    if (N == 0 || D == 0) return m;

    // 1. Compute corpus mean in FP64
    std::vector<double> mean64(D, 0.0);
    for (size_t r = 0; r < N; ++r) {
        const float* row = X + r * D;
        for (size_t c = 0; c < D; ++c) mean64[c] += row[c];
    }
    const double inv_n = 1.0 / static_cast<double>(N);
    for (size_t c = 0; c < D; ++c) m.mean[c] = static_cast<float>(mean64[c] * inv_n);

    // 2. Centered matrix Xc
    std::vector<float> Xc(N * D);
    for (size_t r = 0; r < N; ++r) {
        const float* src = X + r * D;
        float* dst = Xc.data() + r * D;
        for (size_t c = 0; c < D; ++c) dst[c] = src[c] - m.mean[c];
    }

    // 3. Deflated power iteration for top-k principal components Q [k x D]
    std::vector<std::vector<double>> pcs;
    pcs.reserve(m.n_pcs);
    for (size_t k = 0; k < m.n_pcs; ++k) {
        std::vector<double> v(D, 0.0);
        for (size_t c = 0; c < D; ++c) {
            v[c] = std::sin(static_cast<double>((k + 1) * 131 + c * 17));
        }
        auto ortho_norm = [&](std::vector<double>& vec) {
            for (const auto& prev : pcs) {
                double dot = 0.0;
                for (size_t c = 0; c < D; ++c) dot += vec[c] * prev[c];
                for (size_t c = 0; c < D; ++c) vec[c] -= dot * prev[c];
            }
            double n2 = 0.0;
            for (size_t c = 0; c < D; ++c) n2 += vec[c] * vec[c];
            double inv = (n2 > 1e-24) ? (1.0 / std::sqrt(n2)) : 0.0;
            for (size_t c = 0; c < D; ++c) vec[c] *= inv;
        };
        ortho_norm(v);

        std::vector<double> next_v(D, 0.0);
        for (size_t it = 0; it < power_iters; ++it) {
            std::fill(next_v.begin(), next_v.end(), 0.0);
            for (size_t r = 0; r < N; ++r) {
                const float* row = Xc.data() + r * D;
                double proj = 0.0;
                for (size_t c = 0; c < D; ++c) proj += static_cast<double>(row[c]) * v[c];
                for (size_t c = 0; c < D; ++c) next_v[c] += proj * static_cast<double>(row[c]);
            }
            ortho_norm(next_v);
            v.swap(next_v);
        }
        pcs.push_back(std::move(v));
    }

    // 4. Assemble P_nmi = I - alpha * sum_k (q_k q_k^T)
    for (size_t r = 0; r < D; ++r) {
        for (size_t c = 0; c < D; ++c) {
            double sub = 0.0;
            for (const auto& q : pcs) sub += q[r] * q[c];
            const double ident = (r == c) ? 1.0 : 0.0;
            m.proj_mat[r * D + c] = static_cast<float>(ident - static_cast<double>(strength) * sub);
        }
    }
    return m;
}

// Apply ABTT projection + L2 unit normalization (FP32 host SIMD fast path)
inline std::vector<float> apply_abtt_l2norm(
    const float* X,
    size_t N,
    const ABTTModel& model)
{
    const size_t D = model.dim;
    std::vector<float> out(N * D, 0.0f);
    std::vector<float> centered(D, 0.0f);
    for (size_t r = 0; r < N; ++r) {
        const float* src = X + r * D;
        for (size_t c = 0; c < D; ++c) centered[c] = src[c] - model.mean[c];
        float* dst = out.data() + r * D;
        double n2 = 0.0;
        for (size_t j = 0; j < D; ++j) {
            double acc = 0.0;
            for (size_t i = 0; i < D; ++i) {
                acc += static_cast<double>(centered[i]) * static_cast<double>(model.proj_mat[i * D + j]);
            }
            dst[j] = static_cast<float>(acc);
            n2 += acc * acc;
        }
        const float inv = (n2 > 1e-24) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
        for (size_t j = 0; j < D; ++j) dst[j] *= inv;
    }
    return out;
}

// Reciprocal Rank Fusion (RRF) across ranked lists (migrated from neural_tools.py)
struct RRFItem {
    std::string id;
    double rrf_score;
};

inline std::vector<RRFItem> rrf_fuse(
    const std::vector<std::vector<std::string>>& ranked_lists,
    double k_const = 60.0)
{
    std::unordered_map<std::string, double> scores;
    for (const auto& list : ranked_lists) {
        for (size_t rank = 0; rank < list.size(); ++rank) {
            scores[list[rank]] += 1.0 / (k_const + static_cast<double>(rank + 1));
        }
    }
    std::vector<RRFItem> out;
    out.reserve(scores.size());
    for (auto& kv : scores) out.push_back({kv.first, kv.second});
    std::sort(out.begin(), out.end(), [](const RRFItem& a, const RRFItem& b) {
        return (a.rrf_score > b.rrf_score) || (a.rrf_score == b.rrf_score && a.id < b.id);
    });
    return out;
}

// Exact ROC-AUC + Pos/Neg separation (migrated from eval_phase6_discovery.py)
struct DiscoveryEvalMetrics {
    double auroc = 0.0;
    double mean_pos = 0.0;
    double mean_neg = 0.0;
    double separation = 0.0;
    size_t n_pos = 0;
    size_t n_neg = 0;
};

inline DiscoveryEvalMetrics eval_roc_auc(
    const std::vector<double>& pos_scores,
    const std::vector<double>& neg_scores)
{
    DiscoveryEvalMetrics m;
    m.n_pos = pos_scores.size();
    m.n_neg = neg_scores.size();
    if (m.n_pos == 0 || m.n_neg == 0) return m;
    double sum_p = 0.0, sum_n = 0.0;
    for (double p : pos_scores) sum_p += p;
    for (double n : neg_scores) sum_n += n;
    m.mean_pos = sum_p / static_cast<double>(m.n_pos);
    m.mean_neg = sum_n / static_cast<double>(m.n_neg);
    m.separation = m.mean_pos - m.mean_neg;
    double wins = 0.0;
    for (double p : pos_scores) {
        for (double n : neg_scores) {
            if (p > n) wins += 1.0;
            else if (p == n) wins += 0.5;
        }
    }
    m.auroc = wins / static_cast<double>(m.n_pos * m.n_neg);
    return m;
}

} // namespace pgnmi::simd
