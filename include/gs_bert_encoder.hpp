#pragma once
// ============================================================================
// PaperGraph NMI — Native C++20 Tenstorrent Grayskull BERT Encoder & Ops Engine
// Supports e150 (12x9) & e75 (11x8) concurrently via tt-metal v0.55.0
// Workloads:
//   1. Batched Transformer Encoder Inference (MiniLM, E5-small, BGE-small)
//   2. On-device Pooling (Mean / CLS) + Slice Readback (128x less PCIe)
//   3. On-device Batched Dense Similarity Matmul (Q @ K^T)
//   4. On-device Dimensionality Reduction / Domain-Debiasing Projection (X @ P)
// ============================================================================
#include "gs_safetensors.hpp"
#include "gs_wordpiece.hpp"
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
#include "gs_custom_kernels.hpp"
#endif

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "ttnn/device.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/matmul/device/matmul_op.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/layernorm/layernorm.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/untilize/untilize.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp"
#include "ttnn/operations/experimental/transformer/nlp_concat_heads/nlp_concat_heads.hpp"
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/bfloat16.hpp>

namespace pgnmi {

using namespace tt::tt_metal;

enum class PrecisionProfile {
    BF16_HIFI4,      // All weights BF16, HiFi4 math, exact approx=false
    BF16_HIFI2,      // All weights BF16, HiFi2 math, approx=false
    MIXED_BFP8_FFN,  // Attn weights BF16 (HiFi2), FFN weights BFP8 (HiFi2)
    BFP8_HIFI2,      // All linear weights BFP8, HiFi2 math, BF16 activations/LN
    BFP8_LOFI,       // All linear weights BFP8, LoFi math, approx=true
};

inline std::string profile_name(PrecisionProfile p) {
    switch (p) {
        case PrecisionProfile::BF16_HIFI4:     return "bf16_hifi4";
        case PrecisionProfile::BF16_HIFI2:     return "bf16_hifi2";
        case PrecisionProfile::MIXED_BFP8_FFN: return "mixed_bfp8_ffn";
        case PrecisionProfile::BFP8_HIFI2:     return "bfp8_hifi2";
        case PrecisionProfile::BFP8_LOFI:      return "bfp8_lofi";
    }
    return "unknown";
}

inline PrecisionProfile parse_profile(const std::string& s) {
    if (s == "bf16_hifi4") return PrecisionProfile::BF16_HIFI4;
    if (s == "bf16_hifi2") return PrecisionProfile::BF16_HIFI2;
    if (s == "mixed_bfp8_ffn") return PrecisionProfile::MIXED_BFP8_FFN;
    if (s == "bfp8_hifi2") return PrecisionProfile::BFP8_HIFI2;
    if (s == "bfp8_lofi") return PrecisionProfile::BFP8_LOFI;
    throw std::runtime_error("Unknown precision profile: " + s);
}

// Helper: Upload FP32 host matrix [R, C] (transposed if transpose=true -> [C, R]) as tiled device tensor
inline Tensor upload_matrix_4d(
    IDevice* dev,
    const float* src,
    uint32_t rows,
    uint32_t cols,
    bool transpose,
    DataType dev_dt,
    const MemoryConfig& mc = ttnn::DRAM_MEMORY_CONFIG)
{
    uint32_t out_r = transpose ? cols : rows;
    uint32_t out_c = transpose ? rows : cols;
    std::vector<bfloat16> buf(static_cast<size_t>(out_r) * out_c);
    if (!transpose) {
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = bfloat16(src[i]);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            const float* rp = src + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                buf[static_cast<size_t>(c) * rows + r] = bfloat16(rp[c]);
            }
        }
    }
    TensorSpec spec(
        ttnn::SimpleShape({1, 1, out_r, out_c}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    Tensor host_t = Tensor::from_vector(std::move(buf), spec);
    // Convert to TILE + target dtype on host before upload (avoids device pad/cast overhead)
    Tensor tiled = host_t.to(Layout::TILE);
    if (dev_dt != DataType::BFLOAT16) {
        tiled = ttnn::to_dtype(tiled, dev_dt);
    }
    return tiled.to(dev, mc);
}

// Helper: Upload 1D bias vector [D] as logical [1, 1, 1, D] in TILE layout (padded to 32 rows)
inline Tensor upload_vec_tiled_bias(
    IDevice* dev,
    const float* src,
    uint32_t D,
    DataType dev_dt = DataType::BFLOAT16,
    const MemoryConfig& mc = ttnn::DRAM_MEMORY_CONFIG)
{
    std::vector<bfloat16> buf(D);
    for (uint32_t c = 0; c < D; ++c) buf[c] = bfloat16(src[c]);
    TensorSpec spec(
        ttnn::SimpleShape({1, 1, 1, D}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    Tensor dev_rm = Tensor::from_vector(std::move(buf), spec).to(dev, mc);
    Tensor tiled = ttnn::tilize_with_zero_padding(dev_rm, mc, dev_dt);
    dev_rm.deallocate(true);
    return tiled;
}

// Compact ROW_MAJOR [1, 1, D/32, 32] norm weight/bias (32x smaller than tiled!)
inline Tensor upload_norm_rm(
    IDevice* dev,
    const float* src,
    uint32_t D,
    const MemoryConfig& mc = ttnn::L1_MEMORY_CONFIG)
{
    std::vector<bfloat16> buf(D);
    for (uint32_t i = 0; i < D; ++i) buf[i] = bfloat16(src[i]);
    TensorSpec spec(
        ttnn::SimpleShape({1, 1, D / 32, 32}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    Tensor host_t = Tensor::from_vector(std::move(buf), spec);
    return host_t.to(dev, mc);
}

struct BertLayerWeights {
    Tensor w_qkv;      // [1, 1, H, 3*H] (transposed from [3*H, H])
    Tensor b_qkv;      // [1, 1, 32, 3*H]
    Tensor w_o;        // [1, 1, H, H]
    Tensor b_o;        // [1, 1, 32, H]
    Tensor ln1_w;      // [1, 1, H/32, 32] ROW_MAJOR in L1
    Tensor ln1_b;      // [1, 1, H/32, 32] ROW_MAJOR in L1
    Tensor w_ff1;      // [1, 1, H, FFN]
    Tensor b_ff1;      // [1, 1, 32, FFN]
    Tensor w_ff2;      // [1, 1, FFN, H]
    Tensor b_ff2;      // [1, 1, 32, H]
    Tensor ln2_w;      // [1, 1, H/32, 32] ROW_MAJOR in L1
    Tensor ln2_b;      // [1, 1, H/32, 32] ROW_MAJOR in L1
};

struct StageTimingsMs {
    double host_emb_ms = 0.0;
    double h2d_ms = 0.0;
    double qkv_ms = 0.0;
    double attn_ms = 0.0;
    double out_ln_ms = 0.0;
    double ffn_ln_ms = 0.0;
    double pool_d2h_ms = 0.0;
    double total_ms = 0.0;
};

class GrayskullBertEncoder {
    IDevice* dev_ = nullptr;
    int dev_id_ = 0;
    BertConfig cfg_;
    PrecisionProfile profile_ = PrecisionProfile::BFP8_HIFI2;
    bool loaded_ = false;
    bool use_l1_weights_ = false;
    std::mutex dev_mtx_; // serializes command queue submission to this card

    // Host embedding tables (FP32 — fast AVX2 lookup + exact FP32 embedding LayerNorm)
    std::vector<float> word_emb_;       // [V, H]
    std::vector<float> pos_emb_;        // [max_pos, H]
    std::vector<float> tok_type_emb0_;  // [H]
    std::vector<float> emb_ln_w_;       // [H]
    std::vector<float> emb_ln_b_;       // [H]

    // On-device transformer layer weights
    std::vector<BertLayerWeights> layers_;

    // Compute kernel configs
    ttnn::GrayskullComputeKernelConfig lin_cfg_;
    ttnn::GrayskullComputeKernelConfig attn_cfg_;
    ttnn::GrayskullComputeKernelConfig ln_cfg_;

    // Optional on-device dimensionality-reduction / domain-debiasing projection matrix
    std::optional<Tensor> proj_w_;
    uint32_t proj_out_dim_ = 0;

    static void fuse_qkv_weights(
        const float* wq, const float* wk, const float* wv,
        uint32_t H, std::vector<float>& out_3h_x_h)
    {
        // Concatenated [Q_0..H-1, K_0..H-1, V_0..H-1] along output rows (shape [3*H, H])
        out_3h_x_h.resize(static_cast<size_t>(3 * H) * H);
        size_t block = static_cast<size_t>(H) * H;
        std::memcpy(out_3h_x_h.data(),             wq, block * sizeof(float));
        std::memcpy(out_3h_x_h.data() + block,     wk, block * sizeof(float));
        std::memcpy(out_3h_x_h.data() + 2 * block, wv, block * sizeof(float));
    }

    static void fuse_qkv_bias(
        const float* bq, const float* bk, const float* bv,
        uint32_t H, std::vector<float>& out_3h)
    {
        out_3h.resize(3 * H);
        std::memcpy(out_3h.data(),         bq, H * sizeof(float));
        std::memcpy(out_3h.data() + H,     bk, H * sizeof(float));
        std::memcpy(out_3h.data() + 2 * H, bv, H * sizeof(float));
    }

public:
    GrayskullBertEncoder() = default;

    const BertConfig& config() const { return cfg_; }
    PrecisionProfile profile() const { return profile_; }
    int device_id() const { return dev_id_; }
    IDevice* device() const { return dev_; }

    void load(
        IDevice* dev,
        int dev_id,
        const std::string& model_dir,
        PrecisionProfile profile,
        const std::string& pooling_override = "")
    {
        std::lock_guard<std::mutex> lk(dev_mtx_);
        dev_ = dev;
        dev_id_ = dev_id;
        profile_ = profile;
        cfg_ = load_bert_config(model_dir, pooling_override);

        SafeTensorsFile st(model_dir + "/model.safetensors");
        word_emb_ = st.f32_vec("embeddings.word_embeddings.weight");
        pos_emb_  = st.f32_vec("embeddings.position_embeddings.weight");
        {
            auto tt = st.f32_vec("embeddings.token_type_embeddings.weight");
            tok_type_emb0_.assign(tt.begin(), tt.begin() + cfg_.hidden_size);
        }
        emb_ln_w_ = st.f32_vec("embeddings.LayerNorm.weight");
        emb_ln_b_ = st.f32_vec("embeddings.LayerNorm.bias");

        DataType attn_w_dt = DataType::BFLOAT16;
        DataType ffn_w_dt  = DataType::BFLOAT16;
        switch (profile) {
            case PrecisionProfile::BF16_HIFI4:
                attn_w_dt = ffn_w_dt = DataType::BFLOAT16;
                lin_cfg_  = {MathFidelity::HiFi4, false};
                attn_cfg_ = {MathFidelity::HiFi4, false};
                ln_cfg_   = {MathFidelity::HiFi4, false};
                break;
            case PrecisionProfile::BF16_HIFI2:
                attn_w_dt = ffn_w_dt = DataType::BFLOAT16;
                lin_cfg_  = {MathFidelity::HiFi2, false};
                attn_cfg_ = {MathFidelity::HiFi2, false};
                ln_cfg_   = {MathFidelity::HiFi4, false};
                break;
            case PrecisionProfile::MIXED_BFP8_FFN:
                attn_w_dt = DataType::BFLOAT16;
                ffn_w_dt  = DataType::BFLOAT8_B;
                lin_cfg_  = {MathFidelity::HiFi2, false};
                attn_cfg_ = {MathFidelity::HiFi2, false};
                ln_cfg_   = {MathFidelity::HiFi4, false};
                break;
            case PrecisionProfile::BFP8_HIFI2:
                attn_w_dt = ffn_w_dt = DataType::BFLOAT8_B;
                lin_cfg_  = {MathFidelity::HiFi2, false};
                attn_cfg_ = {MathFidelity::HiFi2, false};
                ln_cfg_   = {MathFidelity::HiFi4, false};
                break;
            case PrecisionProfile::BFP8_LOFI:
                attn_w_dt = ffn_w_dt = DataType::BFLOAT8_B;
                lin_cfg_  = {MathFidelity::LoFi, true};
                attn_cfg_ = {MathFidelity::HiFi2, false};
                ln_cfg_   = {MathFidelity::HiFi2, false};
                break;
        }

        // Release any previous weights
        layers_.clear();
        layers_.reserve(cfg_.num_hidden_layers);

        const uint32_t H = cfg_.hidden_size;
        const uint32_t FFN = cfg_.intermediate_size;
        std::vector<float> wqkv_buf;
        std::vector<float> bqkv_buf;

        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            std::string p = "encoder.layer." + std::to_string(i) + ".";
            fuse_qkv_weights(
                st.f32_ptr(p + "attention.self.query.weight"),
                st.f32_ptr(p + "attention.self.key.weight"),
                st.f32_ptr(p + "attention.self.value.weight"),
                H, wqkv_buf);
            fuse_qkv_bias(
                st.f32_ptr(p + "attention.self.query.bias"),
                st.f32_ptr(p + "attention.self.key.bias"),
                st.f32_ptr(p + "attention.self.value.bias"),
                H, bqkv_buf);

            BertLayerWeights lw;
            lw.w_qkv = upload_matrix_4d(dev_, wqkv_buf.data(), 3 * H, H, true, attn_w_dt, ttnn::DRAM_MEMORY_CONFIG);
            lw.b_qkv = upload_vec_tiled_bias(dev_, bqkv_buf.data(), 3 * H, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            lw.w_o   = upload_matrix_4d(dev_, st.f32_ptr(p + "attention.output.dense.weight"), H, H, true, attn_w_dt, ttnn::DRAM_MEMORY_CONFIG);
            lw.b_o   = upload_vec_tiled_bias(dev_, st.f32_ptr(p + "attention.output.dense.bias"), H, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            lw.ln1_w = upload_norm_rm(dev_, st.f32_ptr(p + "attention.output.LayerNorm.weight"), H, ttnn::L1_MEMORY_CONFIG);
            lw.ln1_b = upload_norm_rm(dev_, st.f32_ptr(p + "attention.output.LayerNorm.bias"), H, ttnn::L1_MEMORY_CONFIG);
            lw.w_ff1 = upload_matrix_4d(dev_, st.f32_ptr(p + "intermediate.dense.weight"), FFN, H, true, ffn_w_dt, ttnn::DRAM_MEMORY_CONFIG);
            lw.b_ff1 = upload_vec_tiled_bias(dev_, st.f32_ptr(p + "intermediate.dense.bias"), FFN, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            lw.w_ff2 = upload_matrix_4d(dev_, st.f32_ptr(p + "output.dense.weight"), H, FFN, true, ffn_w_dt, ttnn::DRAM_MEMORY_CONFIG);
            lw.b_ff2 = upload_vec_tiled_bias(dev_, st.f32_ptr(p + "output.dense.bias"), H, DataType::BFLOAT16, ttnn::DRAM_MEMORY_CONFIG);
            lw.ln2_w = upload_norm_rm(dev_, st.f32_ptr(p + "output.LayerNorm.weight"), H, ttnn::L1_MEMORY_CONFIG);
            lw.ln2_b = upload_norm_rm(dev_, st.f32_ptr(p + "output.LayerNorm.bias"), H, ttnn::L1_MEMORY_CONFIG);
            layers_.push_back(std::move(lw));
        }
        tt::tt_metal::Finish(dev_->command_queue());
        loaded_ = true;
    }

    // Encode a pre-tokenized batch -> returns [B * H] L2-normalized FP32 embeddings.
    // seq_len MUST be a multiple of 32 (e.g., 64, 128, 256).
    std::vector<float> encode_tokenized(
        const TokenizedBatch& batch,
        bool profile_stages = false,
        StageTimingsMs* timings_out = nullptr)
    {
        if (!loaded_) throw std::runtime_error("Encoder not loaded");
        const uint32_t B = batch.batch_size;
        const uint32_t S = batch.seq_len;
        const uint32_t H = cfg_.hidden_size;
        if (B == 0) return {};
        if (S % 32 != 0) throw std::runtime_error("seq_len must be multiple of 32");

        auto t_start = Clock::now();
        StageTimingsMs tm;

        // 1. Host FP32 Embedding Lookup + Exact Embedding LayerNorm -> BF16 [B, 1, S, H]
        // Also build additive attention mask [B, 1, 32, S] (replicated across 32 tile rows for scale_mask_softmax)
        // and pooling matrix [B, 1, 32, S]
        std::vector<bfloat16> x_host(static_cast<size_t>(B) * S * H);
        std::vector<bfloat16> mask_host(static_cast<size_t>(B) * 32 * S);
        std::vector<bfloat16> pool_host(static_cast<size_t>(B) * 32 * S, bfloat16(0.0f));
        std::vector<float> tmp_row(H);

        for (uint32_t b = 0; b < B; ++b) {
            const int32_t* ids = batch.input_ids.data() + static_cast<size_t>(b) * S;
            const uint8_t* msk = batch.attention_mask.data() + static_cast<size_t>(b) * S;
            uint32_t vlen = std::max<uint32_t>(1u, batch.valid_lens[b]);
            float inv_vlen = 1.0f / static_cast<float>(vlen);
            bfloat16* mask_b = mask_host.data() + static_cast<size_t>(b) * 32 * S;
            bfloat16* pool_b = pool_host.data() + static_cast<size_t>(b) * 32 * S; // row 0 of [32, S]

            for (uint32_t s = 0; s < S; ++s) {
                int32_t tid = ids[s];
                if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) tid = 0;
                const float* we = word_emb_.data() + static_cast<size_t>(tid) * H;
                const float* pe = pos_emb_.data()  + static_cast<size_t>(s) * H;
                double mean = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    float v = we[h] + pe[h] + tok_type_emb0_[h];
                    tmp_row[h] = v;
                    mean += v;
                }
                mean /= static_cast<double>(H);
                double var = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    double d = tmp_row[h] - mean;
                    var += d * d;
                }
                var /= static_cast<double>(H);
                float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(cfg_.layer_norm_eps)));
                bfloat16* dst = x_host.data() + (static_cast<size_t>(b) * S + s) * H;
                for (uint32_t h = 0; h < H; ++h) {
                    float norm_v = (tmp_row[h] - static_cast<float>(mean)) * inv_std;
                    dst[h] = bfloat16(norm_v * emb_ln_w_[h] + emb_ln_b_[h]);
                }
                bfloat16 mv = msk[s] ? bfloat16(0.0f) : bfloat16(-10000.0f);
                mask_b[s] = mv;
                if (cfg_.pooling == "cls") {
                    pool_b[s] = (s == 0) ? bfloat16(1.0f) : bfloat16(0.0f);
                } else {
                    pool_b[s] = msk[s] ? bfloat16(inv_vlen) : bfloat16(0.0f);
                }
            }
            for (uint32_t r = 1; r < 32; ++r) {
                std::memcpy(mask_b + static_cast<size_t>(r) * S, mask_b, S * sizeof(bfloat16));
            }
        }
        tm.host_emb_ms = ms_since(t_start);

        // Lock device for hardware execution
        std::lock_guard<std::mutex> lk(dev_mtx_);
        auto t_h2d = Clock::now();

        // Upload x directly as flattened 2D [1, 1, B*S, H] so all linear projections
        // (QKV, O, FF1+GELU, FF2) and LayerNorms saturate ALL 108 (e150) / 88 (e75) Tensix cores!
        // L1 SRAM budget: e75 has 88 MiB (~850 KiB/core); keep act in L1 when B*S <= 4096
        // and attention score/prob matrices in L1 when B*S*S <= 600,000 (e.g. B=32, S=128 -> 524,288).
        const bool act_l1_safe  = (static_cast<uint64_t>(B) * S <= 4096ULL);
        const bool attn_l1_safe = (static_cast<uint64_t>(B) * S * S <= 600000ULL);
        const MemoryConfig act_mc  = act_l1_safe  ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
        const MemoryConfig attn_mc = attn_l1_safe ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
        const DataType act_dt = DataType::BFLOAT16;
        const auto grid = dev_->compute_with_storage_grid_size();
        const ttnn::CoreGrid full_grid(grid.x, grid.y);

        Tensor x = Tensor::from_vector(
            std::move(x_host),
            TensorSpec(ttnn::SimpleShape({1, 1, B * S, H}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
            .to(Layout::TILE)
            .to(dev_, act_mc);

        // Mask in TILE [B, 1, 32, S] (broadcast across all 12 heads and all S query tiles)
        Tensor attn_mask = Tensor::from_vector(
            std::move(mask_host),
            TensorSpec(ttnn::SimpleShape({B, 1, 32, S}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
            .to(Layout::TILE)
            .to(dev_, act_mc);

        // Pooling weights [B, 1, 32, S] tiled
        Tensor pool_w = Tensor::from_vector(
            std::move(pool_host),
            TensorSpec(ttnn::SimpleShape({B, 1, 32, S}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
            .to(Layout::TILE)
            .to(dev_, ttnn::DRAM_MEMORY_CONFIG);

        if (profile_stages) tt::tt_metal::Finish(dev_->command_queue());
        tm.h2d_ms = ms_since(t_h2d);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        // 2. Run all Transformer Encoder layers on Grayskull (2D full-grid multicore GEMMs + L1 SRAM!)
        for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            const auto& lw = layers_[l];
            auto t0 = Clock::now();

            // Fused QKV Linear across ALL cores: [1, 1, B*S, H] @ [1, 1, H, 3*H] + b_qkv -> [1, 1, B*S, 3*H]
            Tensor qkv_2d = ttnn::linear(
                x, lw.w_qkv, lw.b_qkv,
                false, false, act_mc, act_dt,
                std::nullopt, std::nullopt, lin_cfg_, full_grid);
            Tensor qkv = ttnn::reshape(qkv_2d, ttnn::SimpleShape({B, 1, S, 3 * H}));
            auto [Q, K_T, V] = ttnn::experimental::nlp_create_qkv_heads(
                qkv, std::nullopt, cfg_.num_attention_heads, cfg_.num_attention_heads,
                /*transpose_k_heads=*/true, attn_mc);
            qkv.deallocate(true);
            qkv_2d.deallocate(true);
            if (profile_stages) { tt::tt_metal::Finish(dev_->command_queue()); tm.qkv_ms += ms_since(t0); t0 = Clock::now(); }

            // Multi-head Scaled Dot-Product Attention
            Tensor scores = ttnn::matmul(
                Q, K_T, false, false, attn_mc, act_dt,
                std::nullopt, std::nullopt, attn_cfg_);
            Q.deallocate(true);
            K_T.deallocate(true);

            Tensor probs = ttnn::scale_mask_softmax(
                scores, attn_scale, attn_mask, attn_mc,
                /*is_causal_mask=*/false, attn_cfg_, /*numeric_stable=*/true);
            scores.deallocate(true);

            Tensor ctx = ttnn::matmul(
                probs, V, false, false, attn_mc, act_dt,
                std::nullopt, std::nullopt, attn_cfg_);
            probs.deallocate(true);
            V.deallocate(true);

            Tensor ctx_4d = ttnn::experimental::nlp_concat_heads(ctx, act_mc);
            ctx.deallocate(true);
            Tensor ctx_2d = ttnn::reshape(ctx_4d, ttnn::SimpleShape({1, 1, B * S, H}));
            if (profile_stages) { tt::tt_metal::Finish(dev_->command_queue()); tm.attn_ms += ms_since(t0); t0 = Clock::now(); }

            // Attention Output Projection (full-grid 2D) + Fused Residual Add + LayerNorm
            Tensor ao = ttnn::linear(
                ctx_2d, lw.w_o, lw.b_o,
                false, false, act_mc, act_dt,
                std::nullopt, std::nullopt, lin_cfg_, full_grid);
            ctx_2d.deallocate(true);
            ctx_4d.deallocate(true);

            Tensor x_mid = ttnn::layer_norm(
                ao, cfg_.layer_norm_eps, lw.ln1_w, lw.ln1_b,
                /*residual_input_tensor=*/x, act_mc, std::nullopt, ln_cfg_);
            ao.deallocate(true);
            x.deallocate(true);
            if (profile_stages) { tt::tt_metal::Finish(dev_->command_queue()); tm.out_ln_ms += ms_since(t0); t0 = Clock::now(); }

            // FFN Up (full-grid 2D + Fused GELU!) + FFN Down + Fused Residual Add + LayerNorm
            Tensor inter = ttnn::linear(
                x_mid, lw.w_ff1, lw.b_ff1,
                false, false, act_mc, act_dt,
                std::nullopt, std::string("gelu"), lin_cfg_, full_grid);

            Tensor fo = ttnn::linear(
                inter, lw.w_ff2, lw.b_ff2,
                false, false, act_mc, act_dt,
                std::nullopt, std::nullopt, lin_cfg_, full_grid);
            inter.deallocate(true);

            x = ttnn::layer_norm(
                fo, cfg_.layer_norm_eps, lw.ln2_w, lw.ln2_b,
                /*residual_input_tensor=*/x_mid, act_mc, std::nullopt, ln_cfg_);
            fo.deallocate(true);
            x_mid.deallocate(true);
            if (profile_stages) { tt::tt_metal::Finish(dev_->command_queue()); tm.ffn_ln_ms += ms_since(t0); }
        }

        attn_mask.deallocate(true);

        // 3. On-Device Pooling + L2 Normalization:
        //    Uses custom RISC-V Fused L1 Mean/CLS Pool + SFPU L2Norm kernel when available,
        //    fusing [B,1,32,S] @ [B,1,S,H] + row L2-norm into ONE L1 SRAM pass!
        auto t_pool = Clock::now();
        Tensor x_4d = ttnn::reshape(x, ttnn::SimpleShape({B, 1, S, H}));
        Tensor pooled_32;
        bool device_normalized = false;
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
        {
            const uint32_t St = S / 32u;
            const uint32_t Ht = H / 32u;
            std::string kroot = resolve_kernel_root();
            if (!kroot.empty() && St > 0u && Ht > 0u && (Ht % 4u) == 0u &&
                std::filesystem::exists(kroot + "/compute/fused_mean_pool_l2norm_compute.cpp") &&
                std::filesystem::exists(kroot + "/dataflow/reader_mean_pool_l2norm.cpp")) {
                std::vector<bfloat16> zeros(static_cast<size_t>(B) * 32u * H, bfloat16(0.0f));
                pooled_32 = Tensor::from_vector(
                    std::move(zeros),
                    TensorSpec(ttnn::SimpleShape({B, 1, 32, H}),
                               TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG))
                ).to(dev_, ttnn::DRAM_MEMORY_CONFIG);

                const bool pw_is_dram = (pool_w.memory_config().buffer_type == BufferType::DRAM);
                const bool hs_is_dram = (x_4d.memory_config().buffer_type == BufferType::DRAM);
                Program prog = pgnmi::kernels::build_mean_pool_l2norm_program(
                    dev_, pool_w.buffer(), x_4d.buffer(), pooled_32.buffer(),
                    B, St, Ht, pw_is_dram, hs_is_dram, kroot, 1e-10f);
                EnqueueProgram(dev_->command_queue(), prog, false);
                Finish(dev_->command_queue());
                device_normalized = true;
            }
        }
#endif
        if (!device_normalized) {
            pooled_32 = ttnn::matmul(
                pool_w, x_4d, false, false, ttnn::DRAM_MEMORY_CONFIG, DataType::BFLOAT16,
                std::nullopt, std::nullopt, attn_cfg_);
        }
        pool_w.deallocate(true);
        x_4d.deallocate(true);
        x.deallocate(true);

        Tensor pooled_rm = ttnn::untilize(pooled_32, ttnn::DRAM_MEMORY_CONFIG);
        pooled_32.deallocate(true);

        tt::tt_metal::Array4D begins = {0, 0, 0, 0};
        tt::tt_metal::Array4D ends   = {B, 1, 1, H};
        tt::tt_metal::Array4D step   = {1, 1, 1, 1};
        Tensor pooled_row0 = ttnn::slice(pooled_rm, begins, ends, step, ttnn::DRAM_MEMORY_CONFIG);
        pooled_rm.deallocate(true);

        // Read back ONLY [B, H] BF16 values (128x smaller PCIe transfer!)
        std::vector<bfloat16> raw_out = pooled_row0.cpu().to_vector<bfloat16>();
        pooled_row0.deallocate(true);

        // Convert BF16 -> FP32 (already unit-normalized on-chip when custom RISC-V kernel ran!)
        std::vector<float> embs(static_cast<size_t>(B) * H);
        if (device_normalized) {
            for (size_t i = 0; i < embs.size(); ++i) embs[i] = raw_out[i].to_float();
        } else {
            for (uint32_t b = 0; b < B; ++b) {
                const bfloat16* src = raw_out.data() + static_cast<size_t>(b) * H;
                float* dst = embs.data() + static_cast<size_t>(b) * H;
                double sq = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    float v = src[h].to_float();
                    dst[h] = v;
                    sq += static_cast<double>(v) * v;
                }
                float inv_n = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
                for (uint32_t h = 0; h < H; ++h) dst[h] *= inv_n;
            }
        }
        tm.pool_d2h_ms = ms_since(t_pool);
        tm.total_ms = ms_since(t_start);
        if (timings_out) *timings_out = tm;
        return embs;
    }

    // On-device Batched Dense Similarity Matmul: Q [M, D] @ K^T [D, N] -> [M, N] FP32
    // Pads M and N to multiples of 32 automatically.
    // Automatically dispatches custom RISC-V L1-Q-cached 2D-partitioned kernel when available!
    std::vector<float> batched_cosine_matmul(
        const float* Q, uint32_t M,
        const float* K, uint32_t N,
        uint32_t D,
        double* device_ms_out = nullptr)
    {
        if (M == 0 || N == 0 || D == 0) {
            if (device_ms_out) *device_ms_out = 0.0;
            return {};
        }
        std::lock_guard<std::mutex> lk(dev_mtx_);
        uint32_t M_pad = ((M + 31) / 32) * 32;
        uint32_t N_pad = ((N + 31) / 32) * 32;
        uint32_t D_pad = ((D + 31) / 32) * 32;

        std::vector<bfloat16> q_buf(static_cast<size_t>(M_pad) * D_pad, bfloat16(0.0f));
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < D; ++c)
                q_buf[static_cast<size_t>(r) * D_pad + c] = bfloat16(Q[static_cast<size_t>(r) * D + c]);

        std::vector<bfloat16> kt_buf(static_cast<size_t>(D_pad) * N_pad, bfloat16(0.0f));
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t c = 0; c < D; ++c)
                kt_buf[static_cast<size_t>(c) * N_pad + r] = bfloat16(K[static_cast<size_t>(r) * D + c]);

        Tensor q_t = Tensor::from_vector(
            std::move(q_buf),
            TensorSpec(ttnn::SimpleShape({1, 1, M_pad, D_pad}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
            .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);

        Tensor kt_t = Tensor::from_vector(
            std::move(kt_buf),
            TensorSpec(ttnn::SimpleShape({1, 1, D_pad, N_pad}),
                       TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
            .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);

        auto t0 = Clock::now();
        Tensor sim_t = [&]() {
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
            const uint32_t Mt = M_pad / 32u, Kt = D_pad / 32u, Nt = N_pad / 32u;
            const std::string kroot = resolve_kernel_root();
            if (!kroot.empty() && Kt <= 32u && Nt >= 2u) {
                Tensor out_t = Tensor::from_vector(
                    std::vector<bfloat16>(static_cast<size_t>(M_pad) * N_pad, bfloat16(0.0f)),
                    TensorSpec(ttnn::SimpleShape({1, 1, M_pad, N_pad}),
                               TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)))
                    .to(dev_, ttnn::DRAM_MEMORY_CONFIG);
                Program prog = pgnmi::kernels::build_cosine_topk_program(
                    dev_, q_t.buffer(), kt_t.buffer(), out_t.buffer(),
                    Mt, Kt, Nt, /*apply_thresh=*/false, 0.0f, kroot);
                EnqueueProgram(dev_->command_queue(), prog, false);
                return out_t;
            }
#endif
            return ttnn::matmul(q_t, kt_t, false, false, ttnn::DRAM_MEMORY_CONFIG,
                                DataType::BFLOAT16, std::nullopt, std::nullopt, attn_cfg_);
        }();
        Tensor sim_rm = ttnn::untilize(sim_t, ttnn::DRAM_MEMORY_CONFIG);
        tt::tt_metal::Finish(dev_->command_queue());
        if (device_ms_out) *device_ms_out = ms_since(t0);

        auto raw = sim_rm.cpu().to_vector<bfloat16>();
        q_t.deallocate(true);
        kt_t.deallocate(true);
        sim_t.deallocate(true);
        sim_rm.deallocate(true);

        std::vector<float> out(static_cast<size_t>(M) * N);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t c = 0; c < N; ++c)
                out[static_cast<size_t>(r) * N + c] = raw[static_cast<size_t>(r) * N_pad + c].to_float();
        return out;
    }

    static std::string resolve_kernel_root() {
        for (const char* cand : {"kernels",
                                 "/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506/kernels"}) {
            if (std::filesystem::exists(std::string(cand) + "/compute/abtt_fused_l2norm_compute.cpp")) {
                return std::string(cand);
            }
        }
        return {};
    }

    // On-device Dimensionality Reduction / Domain-Invariant Projection:
    //   (X - mu) [N, D_in] @ P [D_in, D_out] -> L2-norm [N, D_out]
    // Automatically dispatches custom RISC-V L1-cached Fused ABTT+L2Norm kernel!
    std::vector<float> project_embeddings(
        const float* X, uint32_t N, uint32_t D_in,
        const float* P, uint32_t D_out,
        bool l2_normalize = true,
        double* device_ms_out = nullptr,
        const float* mu = nullptr)
    {
        if (N == 0 || D_in == 0 || D_out == 0) {
            if (device_ms_out) *device_ms_out = 0.0;
            return {};
        }
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
        const std::string kroot = resolve_kernel_root();
        const uint32_t M_pad = ((N + 31u) / 32u) * 32u;
        const uint32_t K_pad = ((D_in + 31u) / 32u) * 32u;
        const uint32_t N_pad = ((D_out + 31u) / 32u) * 32u;
        const uint32_t Mt = M_pad / 32u, Kt = K_pad / 32u, Nt = N_pad / 32u;
        if (l2_normalize && !kroot.empty() && static_cast<uint64_t>(Kt) * Nt <= 256u) {
            std::lock_guard<std::mutex> lk(dev_mtx_);
            std::vector<bfloat16> x_buf(static_cast<size_t>(M_pad) * K_pad, bfloat16(0.0f));
            for (uint32_t r = 0; r < N; ++r)
                for (uint32_t c = 0; c < D_in; ++c)
                    x_buf[static_cast<size_t>(r) * K_pad + c] = bfloat16(X[static_cast<size_t>(r) * D_in + c]);

            std::vector<bfloat16> mu_buf(static_cast<size_t>(32u) * K_pad, bfloat16(0.0f));
            if (mu) {
                for (uint32_t r = 0; r < 32u; ++r)
                    for (uint32_t c = 0; c < D_in; ++c)
                        mu_buf[static_cast<size_t>(r) * K_pad + c] = bfloat16(mu[c]);
            }

            std::vector<bfloat16> p_buf(static_cast<size_t>(K_pad) * N_pad, bfloat16(0.0f));
            for (uint32_t r = 0; r < D_in; ++r)
                for (uint32_t c = 0; c < D_out; ++c)
                    p_buf[static_cast<size_t>(r) * N_pad + c] = bfloat16(P[static_cast<size_t>(r) * D_out + c]);

            Tensor x_t = Tensor::from_vector(
                std::move(x_buf),
                TensorSpec(ttnn::SimpleShape({1, 1, M_pad, K_pad}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
            Tensor mu_t = Tensor::from_vector(
                std::move(mu_buf),
                TensorSpec(ttnn::SimpleShape({1, 1, 32u, K_pad}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
            Tensor p_t = Tensor::from_vector(
                std::move(p_buf),
                TensorSpec(ttnn::SimpleShape({1, 1, K_pad, N_pad}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
            Tensor out_t = Tensor::from_vector(
                std::vector<bfloat16>(static_cast<size_t>(M_pad) * N_pad, bfloat16(0.0f)),
                TensorSpec(ttnn::SimpleShape({1, 1, M_pad, N_pad}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)))
                .to(dev_, ttnn::DRAM_MEMORY_CONFIG);

            auto t0 = Clock::now();
            Program prog = pgnmi::kernels::build_abtt_l2norm_program(
                dev_, x_t.buffer(), mu_t.buffer(), p_t.buffer(), out_t.buffer(),
                Mt, Kt, Nt, kroot);
            EnqueueProgram(dev_->command_queue(), prog, false);
            Tensor out_rm = ttnn::untilize(out_t, ttnn::DRAM_MEMORY_CONFIG);
            tt::tt_metal::Finish(dev_->command_queue());
            if (device_ms_out) *device_ms_out = ms_since(t0);

            auto raw = out_rm.cpu().to_vector<bfloat16>();
            x_t.deallocate(true); mu_t.deallocate(true); p_t.deallocate(true);
            out_t.deallocate(true); out_rm.deallocate(true);

            std::vector<float> out(static_cast<size_t>(N) * D_out);
            for (uint32_t r = 0; r < N; ++r)
                for (uint32_t c = 0; c < D_out; ++c)
                    out[static_cast<size_t>(r) * D_out + c] = raw[static_cast<size_t>(r) * N_pad + c].to_float();
            return out;
        }
#endif
        // Fallback: transpose P [D_in, D_out] -> [D_out, D_in] and run batched matmul
        std::vector<float> pt(static_cast<size_t>(D_out) * D_in);
        for (uint32_t r = 0; r < D_in; ++r)
            for (uint32_t c = 0; c < D_out; ++c)
                pt[static_cast<size_t>(c) * D_in + r] = P[static_cast<size_t>(r) * D_out + c];
        auto out = batched_cosine_matmul(X, N, pt.data(), D_out, D_in, device_ms_out);
        if (l2_normalize) {
            for (uint32_t i = 0; i < N; ++i) {
                float* row = out.data() + static_cast<size_t>(i) * D_out;
                double sq = 0.0;
                for (uint32_t c = 0; c < D_out; ++c) sq += static_cast<double>(row[c]) * row[c];
                float inv = (sq > 1e-24) ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.0f;
                for (uint32_t c = 0; c < D_out; ++c) row[c] *= inv;
            }
        }
        return out;
    }

    // Kernel #4 (LIVE): 1-Bit RaBitQ Hamming Top-16 on BRISC+NCRISC RV32I cores (216c e150 / 176c e75)
    std::vector<uint32_t> rabitq_hamming_topk(
        const uint32_t* queries_packed,
        uint32_t Q,
        const uint32_t* corpus_packed,
        uint32_t N,
        uint32_t* workers_used_out = nullptr,
        double* device_ms_out = nullptr)
    {
        const uint32_t q_clamped = std::min(Q, pgnmi::kernels::RABITQ_MAX_QUERIES);
        if (q_clamped == 0u || N == 0u) {
            if (workers_used_out) *workers_used_out = 0u;
            if (device_ms_out) *device_ms_out = 0.0;
            return {};
        }
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
        const std::string kroot = resolve_kernel_root();
        if (!kroot.empty() && std::filesystem::exists(kroot + "/dataflow/rabitq_hamming_topk_rv32.cpp")) {
            std::lock_guard<std::mutex> lk(dev_mtx_);
            const uint32_t num_pages = (N + pgnmi::kernels::RABITQ_DOCS_PER_PAGE - 1u) / pgnmi::kernels::RABITQ_DOCS_PER_PAGE;
            const uint32_t page_b = pgnmi::kernels::RABITQ_PAGE_BYTES;
            auto grid = dev_->compute_with_storage_grid_size();
            const uint32_t max_w = std::min(num_pages, static_cast<uint32_t>(grid.x * grid.y * 2u));

            // Query buffer is always 1 page (up to 32 queries * 64B = 2048B <= 4096B)
            std::vector<uint32_t> q_page(page_b / 4u, 0u);
            std::memcpy(q_page.data(), queries_packed, static_cast<size_t>(q_clamped) * pgnmi::kernels::RABITQ_WORDS_PER_DOC * 4u);

            auto q_buf = CreateBuffer(InterleavedBufferConfig{dev_, page_b, page_b, BufferType::DRAM});
            auto c_buf = CreateBuffer(InterleavedBufferConfig{dev_, static_cast<uint64_t>(num_pages) * page_b, page_b, BufferType::DRAM});
            auto o_buf = CreateBuffer(InterleavedBufferConfig{dev_, static_cast<uint64_t>(max_w) * page_b, page_b, BufferType::DRAM});

            auto& cq = dev_->command_queue();
            EnqueueWriteBuffer(cq, q_buf, q_page.data(), false);
            EnqueueWriteBuffer(cq, c_buf, corpus_packed, false);
            Finish(cq);

            auto handle = pgnmi::kernels::build_rabitq_hamming_program(
                dev_, q_buf.get(), c_buf.get(), o_buf.get(), q_clamped, num_pages, N, kroot);
            if (workers_used_out) *workers_used_out = handle.active_workers;

            auto t0 = Clock::now();
            EnqueueProgram(cq, handle.program, false);
            Finish(cq);
            if (device_ms_out) *device_ms_out = ms_since(t0);

            std::vector<uint32_t> worker_pages(static_cast<size_t>(handle.active_workers) * (page_b / 4u), 0u);
            EnqueueReadBuffer(cq, o_buf, worker_pages.data(), true);
            return pgnmi::kernels::rabitq_merge_worker_topk(worker_pages.data(), handle.active_workers, q_clamped);
        }
#endif
        if (workers_used_out) *workers_used_out = 1u;
        auto t0 = Clock::now();
        auto res = pgnmi::kernels::rabitq_hamming_topk_cpu_ref(queries_packed, q_clamped, corpus_packed, N);
        if (device_ms_out) *device_ms_out = ms_since(t0);
        return res;
    }

    // Kernel #5 (LIVE): Single-Pass Fused L1 4-Hop Citation-Graph PPR Diffusion + L2-Norm
    std::vector<float> ppr_graph_diffuse(
        const float* A_clusters,
        const float* H0_clusters,
        uint32_t num_clusters,
        uint32_t D,
        uint32_t num_hops = 4u,
        float alpha = 0.20f,
        double* device_ms_out = nullptr)
    {
        if (num_clusters == 0u || D == 0u) {
            if (device_ms_out) *device_ms_out = 0.0;
            return {};
        }
#if defined(PGNMI_WITH_TT_METAL) && PGNMI_WITH_TT_METAL
        const std::string kroot = resolve_kernel_root();
        const uint32_t Kt = D / 32u;
        if (!kroot.empty() && (D % 32u) == 0u && Kt >= 4u && (Kt % 4u) == 0u && Kt <= 16u &&
            std::filesystem::exists(kroot + "/compute/graph_ppr_diffuse_compute.cpp")) {
            std::lock_guard<std::mutex> lk(dev_mtx_);
            const uint32_t rows = num_clusters * 32u;
            std::vector<bfloat16> a_bf16(static_cast<size_t>(rows) * 32u);
            std::vector<bfloat16> h_bf16(static_cast<size_t>(rows) * D);
            for (size_t i = 0; i < a_bf16.size(); ++i) a_bf16[i] = bfloat16(A_clusters[i]);
            for (size_t i = 0; i < h_bf16.size(); ++i) h_bf16[i] = bfloat16(H0_clusters[i]);

            Tensor a_t = Tensor::from_vector(
                std::move(a_bf16),
                TensorSpec(ttnn::SimpleShape({1, 1, rows, 32u}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
            Tensor h_t = Tensor::from_vector(
                std::move(h_bf16),
                TensorSpec(ttnn::SimpleShape({1, 1, rows, D}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{})))
                .to(Layout::TILE).to(dev_, ttnn::DRAM_MEMORY_CONFIG);
            Tensor out_t = Tensor::from_vector(
                std::vector<bfloat16>(static_cast<size_t>(rows) * D, bfloat16(0.0f)),
                TensorSpec(ttnn::SimpleShape({1, 1, rows, D}),
                           TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG)))
                .to(dev_, ttnn::DRAM_MEMORY_CONFIG);

            auto t0 = Clock::now();
            Program prog = pgnmi::kernels::build_graph_ppr_diffuse_program(
                dev_, a_t.buffer(), h_t.buffer(), out_t.buffer(),
                num_clusters, Kt, num_hops, alpha, 1e-10f, kroot);
            EnqueueProgram(dev_->command_queue(), prog, false);
            Tensor out_rm = ttnn::untilize(out_t, ttnn::DRAM_MEMORY_CONFIG);
            tt::tt_metal::Finish(dev_->command_queue());
            if (device_ms_out) *device_ms_out = ms_since(t0);

            auto raw = out_rm.cpu().to_vector<bfloat16>();
            a_t.deallocate(true); h_t.deallocate(true); out_t.deallocate(true); out_rm.deallocate(true);

            std::vector<float> out(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i].to_float();
            return out;
        }
#endif
        auto t0 = Clock::now();
        auto out = pgnmi::kernels::graph_ppr_diffuse_cpu_ref(A_clusters, H0_clusters, num_clusters, D, num_hops, alpha, 1e-10f);
        if (device_ms_out) *device_ms_out = ms_since(t0);
        return out;
    }
};

} // namespace pgnmi
