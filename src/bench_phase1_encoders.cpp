// ============================================================================
// PaperGraph NMI — Phase I Precision-Aware Encoder Benchmark on Grayskull e150 & e75
// Tests:
//   1. WordPiece tokenizer parity vs HuggingFace golden IDs
//   2. Operator & precision fidelity (BF16 HiFi4/HiFi2, Mixed BFP8-FFN, BFP8 HiFi2/LoFi)
//      across all-MiniLM-L6-v2, e5-small-v2, bge-small-en-v1.5 vs FP32 golden ref
//   3. Throughput (passages/s), p50/p95 latency, hwmon power (W), mJ/embedding
//      on solo e150, solo e75, and concurrent dual-card e150 + e75
//   4. Batched similarity GEMM & dimensionality reduction on Grayskull
// ============================================================================
#include "gs_bert_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace pgnmi;

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(v.size() - 1, lo + 1);
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

struct FidelityResult {
    double mean_cos = 0.0;
    double min_cos = 1.0;
    double mean_pcc = 0.0;
    double pairwise_max_err = 0.0;
    int top1_match = 0;
    int total = 0;
};

static FidelityResult evaluate_fidelity(
    const std::vector<float>& got,
    const std::vector<std::vector<float>>& ref,
    uint32_t H)
{
    FidelityResult r;
    r.total = static_cast<int>(ref.size());
    double sum_cos = 0.0, sum_pcc = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float* g = got.data() + i * H;
        double c = cosine_sim_f32(g, ref[i].data(), H);
        double p = pcc_f32(g, ref[i].data(), H);
        sum_cos += c;
        sum_pcc += p;
        r.min_cos = std::min(r.min_cos, c);
    }
    r.mean_cos = sum_cos / ref.size();
    r.mean_pcc = sum_pcc / ref.size();

    // Pairwise similarity matrix max error & top-1 neighbor preservation
    for (size_t i = 0; i < ref.size(); ++i) {
        size_t best_ref = 0, best_got = 0;
        double br = -2.0, bg = -2.0;
        for (size_t j = 0; j < ref.size(); ++j) {
            if (i == j) continue;
            double sr = cosine_sim_f32(ref[i].data(), ref[j].data(), H);
            double sg = cosine_sim_f32(got.data() + i * H, got.data() + j * H, H);
            r.pairwise_max_err = std::max(r.pairwise_max_err, std::abs(sr - sg));
            if (sr > br) { br = sr; best_ref = j; }
            if (sg > bg) { bg = sg; best_got = j; }
        }
        if (best_ref == best_got) r.top1_match++;
    }
    return r;
}

int main(int argc, char** argv) {
    std::string session_dir = "/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506";
    if (argc > 1) session_dir = argv[1];

    UmdProcessLock lock(true);

    std::cout << "=== PaperGraph NMI Phase I: Grayskull e150 + e75 Precision-Aware Encoder Benchmark ===\n";
    auto devs = tt::tt_metal::detail::CreateDevices({0, 1}, 1, DEFAULT_L1_SMALL_SIZE, 32 * 1024 * 1024);
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    auto g150 = e150->compute_with_storage_grid_size();
    auto g75  = e75->compute_with_storage_grid_size();
    std::cout << "Opened e150 grid=" << g150.x << "x" << g150.y
              << " (" << g150.x * g150.y << " cores), e75 grid=" << g75.x << "x" << g75.y
              << " (" << g75.x * g75.y << " cores)\n";

    std::vector<std::string> models = {"all-MiniLM-L6-v2", "e5-small-v2", "bge-small-en-v1.5"};
    std::vector<PrecisionProfile> profiles = {
        PrecisionProfile::BF16_HIFI4,
        PrecisionProfile::BF16_HIFI2,
        PrecisionProfile::MIXED_BFP8_FFN,
        PrecisionProfile::BFP8_HIFI2,
        PrecisionProfile::BFP8_LOFI,
    };

    nlohmann::json report;
    report["hardware"] = {
        {"e150_cores", g150.x * g150.y},
        {"e75_cores", g75.x * g75.y},
    };
    report["fidelity"] = nlohmann::json::array();
    report["throughput"] = nlohmann::json::array();
    report["dual_card"] = nlohmann::json::array();
    report["aux_ops"] = nlohmann::json::array();

    // ------------------------------------------------------------------------
    // Part A: Tokenizer Parity & Precision Fidelity Across All 3 Models on e150
    // ------------------------------------------------------------------------
    std::cout << "\n--- Part A: Tokenizer Parity & Precision-Aware Fidelity (e150 vs PyTorch FP32) ---\n";
    for (const auto& mname : models) {
        std::string mdir = session_dir + "/models/" + mname;
        WordPieceTokenizer tok(mdir + "/vocab.txt");
        std::ifstream rf(mdir + "/golden_fp32_ref.json");
        auto ref_j = nlohmann::json::parse(rf);
        auto texts = ref_j.at("texts").get<std::vector<std::string>>();
        auto ref_ids = ref_j.at("input_ids").get<std::vector<std::vector<int32_t>>>();
        auto ref_embs = ref_j.at("embeddings").get<std::vector<std::vector<float>>>();

        // Check tokenizer bit-exactness
        auto tb = tok.encode_batch(texts, 128);
        int tok_exact = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
            bool ok = true;
            for (size_t s = 0; s < 128; ++s) {
                if (tb.input_ids[i * 128 + s] != ref_ids[i][s]) { ok = false; break; }
            }
            if (ok) tok_exact++;
        }
        std::cout << "[" << mname << "] Tokenizer exact match: " << tok_exact << "/" << texts.size() << "\n";

        for (auto prof : profiles) {
            GrayskullBertEncoder enc;
            enc.load(e150, 0, mdir, prof);
            // Warmup + timed run
            StageTimingsMs tm;
            auto got = enc.encode_tokenized(tb, false, nullptr);
            got = enc.encode_tokenized(tb, true, &tm);
            auto fid = evaluate_fidelity(got, ref_embs, enc.config().hidden_size);
            std::cout << "  " << std::setw(15) << profile_name(prof)
                      << " | cos=" << std::fixed << std::setprecision(5) << fid.mean_cos
                      << " (min=" << fid.min_cos << ")"
                      << " | pcc=" << fid.mean_pcc
                      << " | pair_err=" << fid.pairwise_max_err
                      << " | top1=" << fid.top1_match << "/" << fid.total
                      << " | B=8 S=128: " << std::setprecision(2) << tm.total_ms << " ms\n";
            report["fidelity"].push_back({
                {"model", mname},
                {"profile", profile_name(prof)},
                {"card", "e150"},
                {"tokenizer_exact", tok_exact},
                {"tokenizer_total", texts.size()},
                {"mean_cos", fid.mean_cos},
                {"min_cos", fid.min_cos},
                {"mean_pcc", fid.mean_pcc},
                {"pairwise_max_err", fid.pairwise_max_err},
                {"top1_match", fid.top1_match},
                {"top1_total", fid.total},
                {"stage_host_emb_ms", tm.host_emb_ms},
                {"stage_h2d_ms", tm.h2d_ms},
                {"stage_qkv_ms", tm.qkv_ms},
                {"stage_attn_ms", tm.attn_ms},
                {"stage_out_ln_ms", tm.out_ln_ms},
                {"stage_ffn_ln_ms", tm.ffn_ln_ms},
                {"stage_pool_d2h_ms", tm.pool_d2h_ms},
                {"total_b8_s128_ms", tm.total_ms},
            });
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Solo Throughput, Latency & Power/Energy on e150 and e75
    // ------------------------------------------------------------------------
    std::cout << "\n--- Part B: Solo e150 vs e75 Throughput, Latency & Joules/Embedding ---\n";
    // Synthetic realistic scientific passage corpus of 128 texts
    std::vector<std::string> synth_texts;
    {
        std::vector<std::string> seeds = {
            "Boltzmann Gibbs statistical mechanics equilibrium distribution links free energy minimization to exponential family softmax normalization in variational inference and mirror descent.",
            "Kalman Rauch-Tung-Striebel smoother performs recursive Gaussian message passing over linear state-space dynamical systems with Riccati covariance updates.",
            "Replicator dynamics in evolutionary game theory is mathematically isomorphic to multiplicative weights update and Kullback-Leibler regularized dual averaging.",
            "Negative empirical finding: gradient descent fails to converge on non-convex saddle landscapes when step size exceeds two over Lipschitz smoothness constant L.",
            "Helmholtz decomposition separates smooth vector fields into curl-free gradient potentials and divergence-free solenoidal currents across fluid mechanics and electromagnetism.",
            "Renormalization group coarse-graining integrates out high-frequency degrees of freedom to extract scale-invariant critical exponents near second-order phase transitions.",
            "Spectral graph Laplacian diffusion governs heat kernel propagation, random walk mixing times, and Cheeger isoperimetric conductance inequalities.",
            "Counterexample to global convergence: under heavy-tailed noise without gradient clipping, stochastic approximation diverges almost surely regardless of diminishing step schedule.",
        };
        for (int i = 0; i < 128; ++i) {
            synth_texts.push_back(seeds[i % seeds.size()] + " Experiment index " + std::to_string(i) + " parameter regime.");
        }
    }

    struct BenchCase {
        std::string model;
        PrecisionProfile prof;
        uint32_t batch;
        uint32_t seq;
    };
    std::vector<BenchCase> cases = {
        {"all-MiniLM-L6-v2",  PrecisionProfile::BFP8_HIFI2,     32,  64},
        {"all-MiniLM-L6-v2",  PrecisionProfile::BFP8_HIFI2,     32, 128},
        {"all-MiniLM-L6-v2",  PrecisionProfile::BFP8_HIFI2,     64, 128},
        {"all-MiniLM-L6-v2",  PrecisionProfile::BFP8_LOFI,      64, 128},
        {"all-MiniLM-L6-v2",  PrecisionProfile::BF16_HIFI2,     64, 128},
        {"all-MiniLM-L6-v2",  PrecisionProfile::BFP8_HIFI2,     32, 256},
        {"bge-small-en-v1.5", PrecisionProfile::BFP8_HIFI2,     32, 128},
        {"bge-small-en-v1.5", PrecisionProfile::BFP8_HIFI2,     64, 128},
        {"bge-small-en-v1.5", PrecisionProfile::BFP8_LOFI,      64, 128},
        {"bge-small-en-v1.5", PrecisionProfile::BF16_HIFI2,     64, 128},
        {"e5-small-v2",       PrecisionProfile::BFP8_HIFI2,     64, 128},
        {"e5-small-v2",       PrecisionProfile::BFP8_LOFI,      64, 128},
    };

    for (int cid : {0, 1}) {
        IDevice* dev = (cid == 0) ? e150 : e75;
        std::string cname = (cid == 0) ? "e150" : "e75";
        std::string cur_m;
        PrecisionProfile cur_p = PrecisionProfile::BF16_HIFI4;
        GrayskullBertEncoder enc;
        WordPieceTokenizer tok;

        for (const auto& bc : cases) {
            std::string mdir = session_dir + "/models/" + bc.model;
            if (cur_m != bc.model || cur_p != bc.prof) {
                enc.load(dev, cid, mdir, bc.prof);
                tok.load(mdir + "/vocab.txt");
                cur_m = bc.model;
                cur_p = bc.prof;
            }
            std::vector<std::string> sub(synth_texts.begin(), synth_texts.begin() + bc.batch);
            auto tb = tok.encode_batch(sub, bc.seq);

            // Warmup 2 iterations (compiles program cache for this shape)
            for (int w = 0; w < 2; ++w) {
                (void)enc.encode_tokenized(tb, false);
            }

            // Timed loop: 12 batches while sampling power
            const int iters = 12;
            std::vector<double> lat_ms;
            lat_ms.reserve(iters);
            std::vector<double> pwr_samples;
            auto t_all = Clock::now();
            for (int it = 0; it < iters; ++it) {
                auto t0 = Clock::now();
                (void)enc.encode_tokenized(tb, false);
                lat_ms.push_back(ms_since(t0));
                if (it % 2 == 0) {
                    auto tel = read_card_telemetry(cid);
                    if (tel.power_w > 0) pwr_samples.push_back(tel.power_w);
                }
            }
            double wall_s = ms_since(t_all) / 1000.0;
            double total_passages = static_cast<double>(iters) * bc.batch;
            double pps = total_passages / wall_s;
            double p50 = percentile(lat_ms, 50.0);
            double p95 = percentile(lat_ms, 95.0);
            double avg_w = pwr_samples.empty() ? 0.0 :
                std::accumulate(pwr_samples.begin(), pwr_samples.end(), 0.0) / pwr_samples.size();
            double mj_per_emb = (pps > 0.0) ? (avg_w * 1000.0 / pps) : 0.0;
            auto tel_end = read_card_telemetry(cid);

            std::cout << "  [" << std::setw(4) << cname << "] "
                      << std::setw(18) << bc.model << " "
                      << std::setw(10) << profile_name(bc.prof)
                      << " B=" << std::setw(2) << bc.batch << " S=" << std::setw(3) << bc.seq
                      << " | " << std::fixed << std::setprecision(1) << std::setw(7) << pps << " pass/s"
                      << " | p50=" << std::setw(5) << p50 << " ms"
                      << " | p95=" << std::setw(5) << p95 << " ms"
                      << " | " << std::setw(4) << avg_w << " W"
                      << " | " << std::setprecision(2) << mj_per_emb << " mJ/emb"
                      << " | " << std::setprecision(1) << tel_end.temp_c << "C\n";

            report["throughput"].push_back({
                {"card", cname},
                {"model", bc.model},
                {"profile", profile_name(bc.prof)},
                {"batch", bc.batch},
                {"seq_len", bc.seq},
                {"passages_per_sec", pps},
                {"p50_ms", p50},
                {"p95_ms", p95},
                {"avg_power_w", avg_w},
                {"mj_per_embedding", mj_per_emb},
                {"temp_c", tel_end.temp_c},
                {"aiclk_mhz", tel_end.aiclk_mhz},
                {"aer_total", tel_end.aer_total},
            });
        }
    }

    // ------------------------------------------------------------------------
    // Part C: Concurrent Dual-Card Grayskull (e150 + e75) Async Pipeline
    // ------------------------------------------------------------------------
    std::cout << "\n--- Part C: Concurrent Dual-Card Grayskull (e150 + e75) Pipeline ---\n";
    for (const auto& [mname, prof] : std::vector<std::pair<std::string, PrecisionProfile>>{
             {"all-MiniLM-L6-v2", PrecisionProfile::BFP8_HIFI2},
             {"all-MiniLM-L6-v2", PrecisionProfile::BFP8_LOFI},
             {"bge-small-en-v1.5", PrecisionProfile::BFP8_HIFI2},
             {"bge-small-en-v1.5", PrecisionProfile::BFP8_LOFI},
             {"e5-small-v2", PrecisionProfile::BFP8_HIFI2}})
    {
        std::string mdir = session_dir + "/models/" + mname;
        WordPieceTokenizer tok(mdir + "/vocab.txt");
        GrayskullBertEncoder enc0, enc1;
        enc0.load(e150, 0, mdir, prof);
        enc1.load(e75,  1, mdir, prof);

        const uint32_t B = 32, S = 128;
        std::vector<std::string> sub(synth_texts.begin(), synth_texts.begin() + B);
        auto tb = tok.encode_batch(sub, S);
        // Warmup both cards
        (void)enc0.encode_tokenized(tb, false);
        (void)enc1.encode_tokenized(tb, false);

        // Work-stealing atomic counter over 160 batches (= 5,120 passages)
        const int total_batches = 160;
        std::atomic<int> next_batch{0};
        std::atomic<int> c0_done{0}, c1_done{0};
        std::atomic<bool> running{true};
        std::vector<double> p0_s, p1_s;

        std::thread pmon([&]() {
            while (running.load()) {
                p0_s.push_back(read_card_telemetry(0).power_w);
                p1_s.push_back(read_card_telemetry(1).power_w);
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
        });

        auto t_start = Clock::now();
        auto w0 = std::async(std::launch::async, [&]() {
            while (true) {
                int idx = next_batch.fetch_add(1);
                if (idx >= total_batches) break;
                (void)enc0.encode_tokenized(tb, false);
                c0_done.fetch_add(1);
            }
        });
        auto w1 = std::async(std::launch::async, [&]() {
            while (true) {
                int idx = next_batch.fetch_add(1);
                if (idx >= total_batches) break;
                (void)enc1.encode_tokenized(tb, false);
                c1_done.fetch_add(1);
            }
        });
        w0.get();
        w1.get();
        double wall_s = ms_since(t_start) / 1000.0;
        running.store(false);
        pmon.join();

        double total_pass = static_cast<double>(total_batches) * B;
        double pps = total_pass / wall_s;
        double w0_avg = p0_s.empty() ? 0.0 : std::accumulate(p0_s.begin(), p0_s.end(), 0.0) / p0_s.size();
        double w1_avg = p1_s.empty() ? 0.0 : std::accumulate(p1_s.begin(), p1_s.end(), 0.0) / p1_s.size();
        double card_w = w0_avg + w1_avg;
        double mj_emb = (pps > 0) ? (card_w * 1000.0 / pps) : 0.0;
        double min_456k = (456000.0 / pps) / 60.0;

        std::cout << "  [DUAL e150+e75] " << std::setw(18) << mname << " "
                  << std::setw(10) << profile_name(prof)
                  << " | " << std::fixed << std::setprecision(1) << pps << " pass/s"
                  << " | split=" << c0_done.load() << ":" << c1_done.load()
                  << " | cards=" << card_w << " W (" << w0_avg << "+" << w1_avg << ")"
                  << " | " << std::setprecision(2) << mj_emb << " mJ/emb"
                  << " | 456K corpus: " << std::setprecision(1) << min_456k << " min\n";

        report["dual_card"].push_back({
            {"model", mname},
            {"profile", profile_name(prof)},
            {"batch", B},
            {"seq_len", S},
            {"total_passages", total_pass},
            {"wall_s", wall_s},
            {"passages_per_sec", pps},
            {"e150_batches", c0_done.load()},
            {"e75_batches", c1_done.load()},
            {"e150_power_w", w0_avg},
            {"e75_power_w", w1_avg},
            {"combined_cards_w", card_w},
            {"mj_per_embedding", mj_emb},
            {"est_456k_minutes", min_456k},
        });
    }

    // ------------------------------------------------------------------------
    // Part D: Batched Similarity GEMM & Dimensionality Reduction on Grayskull
    // ------------------------------------------------------------------------
    std::cout << "\n--- Part D: Batched Similarity Matmul (Q @ K^T) & Dim Reduction on e150 ---\n";
    {
        GrayskullBertEncoder aux;
        aux.load(e150, 0, session_dir + "/models/all-MiniLM-L6-v2", PrecisionProfile::BFP8_HIFI2);
        const uint32_t QN = 64, KN = 16384, D = 384;
        std::vector<float> q(QN * D, 0.05f), k(KN * D, 0.05f);
        for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.01f);
        for (size_t i = 0; i < k.size(); ++i) k[i] = std::cos(static_cast<float>(i) * 0.007f);
        double dev_ms = 0.0;
        (void)aux.batched_cosine_matmul(q.data(), QN, k.data(), KN, D, &dev_ms); // warmup
        auto sim = aux.batched_cosine_matmul(q.data(), QN, k.data(), KN, D, &dev_ms);
        double gflops = (2.0 * QN * KN * D) / (dev_ms * 1e6);
        std::cout << "  [e150 Similarity GEMM] 64 x 16,384 x 384: " << std::fixed << std::setprecision(2)
                  << dev_ms << " ms (" << gflops << " GFLOP/s, "
                  << (static_cast<double>(QN) * KN / (dev_ms / 1000.0) / 1e6) << " M pairs/s)\n";
        report["aux_ops"].push_back({
            {"op", "batched_cosine_matmul"},
            {"card", "e150"},
            {"M", QN}, {"N", KN}, {"D", D},
            {"device_ms", dev_ms},
            {"gflops", gflops},
        });

        const uint32_t PN = 4096, D_out = 128;
        std::vector<float> X(PN * D, 0.02f), P(D * D_out, 0.02f);
        (void)aux.project_embeddings(X.data(), PN, D, P.data(), D_out, true, &dev_ms);
        auto proj = aux.project_embeddings(X.data(), PN, D, P.data(), D_out, true, &dev_ms);
        double proj_gflops = (2.0 * PN * D * D_out) / (dev_ms * 1e6);
        std::cout << "  [e150 Dim Reduction]   4,096 x 384 -> 128: " << dev_ms << " ms ("
                  << proj_gflops << " GFLOP/s, " << (PN / (dev_ms / 1000.0)) << " vecs/s)\n";
        report["aux_ops"].push_back({
            {"op", "dimensionality_reduction"},
            {"card", "e150"},
            {"N", PN}, {"D_in", D}, {"D_out", D_out},
            {"device_ms", dev_ms},
            {"gflops", proj_gflops},
        });
    }

    std::string out_json = session_dir + "/benchmarks/phase1_grayskull_results.json";
    std::ofstream jf(out_json);
    jf << report.dump(2) << "\n";
    std::cout << "\nSaved benchmark JSON -> " << out_json << "\n";

    tt::tt_metal::detail::CloseDevices(devs);
    return 0;
}
