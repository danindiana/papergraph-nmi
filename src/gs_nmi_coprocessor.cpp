// ============================================================================
// PaperGraph NMI — Phase II Dual-Card Asynchronous Tenstorrent Coprocessor
// Owns Grayskull e150 (dev 0) + e75 (dev 1) in one UMD-locked C++20 process.
// Exposes authenticated HTTP/JSON+Binary API on 0.0.0.0:8889:
//   GET  /health      - service health & loaded model metadata
//   GET  /telemetry   - live e150/e75 hwmon power/temp/clock/AER & throughput
//   POST /embed       - dual-card async batched transformer embeddings (B=32 L1)
//   POST /similarity  - on-device Grayskull Q @ K^T top-k candidate retrieval
//   POST /project     - on-device Grayskull dimensionality/domain-debiasing proj
//   POST /rabitq_topk - 392-RV32I 1-bit RaBitQ Hamming Top-16 retrieval (32x comp)
//   POST /ppr_diffuse - Fused L1 4-hop Citation-Graph PPR diffusion + L2-norm
// ============================================================================
#include "gs_bert_encoder.hpp"

#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <queue>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace pgnmi;

static std::atomic<bool> g_stop{false};
static std::atomic<int> g_listen_fd{-1};
static std::atomic<int> g_active_clients{0};
static constexpr int MAX_CONCURRENT_CLIENTS = 64;
static constexpr size_t MAX_EMBED_BATCH_TEXTS = 4096;
static constexpr size_t MAX_SINGLE_TEXT_BYTES = 65536;
static constexpr uint32_t MAX_SIM_Q_ROWS = 4096;
static constexpr uint32_t MAX_SIM_K_ROWS = 65536;
static constexpr uint32_t MAX_DIM = 4096;

static void handle_sig(int) {
    g_stop.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }
}

// ============================================================================
// Fast Base64 & IEEE-754 FP16 helpers for high-speed binary LAN transfers
// ============================================================================
static constexpr char B64_ENC[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static constexpr std::array<int8_t, 256> make_b64_decode_table() {
    std::array<int8_t, 256> t{};
    for (size_t i = 0; i < 256; ++i) t[i] = -1;
    for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(B64_ENC[i])] = static_cast<int8_t>(i);
    return t;
}

static constexpr std::array<int8_t, 256> B64_DEC_TABLE = make_b64_decode_table();

static std::string b64_encode(const uint8_t* data, size_t len) {
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(B64_ENC[(v >> 18) & 0x3F]);
        out.push_back(B64_ENC[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? B64_ENC[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? B64_ENC[v & 0x3F] : '=');
    }
    return out;
}

static bool b64_decode_checked(const std::string& s, std::vector<uint8_t>& out) {
    out.clear();
    out.reserve((s.size() * 3) / 4);
    int val = 0, valb = -8;
    bool seen_pad = false;
    for (unsigned char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) return false; // non-padding byte after '='
        int8_t d = B64_DEC_TABLE[c];
        if (d < 0) return false; // reject malformed non-Base64 characters
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

static uint16_t f32_to_f16(float f) {
    if (!std::isfinite(f)) {
        if (std::isnan(f)) return 0x7E00u;
        return std::signbit(f) ? 0xFC00u : 0x7C00u;
    }
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_sub = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | half_sub);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu); // clamp finite overflow to max f16
    uint32_t half_mant = (mant + 0x1000u) >> 13;
    if (half_mant == 0x0400u) {
        // Carry into exponent cleanly instead of bitwise-OR corruption (e.g., 1.999999f -> 2.0f)
        half_mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

static bool all_finite_f32(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

// ============================================================================
// Dual-Card Asynchronous Work-Stealing Embedding Pool (e150 + e75)
// ============================================================================
struct ChunkJob {
    TokenizedBatch batch;
    uint32_t real_count = 0;
    float* out_dst = nullptr;
    uint32_t hidden_size = 384;
    std::atomic<int>* remaining = nullptr;
    std::atomic<int>* e150_chunks = nullptr;
    std::atomic<int>* e75_chunks = nullptr;
    std::mutex* done_mtx = nullptr;
    std::condition_variable* done_cv = nullptr;
    std::string* err_out = nullptr;
};

class DualCardCoprocessor {
    std::map<chip_id_t, IDevice*> devs_;
    IDevice* e150_ = nullptr;
    IDevice* e75_  = nullptr;
    GrayskullBertEncoder enc0_;
    GrayskullBertEncoder enc1_;
    WordPieceTokenizer tok_;
    std::string model_name_;
    std::string profile_str_;
    Clock::time_point start_time_;

    // Work-stealing queue consumed concurrently by e150 & e75 worker threads
    std::mutex q_mtx_;
    std::condition_variable q_cv_;
    std::queue<ChunkJob*> queue_;
    std::atomic<bool> shutdown_{false};
    std::thread worker0_;
    std::thread worker1_;

    // Telemetry counters
    std::atomic<uint64_t> total_passages_{0};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> e150_passages_{0};
    std::atomic<uint64_t> e75_passages_{0};
    std::atomic<uint64_t> total_sim_calls_{0};
    std::atomic<uint64_t> total_proj_calls_{0};
    std::atomic<uint64_t> total_rabitq_calls_{0};
    std::atomic<uint64_t> total_ppr_calls_{0};
    std::atomic<uint64_t> total_compute_us_{0};

    void worker_loop(int card_id, GrayskullBertEncoder* enc) {
        while (!shutdown_.load()) {
            ChunkJob* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                q_cv_.wait(lk, [&]() { return shutdown_.load() || !queue_.empty(); });
                if (shutdown_.load() && queue_.empty()) break;
                job = queue_.front();
                queue_.pop();
            }
            if (!job) continue;
            try {
                auto t0 = Clock::now();
                auto embs = enc->encode_tokenized(job->batch, false);
                auto us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
                total_compute_us_.fetch_add(us);
                std::memcpy(
                    job->out_dst,
                    embs.data(),
                    static_cast<size_t>(job->real_count) * job->hidden_size * sizeof(float));
                if (card_id == 0) {
                    e150_passages_.fetch_add(job->real_count);
                    if (job->e150_chunks) job->e150_chunks->fetch_add(1);
                } else {
                    e75_passages_.fetch_add(job->real_count);
                    if (job->e75_chunks) job->e75_chunks->fetch_add(1);
                }
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(*job->done_mtx);
                if (job->err_out && job->err_out->empty()) *job->err_out = ex.what();
            }
            if (job->remaining->fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lk(*job->done_mtx);
                job->done_cv->notify_one();
            }
        }
    }

public:
    void init(const std::string& model_dir, const std::string& profile_s) {
        start_time_ = Clock::now();
        profile_str_ = profile_s;
        auto prof = parse_profile(profile_s);

        devs_ = tt::tt_metal::detail::CreateDevices({0, 1}, 1, DEFAULT_L1_SMALL_SIZE, 32 * 1024 * 1024);
        e150_ = devs_.at(0);
        e75_  = devs_.at(1);
        e150_->enable_program_cache();
        e75_->enable_program_cache();

        tok_.load(model_dir + "/vocab.txt");
        enc0_.load(e150_, 0, model_dir, prof);
        enc1_.load(e75_,  1, model_dir, prof);
        model_name_ = enc0_.config().model_name;

        // Warm up common L1-optimal batch/seq shapes on BOTH cards so live queries have 0 JIT stall
        std::vector<std::string> warm_seed(32, "Mathematical mechanism equivalence via exponential family normalization and partition function invariants.");
        for (uint32_t seq : {64u, 128u}) {
            for (uint32_t b : {1u, 8u, 32u}) {
                std::vector<std::string> sub(warm_seed.begin(), warm_seed.begin() + b);
                auto tb = tok_.encode_batch(sub, seq);
                (void)enc0_.encode_tokenized(tb, false);
                (void)enc1_.encode_tokenized(tb, false);
            }
        }
        {
            auto tb = tok_.encode_batch(warm_seed, 256);
            (void)enc0_.encode_tokenized(tb, false);
            (void)enc1_.encode_tokenized(tb, false);
        }

        worker0_ = std::thread(&DualCardCoprocessor::worker_loop, this, 0, &enc0_);
        worker1_ = std::thread(&DualCardCoprocessor::worker_loop, this, 1, &enc1_);
    }

    ~DualCardCoprocessor() {
        shutdown_.store(true);
        q_cv_.notify_all();
        if (worker0_.joinable()) worker0_.join();
        if (worker1_.joinable()) worker1_.join();
        if (!devs_.empty()) {
            tt::tt_metal::detail::CloseDevices(devs_);
            devs_.clear();
        }
    }

    uint32_t hidden_size() const { return enc0_.config().hidden_size; }
    const std::string& model_name() const { return model_name_; }
    const std::string& profile() const { return profile_str_; }

    struct EmbedMeta {
        double wall_ms = 0.0;
        double tok_ms = 0.0;
        int e150_chunks = 0;
        int e75_chunks = 0;
        uint32_t seq_len = 128;
    };

    std::vector<float> embed_texts(
        const std::vector<std::string>& texts,
        uint32_t seq_len,
        const std::string& prefix,
        EmbedMeta& meta)
    {
        auto t_all = Clock::now();
        total_requests_.fetch_add(1);
        const size_t N = texts.size();
        const uint32_t H = hidden_size();
        if (N == 0) return {};

        // Snap seq_len to supported multiples of 32 (64, 128, 256)
        if (seq_len <= 64) seq_len = 64;
        else if (seq_len <= 128) seq_len = 128;
        else seq_len = 256;
        meta.seq_len = seq_len;

        // Optimal chunk size for Grayskull L1 SRAM sweet spot:
        // Small single/micro requests (N <= 8) stay unpadded (or padded to 1/8) for ultra-low latency (~4-8 ms);
        // Bulk requests chunk at B=32 (100% L1 SRAM, 2,814 pass/s BGE / 4,037 pass/s MiniLM!).
        uint32_t chunk_b = 32;
        if (N == 1) chunk_b = 1;
        else if (N <= 8) chunk_b = 8;

        const size_t num_chunks = (N + chunk_b - 1) / chunk_b;
        std::vector<float> out(N * H, 0.0f);
        std::vector<ChunkJob> jobs(num_chunks);

        // Parallel WordPiece tokenization on host CPU threads
        auto t_tok = Clock::now();
        size_t tok_threads = std::min<size_t>(num_chunks, 8);
        if (tok_threads <= 1) {
            for (size_t c = 0; c < num_chunks; ++c) {
                size_t start = c * chunk_b;
                uint32_t real_n = static_cast<uint32_t>(std::min<size_t>(chunk_b, N - start));
                std::vector<std::string> sub;
                sub.reserve(chunk_b);
                for (uint32_t i = 0; i < real_n; ++i) sub.push_back(texts[start + i]);
                // Pad final partial chunk to chunk_b so TT-Metal program cache always hits!
                while (sub.size() < chunk_b) sub.emplace_back("");
                jobs[c].batch = tok_.encode_batch(sub, seq_len, prefix);
                jobs[c].real_count = real_n;
                jobs[c].out_dst = out.data() + start * H;
                jobs[c].hidden_size = H;
            }
        } else {
            std::atomic<size_t> next_c{0};
            std::vector<std::thread> ts;
            for (size_t t = 0; t < tok_threads; ++t) {
                ts.emplace_back([&]() {
                    while (true) {
                        size_t c = next_c.fetch_add(1);
                        if (c >= num_chunks) break;
                        size_t start = c * chunk_b;
                        uint32_t real_n = static_cast<uint32_t>(std::min<size_t>(chunk_b, N - start));
                        std::vector<std::string> sub;
                        sub.reserve(chunk_b);
                        for (uint32_t i = 0; i < real_n; ++i) sub.push_back(texts[start + i]);
                        while (sub.size() < chunk_b) sub.emplace_back("");
                        jobs[c].batch = tok_.encode_batch(sub, seq_len, prefix);
                        jobs[c].real_count = real_n;
                        jobs[c].out_dst = out.data() + start * H;
                        jobs[c].hidden_size = H;
                    }
                });
            }
            for (auto& th : ts) th.join();
        }
        meta.tok_ms = ms_since(t_tok);

        // Dispatch all chunks concurrently into the dual-card e150 + e75 work-stealing queue
        std::atomic<int> remaining{static_cast<int>(num_chunks)};
        std::atomic<int> c0{0}, c1{0};
        std::mutex done_mtx;
        std::condition_variable done_cv;
        std::string err_msg;

        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            for (size_t c = 0; c < num_chunks; ++c) {
                jobs[c].remaining = &remaining;
                jobs[c].e150_chunks = &c0;
                jobs[c].e75_chunks = &c1;
                jobs[c].done_mtx = &done_mtx;
                jobs[c].done_cv = &done_cv;
                jobs[c].err_out = &err_msg;
                queue_.push(&jobs[c]);
            }
        }
        q_cv_.notify_all();

        {
            std::unique_lock<std::mutex> lk(done_mtx);
            done_cv.wait(lk, [&]() { return remaining.load() == 0; });
        }

        if (!err_msg.empty()) throw std::runtime_error(err_msg);

        total_passages_.fetch_add(N);
        meta.e150_chunks = c0.load();
        meta.e75_chunks = c1.load();
        meta.wall_ms = ms_since(t_all);
        return out;
    }

    std::vector<float> similarity_matmul(
        const float* Q, uint32_t M, const float* K, uint32_t N, uint32_t D, double* dev_ms)
    {
        total_sim_calls_.fetch_add(1);
        return enc0_.batched_cosine_matmul(Q, M, K, N, D, dev_ms);
    }

    std::vector<float> project(
        const float* X, uint32_t N, uint32_t D_in, const float* P, uint32_t D_out, bool norm, double* dev_ms)
    {
        total_proj_calls_.fetch_add(1);
        return enc0_.project_embeddings(X, N, D_in, P, D_out, norm, dev_ms);
    }

    std::vector<uint32_t> rabitq_topk(
        const float* Q, uint32_t M, const float* K, uint32_t N,
        uint32_t* workers_used_out, double* dev_ms)
    {
        total_rabitq_calls_.fetch_add(1);
        auto q_packed = pgnmi::kernels::rabitq_pack_corpus_384(Q, M);
        auto k_packed = pgnmi::kernels::rabitq_pack_corpus_384(K, N);
        return enc0_.rabitq_hamming_topk(q_packed.data(), M, k_packed.data(), N, workers_used_out, dev_ms);
    }

    std::vector<float> ppr_diffuse(
        const float* A, const float* H0, uint32_t num_clusters, uint32_t D,
        uint32_t num_hops, float alpha, double* dev_ms)
    {
        total_ppr_calls_.fetch_add(1);
        return enc0_.ppr_graph_diffuse(A, H0, num_clusters, D, num_hops, alpha, dev_ms);
    }

    nlohmann::json telemetry_json() {
        auto t0 = read_card_telemetry(0);
        auto t1 = read_card_telemetry(1);
        size_t qdepth = 0;
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            qdepth = queue_.size();
        }
        double up_s = ms_since(start_time_) / 1000.0;
        uint64_t tp = total_passages_.load();
        double comp_s = static_cast<double>(total_compute_us_.load()) / 1e6;
        return {
            {"service", "papergraph-nmi-coprocessor"},
            {"status", "ok"},
            {"host", "spinoza"},
            {"model", model_name_},
            {"pooling", enc0_.config().pooling},
            {"precision_profile", profile_str_},
            {"embedding_dim", hidden_size()},
            {"uptime_s", up_s},
            {"queue_depth", qdepth},
            {"totals", {
                {"requests", total_requests_.load()},
                {"passages_embedded", tp},
                {"e150_passages", e150_passages_.load()},
                {"e75_passages", e75_passages_.load()},
                {"similarity_calls", total_sim_calls_.load()},
                {"projection_calls", total_proj_calls_.load()},
                {"rabitq_calls", total_rabitq_calls_.load()},
                {"ppr_diffuse_calls", total_ppr_calls_.load()},
                {"avg_card_passages_per_sec", comp_s > 1e-6 ? (static_cast<double>(tp) / comp_s * 2.0) : 0.0},
            }},
            {"cards", nlohmann::json::array({
                {
                    {"device_id", 0}, {"board", "Grayskull e150"}, {"grid", "12x9 (108 cores)"},
                    {"temp_c", t0.temp_c}, {"power_w", t0.power_w}, {"voltage_v", t0.voltage_v},
                    {"current_a", t0.current_a}, {"aiclk_mhz", t0.aiclk_mhz}, {"aer_total", t0.aer_total}
                },
                {
                    {"device_id", 1}, {"board", "Grayskull e75"}, {"grid", "11x8 (88 cores)"},
                    {"temp_c", t1.temp_c}, {"power_w", t1.power_w}, {"voltage_v", t1.voltage_v},
                    {"current_a", t1.current_a}, {"aiclk_mhz", t1.aiclk_mhz}, {"aer_total", t1.aer_total}
                }
            })},
            {"combined_card_power_w", t0.power_w + t1.power_w},
        };
    }
};

// ============================================================================
// Minimal Robust HTTP/1.1 Server (Supports Keep-Alive & Large POST Bodies)
// ============================================================================
static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static void send_json(int fd, int status, const std::string& status_txt, const nlohmann::json& body) {
    std::string payload = body.dump();
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_txt << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << payload.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_all(fd, hdr.data(), hdr.size());
    send_all(fd, payload.data(), payload.size());
}

static bool read_http_request(int fd, std::string& method, std::string& path,
                              std::unordered_map<std::string, std::string>& headers,
                              std::string& body)
{
    std::string buf;
    buf.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 1024 * 1024) return false;
    }
    std::string hdr_block = buf.substr(0, hdr_end);
    body = buf.substr(hdr_end + 4);

    std::istringstream iss(hdr_block);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    {
        std::istringstream rl(req_line);
        rl >> method >> path;
        if (method.empty() || path.empty()) return false;
    }
    std::string line;
    size_t content_len = 0;
    bool seen_content_len = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = line.substr(0, colon);
        std::string v = line.substr(colon + 1);
        for (auto& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        size_t vs = v.find_first_not_of(" \t");
        v = (vs == std::string::npos) ? "" : v.substr(vs);
        size_t ve = v.find_last_not_of(" \t");
        if (ve != std::string::npos) v.resize(ve + 1);
        if (k == "transfer-encoding") {
            return false; // Reject chunked/TE framing to prevent RFC 9112 CL.TE/TE.CL smuggling
        }
        if (k == "content-length") {
            if (v.empty()) return false;
            for (unsigned char ch : v) {
                if (!std::isdigit(ch)) return false; // rejects negative / non-numeric Content-Length
            }
            size_t parsed_len = 0;
            try { parsed_len = std::stoull(v); } catch (...) { return false; }
            if (seen_content_len && parsed_len != content_len) return false; // reject smuggling
            content_len = parsed_len;
            seen_content_len = true;
        }
        headers[k] = v;
    }
    // Cap body at 64 MiB
    if (content_len > 64ULL * 1024ULL * 1024ULL) return false;
    body.reserve(content_len);
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        body.append(tmp, static_cast<size_t>(n));
    }
    if (body.size() > content_len) body.resize(content_len);
    return true;
}

static bool constant_time_eq(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    return diff == 0;
}

static void handle_client(int cfd, DualCardCoprocessor* coproc, const std::string& auth_token) {
    struct ClientGuard {
        int fd;
        ~ClientGuard() {
            if (fd >= 0) ::close(fd);
            g_active_clients.fetch_sub(1);
        }
    } guard{cfd};

    struct timeval tv{120, 0};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int nodelay = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    std::string method, path, body;
    std::unordered_map<std::string, std::string> headers;
    if (!read_http_request(cfd, method, path, headers, body)) {
        return;
    }

    // Strip query string
    auto qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);

    if (method == "GET" && path == "/health") {
        send_json(cfd, 200, "OK", {
            {"status", "ok"},
            {"service", "papergraph-nmi-coprocessor"},
            {"model", coproc->model_name()},
            {"precision_profile", coproc->profile()},
            {"embedding_dim", coproc->hidden_size()},
            {"cards", {"Grayskull e150 (dev0)", "Grayskull e75 (dev1)"}},
        });
        return;
    }

    // Require Bearer auth on all non-health endpoints when token is configured
    if (!auth_token.empty()) {
        std::string expected = "Bearer " + auth_token;
        auto it = headers.find("authorization");
        if (it == headers.end() || !constant_time_eq(it->second, expected)) {
            send_json(cfd, 401, "Unauthorized", {{"error", "Invalid or missing Authorization bearer token"}});
            return;
        }
    }

    try {
        if (method == "GET" && path == "/telemetry") {
            send_json(cfd, 200, "OK", coproc->telemetry_json());
        } else if (method == "POST" && path == "/embed") {
            auto req = nlohmann::json::parse(body);
            if (!req.is_object() || !req.contains("texts") || !req.at("texts").is_array()) {
                send_json(cfd, 400, "Bad Request", {{"error", "'texts' must be a JSON array of strings"}});
                return;
            }
            auto texts = req.at("texts").get<std::vector<std::string>>();
            if (texts.size() > MAX_EMBED_BATCH_TEXTS) {
                send_json(cfd, 400, "Bad Request", {{"error", "Batch exceeds maximum 4096 texts"}});
                return;
            }
            for (auto& t : texts) {
                if (t.size() > MAX_SINGLE_TEXT_BYTES) t.resize(MAX_SINGLE_TEXT_BYTES);
            }
            int64_t raw_seq = req.value("seq_len", int64_t{128});
            if (raw_seq <= 0 || raw_seq > 4096) {
                send_json(cfd, 400, "Bad Request", {{"error", "'seq_len' must be in [1, 4096]"}});
                return;
            }
            uint32_t seq_len = static_cast<uint32_t>(raw_seq);
            std::string prefix = req.value("prefix", "");
            if (prefix.size() > 256) prefix.resize(256);
            std::string fmt = req.value("format", "json");
            if (fmt != "json" && fmt != "f16_b64" && fmt != "f32_b64") {
                send_json(cfd, 400, "Bad Request", {{"error", "Invalid format; must be json, f16_b64, or f32_b64"}});
                return;
            }

            DualCardCoprocessor::EmbedMeta meta;
            auto embs = coproc->embed_texts(texts, seq_len, prefix, meta);
            const uint32_t H = coproc->hidden_size();
            const size_t N = texts.size();

            nlohmann::json resp = {
                {"model", coproc->model_name()},
                {"precision_profile", coproc->profile()},
                {"count", N},
                {"dim", H},
                {"seq_len", meta.seq_len},
                {"wall_ms", meta.wall_ms},
                {"tok_ms", meta.tok_ms},
                {"passages_per_sec", meta.wall_ms > 0.0 ? (static_cast<double>(N) * 1000.0 / meta.wall_ms) : 0.0},
                {"e150_chunks", meta.e150_chunks},
                {"e75_chunks", meta.e75_chunks},
                {"format", fmt},
            };
            if (fmt == "f32_b64") {
                resp["embeddings_b64"] = b64_encode(
                    reinterpret_cast<const uint8_t*>(embs.data()), embs.size() * sizeof(float));
            } else if (fmt == "f16_b64") {
                std::vector<uint16_t> f16(embs.size());
                for (size_t i = 0; i < embs.size(); ++i) f16[i] = f32_to_f16(embs[i]);
                resp["embeddings_b64"] = b64_encode(
                    reinterpret_cast<const uint8_t*>(f16.data()), f16.size() * sizeof(uint16_t));
            } else {
                nlohmann::json arr = nlohmann::json::array();
                for (size_t i = 0; i < N; ++i) {
                    std::vector<float> row(embs.begin() + i * H, embs.begin() + (i + 1) * H);
                    arr.push_back(std::move(row));
                }
                resp["embeddings"] = std::move(arr);
            }
            send_json(cfd, 200, "OK", resp);
        } else if (method == "POST" && path == "/similarity") {
            auto req = nlohmann::json::parse(body);
            int64_t m_raw = req.at("q_rows").get<int64_t>();
            int64_t n_raw = req.at("k_rows").get<int64_t>();
            int64_t d_raw = req.value("dim", static_cast<int64_t>(coproc->hidden_size()));
            int64_t tk_raw = req.value("top_k", int64_t{20});
            if (m_raw <= 0 || m_raw > MAX_SIM_Q_ROWS || n_raw <= 0 || n_raw > MAX_SIM_K_ROWS ||
                d_raw <= 0 || d_raw > MAX_DIM || tk_raw <= 0) {
                send_json(cfd, 400, "Bad Request", {{"error", "Invalid dimensions: q_rows/k_rows/dim/top_k must be positive and within bounds"}});
                return;
            }
            uint32_t M = static_cast<uint32_t>(m_raw);
            uint32_t N = static_cast<uint32_t>(n_raw);
            uint32_t D = static_cast<uint32_t>(d_raw);
            uint32_t top_k = std::min<uint32_t>(static_cast<uint32_t>(tk_raw), N);
            std::vector<uint8_t> qb, kb;
            if (!b64_decode_checked(req.at("queries_f32_b64").get<std::string>(), qb) ||
                !b64_decode_checked(req.at("keys_f32_b64").get<std::string>(), kb)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Malformed Base64 payload"}});
                return;
            }
            if (qb.size() != static_cast<size_t>(M) * D * 4 || kb.size() != static_cast<size_t>(N) * D * 4) {
                send_json(cfd, 400, "Bad Request", {{"error", "Buffer size mismatch"}});
                return;
            }
            const float* qf = reinterpret_cast<const float*>(qb.data());
            const float* kf = reinterpret_cast<const float*>(kb.data());
            if (!all_finite_f32(qf, static_cast<size_t>(M) * D) || !all_finite_f32(kf, static_cast<size_t>(N) * D)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Non-finite (NaN/Inf) float values rejected"}});
                return;
            }
            double dev_ms = 0.0;
            auto scores = coproc->similarity_matmul(qf, M, kf, N, D, &dev_ms);

            nlohmann::json results = nlohmann::json::array();
            for (uint32_t r = 0; r < M; ++r) {
                const float* row = scores.data() + static_cast<size_t>(r) * N;
                std::vector<std::pair<float, uint32_t>> pairs(N);
                for (uint32_t c = 0; c < N; ++c) pairs[c] = {row[c], c};
                std::partial_sort(pairs.begin(), pairs.begin() + top_k, pairs.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                nlohmann::json hits = nlohmann::json::array();
                for (uint32_t k = 0; k < top_k; ++k) {
                    hits.push_back({{"index", pairs[k].second}, {"score", pairs[k].first}});
                }
                results.push_back(std::move(hits));
            }
            send_json(cfd, 200, "OK", {
                {"q_rows", M}, {"k_rows", N}, {"dim", D}, {"top_k", top_k},
                {"device_ms", dev_ms}, {"results", std::move(results)},
            });
        } else if (method == "POST" && path == "/project") {
            auto req = nlohmann::json::parse(body);
            int64_t n_raw = req.at("rows").get<int64_t>();
            int64_t di_raw = req.at("d_in").get<int64_t>();
            int64_t do_raw = req.at("d_out").get<int64_t>();
            if (n_raw <= 0 || n_raw > MAX_SIM_K_ROWS || di_raw <= 0 || di_raw > MAX_DIM ||
                do_raw <= 0 || do_raw > MAX_DIM) {
                send_json(cfd, 400, "Bad Request", {{"error", "Invalid projection dimensions"}});
                return;
            }
            uint32_t N = static_cast<uint32_t>(n_raw);
            uint32_t D_in = static_cast<uint32_t>(di_raw);
            uint32_t D_out = static_cast<uint32_t>(do_raw);
            bool l2n = req.value("l2_normalize", true);
            std::vector<uint8_t> xb, pb;
            if (!b64_decode_checked(req.at("vectors_f32_b64").get<std::string>(), xb) ||
                !b64_decode_checked(req.at("proj_f32_b64").get<std::string>(), pb)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Malformed Base64 payload"}});
                return;
            }
            if (xb.size() != static_cast<size_t>(N) * D_in * 4 || pb.size() != static_cast<size_t>(D_in) * D_out * 4) {
                send_json(cfd, 400, "Bad Request", {{"error", "Buffer size mismatch"}});
                return;
            }
            const float* xf = reinterpret_cast<const float*>(xb.data());
            const float* pf = reinterpret_cast<const float*>(pb.data());
            if (!all_finite_f32(xf, static_cast<size_t>(N) * D_in) || !all_finite_f32(pf, static_cast<size_t>(D_in) * D_out)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Non-finite (NaN/Inf) float values rejected"}});
                return;
            }
            double dev_ms = 0.0;
            auto out = coproc->project(xf, N, D_in, pf, D_out, l2n, &dev_ms);
            send_json(cfd, 200, "OK", {
                {"rows", N}, {"d_out", D_out}, {"device_ms", dev_ms},
                {"embeddings_b64", b64_encode(reinterpret_cast<const uint8_t*>(out.data()), out.size() * sizeof(float))},
            });
        } else if (method == "POST" && path == "/rabitq_topk") {
            auto req = nlohmann::json::parse(body);
            int64_t m_raw = req.at("q_rows").get<int64_t>();
            int64_t n_raw = req.at("k_rows").get<int64_t>();
            int64_t d_raw = req.value("dim", int64_t{384});
            int64_t tk_raw = req.value("top_k", int64_t{16});
            if (m_raw <= 0 || m_raw > static_cast<int64_t>(pgnmi::kernels::RABITQ_MAX_QUERIES) ||
                n_raw <= 0 || n_raw > 262144 || d_raw != 384 || tk_raw <= 0) {
                send_json(cfd, 400, "Bad Request", {{"error", "Invalid dimensions: q_rows in [1..64], k_rows in [1..262144], dim==384, top_k>0"}});
                return;
            }
            const uint32_t M = static_cast<uint32_t>(m_raw);
            const uint32_t N = static_cast<uint32_t>(n_raw);
            const uint32_t top_k = std::min<uint32_t>(static_cast<uint32_t>(tk_raw), std::min<uint32_t>(pgnmi::kernels::RABITQ_TOPK_K, N));
            std::vector<uint8_t> qb, kb;
            if (!b64_decode_checked(req.at("queries_f32_b64").get<std::string>(), qb) ||
                !b64_decode_checked(req.at("keys_f32_b64").get<std::string>(), kb)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Malformed Base64 payload"}});
                return;
            }
            if (qb.size() != static_cast<size_t>(M) * 384u * 4u || kb.size() != static_cast<size_t>(N) * 384u * 4u) {
                send_json(cfd, 400, "Bad Request", {{"error", "Buffer size mismatch"}});
                return;
            }
            const float* qf = reinterpret_cast<const float*>(qb.data());
            const float* kf = reinterpret_cast<const float*>(kb.data());
            if (!all_finite_f32(qf, static_cast<size_t>(M) * 384u) || !all_finite_f32(kf, static_cast<size_t>(N) * 384u)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Non-finite (NaN/Inf) float values rejected"}});
                return;
            }
            uint32_t workers_used = 0;
            double dev_ms = 0.0;
            auto packed_topk = coproc->rabitq_topk(qf, M, kf, N, &workers_used, &dev_ms);
            nlohmann::json results = nlohmann::json::array();
            for (uint32_t r = 0; r < M; ++r) {
                nlohmann::json hits = nlohmann::json::array();
                for (uint32_t k = 0; k < top_k; ++k) {
                    uint32_t pk = packed_topk[static_cast<size_t>(r) * pgnmi::kernels::RABITQ_TOPK_K + k];
                    if (pk == pgnmi::kernels::RABITQ_SENTINEL) break;
                    auto h = pgnmi::kernels::rabitq_unpack_hit(pk);
                    hits.push_back({{"index", h.doc_id}, {"hamming_dist", h.hamming_dist}, {"est_cosine", h.est_cosine}});
                }
                results.push_back(std::move(hits));
            }
            send_json(cfd, 200, "OK", {
                {"q_rows", M}, {"k_rows", N}, {"dim", 384}, {"top_k", top_k},
                {"rv32_workers", workers_used}, {"device_ms", dev_ms}, {"results", std::move(results)},
            });
        } else if (method == "POST" && path == "/ppr_diffuse") {
            auto req = nlohmann::json::parse(body);
            int64_t c_raw = req.at("clusters").get<int64_t>();
            int64_t d_raw = req.value("dim", int64_t{384});
            int64_t h_raw = req.value("num_hops", int64_t{4});
            double  a_raw = req.value("alpha", 0.20);
            if (c_raw <= 0 || c_raw > 1024 || d_raw <= 0 || d_raw > 512 || (d_raw % 128) != 0 ||
                h_raw <= 0 || h_raw > 16 || !std::isfinite(a_raw) || a_raw <= 0.0 || a_raw >= 1.0) {
                send_json(cfd, 400, "Bad Request", {{"error", "Invalid PPR parameters: clusters in [1..1024], dim in {128,256,384,512}, hops in [1..16], alpha in (0,1)"}});
                return;
            }
            const uint32_t C = static_cast<uint32_t>(c_raw);
            const uint32_t D = static_cast<uint32_t>(d_raw);
            const uint32_t H = static_cast<uint32_t>(h_raw);
            std::vector<uint8_t> ab, hb;
            if (!b64_decode_checked(req.at("adj_f32_b64").get<std::string>(), ab) ||
                !b64_decode_checked(req.at("embeddings_f32_b64").get<std::string>(), hb)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Malformed Base64 payload"}});
                return;
            }
            if (ab.size() != static_cast<size_t>(C) * 32u * 32u * 4u || hb.size() != static_cast<size_t>(C) * 32u * D * 4u) {
                send_json(cfd, 400, "Bad Request", {{"error", "Buffer size mismatch"}});
                return;
            }
            const float* af = reinterpret_cast<const float*>(ab.data());
            const float* hf = reinterpret_cast<const float*>(hb.data());
            if (!all_finite_f32(af, static_cast<size_t>(C) * 1024u) || !all_finite_f32(hf, static_cast<size_t>(C) * 32u * D)) {
                send_json(cfd, 400, "Bad Request", {{"error", "Non-finite (NaN/Inf) float values rejected"}});
                return;
            }
            double dev_ms = 0.0;
            auto out = coproc->ppr_diffuse(af, hf, C, D, H, static_cast<float>(a_raw), &dev_ms);
            send_json(cfd, 200, "OK", {
                {"clusters", C}, {"nodes", C * 32u}, {"dim", D}, {"num_hops", H}, {"alpha", a_raw},
                {"device_ms", dev_ms},
                {"embeddings_b64", b64_encode(reinterpret_cast<const uint8_t*>(out.data()), out.size() * sizeof(float))},
            });
        } else {
            send_json(cfd, 404, "Not Found", {{"error", "Unknown endpoint: " + path}});
        }
    } catch (const nlohmann::json::exception& ex) {
        send_json(cfd, 400, "Bad Request", {{"error", std::string("Invalid JSON request: ") + ex.what()}});
    } catch (const std::exception& ex) {
        send_json(cfd, 500, "Internal Server Error", {{"error", ex.what()}});
    }
}

int main(int argc, char** argv) {
    std::string model_dir = "/home/baruch/programs/tenstorrent-greyskull-dev_20251023_031811/papergraph-nmi_spinoza_1797985506/models/bge-small-en-v1.5";
    std::string profile = "bfp8_hifi2";
    int port = 8889;
    std::string bind_host = "0.0.0.0";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--profile" && i + 1 < argc) profile = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) bind_host = argv[++i];
    }

    std::string auth_token;
    if (const char* env_tok = std::getenv("PGNMI_COPROCESSOR_TOKEN")) {
        auth_token = env_tok;
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);
    std::signal(SIGPIPE, SIG_IGN);

    UmdProcessLock lock(true);
    std::cout << "[gs_nmi_coprocessor] Initializing dual Grayskull (e150 + e75) model=" << model_dir
              << " profile=" << profile << " ..." << std::endl;

    DualCardCoprocessor coproc;
    coproc.init(model_dir, profile);

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) throw std::runtime_error("socket() failed");
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr);

    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(sfd);
        throw std::runtime_error("bind() failed on port " + std::to_string(port));
    }
    if (::listen(sfd, 128) != 0) {
        ::close(sfd);
        throw std::runtime_error("listen() failed");
    }
    g_listen_fd.store(sfd);

    std::cout << "[gs_nmi_coprocessor] READY on http://" << bind_host << ":" << port
              << " (model=" << coproc.model_name() << ", dim=" << coproc.hidden_size()
              << ", auth=" << (auth_token.empty() ? "disabled" : "bearer") << ")" << std::endl;

    while (!g_stop.load()) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(sfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) {
            if (g_stop.load()) break;
            continue;
        }
        if (g_active_clients.fetch_add(1) >= MAX_CONCURRENT_CLIENTS) {
            g_active_clients.fetch_sub(1);
            send_json(cfd, 503, "Service Unavailable", {{"error", "Coprocessor concurrency cap reached"}});
            ::close(cfd);
            continue;
        }
        std::thread(handle_client, cfd, &coproc, auth_token).detach();
    }

    std::cout << "[gs_nmi_coprocessor] Shutting down cleanly..." << std::endl;
    int final_fd = g_listen_fd.exchange(-1);
    if (final_fd >= 0) ::close(final_fd);
    return 0;
}
