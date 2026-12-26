#pragma once
// ============================================================================
// PaperGraph NMI — Safetensors Mmap Loader, UMD Lock, Sysfs/HWMON Telemetry
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

namespace pgnmi {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Process-wide flock guard against concurrent UMD opens on /dev/tenstorrent/*
class UmdProcessLock {
    int fd_ = -1;
public:
    explicit UmdProcessLock(bool non_blocking = false) {
        fd_ = ::open("/tmp/grayskull_tt_metal_umd.lock", O_CREAT | O_RDWR | O_NOFOLLOW, 0600);
        if (fd_ < 0) throw std::runtime_error("Failed to open /tmp/grayskull_tt_metal_umd.lock");
        int op = LOCK_EX | (non_blocking ? LOCK_NB : 0);
        if (::flock(fd_, op) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Another Tenstorrent tt-metal process holds /tmp/grayskull_tt_metal_umd.lock");
        }
    }
    ~UmdProcessLock() {
        if (fd_ >= 0) {
            ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
    }
    UmdProcessLock(const UmdProcessLock&) = delete;
    UmdProcessLock& operator=(const UmdProcessLock&) = delete;
};

struct CardTelemetry {
    int dev_id = 0;
    std::string board_name;
    double temp_c = 0.0;
    double power_w = 0.0;
    double voltage_v = 0.0;
    double current_a = 0.0;
    double aiclk_mhz = 0.0;
    uint64_t aer_total = 0;
};

namespace detail {
inline std::string read_sysfs_str(const std::string& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    return s;
}
inline double read_sysfs_num(const std::string& p) {
    auto s = read_sysfs_str(p);
    if (s.empty()) return 0.0;
    try { return std::stod(s); } catch (...) { return 0.0; }
}
inline uint64_t sum_aer_file(const std::string& p) {
    std::ifstream f(p);
    if (!f) return 0;
    uint64_t total = 0;
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find_last_of(' ');
        if (pos != std::string::npos) {
            try { total += std::stoull(line.substr(pos + 1)); } catch (...) {}
        }
    }
    return total;
}
} // namespace detail

inline CardTelemetry read_card_telemetry(int dev_id) {
    CardTelemetry t;
    t.dev_id = dev_id;
    t.board_name = (dev_id == 0) ? "Grayskull e150" : "Grayskull e75";
    std::string base = "/sys/class/tenstorrent/tenstorrent!" + std::to_string(dev_id);
    t.aiclk_mhz = detail::read_sysfs_num(base + "/tt_aiclk");
    std::string hwmon_dir = base + "/device/hwmon";
    if (std::filesystem::exists(hwmon_dir)) {
        for (auto& e : std::filesystem::directory_iterator(hwmon_dir)) {
            std::string hp = e.path().string();
            double tm = detail::read_sysfs_num(hp + "/temp1_input");
            double pw = detail::read_sysfs_num(hp + "/power1_input");
            double vv = detail::read_sysfs_num(hp + "/in0_input");
            double ia = detail::read_sysfs_num(hp + "/curr1_input");
            if (tm > 0) t.temp_c = tm / 1000.0;
            if (pw > 0) t.power_w = pw / 1e6;
            if (vv > 0) t.voltage_v = vv / 1000.0;
            if (ia > 0) t.current_a = ia / 1000.0;
            break;
        }
    }
    std::string bdf = (dev_id == 0) ? "0000:01:00.0" : "0000:10:00.0";
    t.aer_total = detail::sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_correctable")
                + detail::sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_nonfatal")
                + detail::sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_fatal");
    return t;
}

struct BertConfig {
    std::string model_name;
    std::string pooling = "mean"; // "mean" or "cls"
    uint32_t hidden_size = 384;
    uint32_t intermediate_size = 1536;
    uint32_t num_hidden_layers = 6;
    uint32_t num_attention_heads = 12;
    uint32_t head_dim = 32;
    uint32_t vocab_size = 30522;
    uint32_t max_position_embeddings = 512;
    float layer_norm_eps = 1e-12f;
};

struct SafeTensorMeta {
    std::string dtype;
    std::vector<uint32_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

class SafeTensorsFile {
    int fd_ = -1;
    void* map_ = nullptr;
    size_t fsize_ = 0;
    const uint8_t* data_base_ = nullptr;
    std::unordered_map<std::string, SafeTensorMeta> metas_;
public:
    SafeTensorsFile() = default;
    explicit SafeTensorsFile(const std::string& path) { open(path); }
    ~SafeTensorsFile() { close(); }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    void close() {
        if (map_ && map_ != MAP_FAILED) ::munmap(map_, fsize_);
        map_ = nullptr;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        fsize_ = 0;
        data_base_ = nullptr;
        metas_.clear();
    }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        fsize_ = static_cast<size_t>(st.st_size);
        map_ = ::mmap(nullptr, fsize_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            throw std::runtime_error("mmap failed: " + path);
        }
        const uint8_t* base = static_cast<const uint8_t*>(map_);
        if (fsize_ < 8) throw std::runtime_error("Truncated safetensors: " + path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        // Overflow-safe bounds check (prevents 8 + hlen uint64 wraparound & OOB header read)
        if (hlen > static_cast<uint64_t>(fsize_ - 8) || hlen > 64ULL * 1024ULL * 1024ULL) {
            throw std::runtime_error("Invalid safetensors header length: " + path);
        }
        const uint64_t data_bytes = static_cast<uint64_t>(fsize_ - 8) - hlen;
        std::string hdr_str(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
        auto j = nlohmann::json::parse(hdr_str);
        if (!j.is_object()) throw std::runtime_error("Safetensors header must be JSON object");
        data_base_ = base + 8 + hlen;
        for (auto& [k, v] : j.items()) {
            if (k == "__metadata__") continue;
            SafeTensorMeta m;
            m.dtype = v.at("dtype").get<std::string>();
            for (auto& d : v.at("shape")) m.shape.push_back(d.get<uint32_t>());
            m.off_begin = v.at("data_offsets").at(0).get<uint64_t>();
            m.off_end   = v.at("data_offsets").at(1).get<uint64_t>();
            if (m.off_begin > m.off_end || m.off_end > data_bytes) {
                throw std::runtime_error("Out-of-bounds safetensors data_offsets for tensor: " + k);
            }
            metas_[k] = std::move(m);
        }
    }

    bool has(const std::string& name) const {
        return metas_.find(name) != metas_.end();
    }

    const SafeTensorMeta& meta(const std::string& name) const {
        auto it = metas_.find(name);
        if (it == metas_.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const float* f32_ptr(const std::string& name) const {
        const auto& m = meta(name);
        if (m.dtype != "F32") throw std::runtime_error("Expected F32 tensor: " + name);
        if (((m.off_end - m.off_begin) % sizeof(float)) != 0) {
            throw std::runtime_error("Unaligned F32 tensor byte length: " + name);
        }
        return reinterpret_cast<const float*>(data_base_ + m.off_begin);
    }

    std::vector<float> f32_vec(const std::string& name) const {
        const auto& m = meta(name);
        if (m.dtype != "F32") throw std::runtime_error("Expected F32 tensor: " + name);
        const uint64_t byte_len = m.off_end - m.off_begin;
        if ((byte_len % sizeof(float)) != 0) {
            throw std::runtime_error("Unaligned F32 tensor byte length: " + name);
        }
        const size_t n = static_cast<size_t>(byte_len / sizeof(float));
        std::vector<float> out(n);
        if (n > 0) std::memcpy(out.data(), data_base_ + m.off_begin, static_cast<size_t>(byte_len));
        return out;
    }
};

inline BertConfig load_bert_config(const std::string& model_dir, const std::string& pooling_override = "") {
    std::ifstream f(model_dir + "/config.json");
    if (!f) throw std::runtime_error("Cannot open config.json in " + model_dir);
    auto j = nlohmann::json::parse(f);
    BertConfig c;
    c.model_name = std::filesystem::path(model_dir).filename().string();
    c.hidden_size = j.at("hidden_size").get<uint32_t>();
    c.intermediate_size = j.at("intermediate_size").get<uint32_t>();
    c.num_hidden_layers = j.at("num_hidden_layers").get<uint32_t>();
    c.num_attention_heads = j.at("num_attention_heads").get<uint32_t>();
    if (c.num_attention_heads == 0 || (c.hidden_size % c.num_attention_heads) != 0) {
        throw std::runtime_error("Invalid num_attention_heads in config.json");
    }
    c.head_dim = c.hidden_size / c.num_attention_heads;
    c.vocab_size = j.at("vocab_size").get<uint32_t>();
    c.max_position_embeddings = j.value("max_position_embeddings", 512u);
    c.layer_norm_eps = j.value("layer_norm_eps", 1e-12f);
    if (!pooling_override.empty()) {
        c.pooling = pooling_override;
    } else if (c.model_name.find("bge") != std::string::npos) {
        c.pooling = "cls";
    } else {
        c.pooling = "mean";
    }
    return c;
}

inline double cosine_sim_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 1e-20 || nb <= 1e-20) return 0.0;
    return dot / std::sqrt(na * nb);
}

inline double pcc_f32(const float* a, const float* b, size_t n) {
    if (n == 0) return 0.0;
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    if (da <= 1e-20 || db <= 1e-20) return 0.0;
    return num / std::sqrt(da * db);
}

} // namespace pgnmi
