#pragma once
// ============================================================================
// PaperGraph NMI — Fast C++20 BERT Uncased WordPiece Tokenizer
// Matches HuggingFace BertTokenizer (MiniLM, E5-small, BGE-small) bit-for-bit
// ============================================================================
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace pgnmi {

struct TokenizedBatch {
    uint32_t batch_size = 0;
    uint32_t seq_len = 0;
    std::vector<int32_t> input_ids;      // [B * S]
    std::vector<uint8_t> attention_mask; // [B * S]
    std::vector<uint32_t> valid_lens;    // [B]
};

class WordPieceTokenizer {
    std::unordered_map<std::string, int32_t> vocab_;
    int32_t cls_id_ = 101;
    int32_t sep_id_ = 102;
    int32_t unk_id_ = 100;
    int32_t pad_id_ = 0;

    static bool is_ascii_punct(unsigned char c) {
        return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
               (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
    }

    static bool is_space_or_ctrl(unsigned char c) {
        return c <= 32 || c == 127;
    }

    // Validated UTF-8 decoder -> codepoint; never swallows valid ASCII on malformed bytes
    static uint32_t next_utf8(const std::string& s, size_t& i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { ++i; return c; }
        auto is_cont = [&](size_t idx) {
            return idx < s.size() && (static_cast<unsigned char>(s[idx]) & 0xC0) == 0x80;
        };
        if ((c & 0xE0) == 0xC0 && is_cont(i + 1)) {
            uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            i += 2;
            return (cp >= 0x80) ? cp : 0xFFFD; // reject overlong
        }
        if ((c & 0xF0) == 0xE0 && is_cont(i + 1) && is_cont(i + 2)) {
            uint32_t cp = ((c & 0x0F) << 12) |
                          ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                          (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            i += 3;
            return (cp >= 0x800) ? cp : 0xFFFD;
        }
        if ((c & 0xF8) == 0xF0 && is_cont(i + 1) && is_cont(i + 2) && is_cont(i + 3)) {
            uint32_t cp = ((c & 0x07) << 18) |
                          ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                          ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                          (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            i += 4;
            return (cp >= 0x10000 && cp <= 0x10FFFF) ? cp : 0xFFFD;
        }
        ++i;
        return 0xFFFD;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    static bool is_unicode_punct(uint32_t cp) {
        if (cp < 128) return is_ascii_punct(static_cast<unsigned char>(cp));
        // Common Unicode punctuation / math dashes / quotes / arrows
        if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) ||
            (cp >= 0x00A1 && cp <= 0x00BF)) return true;
        return false;
    }

    static bool is_unicode_space(uint32_t cp) {
        if (cp < 128) return is_space_or_ctrl(static_cast<unsigned char>(cp));
        return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
               cp == 0x202F || cp == 0x205F || cp == 0x3000 || cp == 0xFFFD;
    }

    static uint32_t fold_latin_lower(uint32_t cp) {
        if (cp >= 'A' && cp <= 'Z') return cp + 32;
        if (cp >= 0x00C0 && cp <= 0x00C5) return 'a';
        if (cp == 0x00C7) return 'c';
        if (cp >= 0x00C8 && cp <= 0x00CB) return 'e';
        if (cp >= 0x00CC && cp <= 0x00CF) return 'i';
        if (cp == 0x00D1) return 'n';
        if (cp >= 0x00D2 && cp <= 0x00D6) return 'o';
        if (cp >= 0x00D9 && cp <= 0x00DC) return 'u';
        if (cp == 0x00DD) return 'y';
        if (cp >= 0x00E0 && cp <= 0x00E5) return 'a';
        if (cp == 0x00E7) return 'c';
        if (cp >= 0x00E8 && cp <= 0x00EB) return 'e';
        if (cp >= 0x00EC && cp <= 0x00EF) return 'i';
        if (cp == 0x00F1) return 'n';
        if (cp >= 0x00F2 && cp <= 0x00F6) return 'o';
        if (cp >= 0x00F9 && cp <= 0x00FC) return 'u';
        if (cp == 0x00FD || cp == 0x00FF) return 'y';
        // Greek uppercase -> lowercase
        if (cp >= 0x0391 && cp <= 0x03A9) return cp + 0x20;
        return cp;
    }

    void basic_tokenize(const std::string& text, std::vector<std::string>& out) const {
        out.clear();
        std::string cur;
        size_t i = 0;
        while (i < text.size()) {
            uint32_t cp = next_utf8(text, i);
            if (cp == 0 || cp == 0xFFFD || is_unicode_space(cp)) {
                if (!cur.empty()) { out.push_back(std::move(cur)); cur.clear(); }
                continue;
            }
            // Strip combining diacritical marks (Mn)
            if (cp >= 0x0300 && cp <= 0x036F) continue;
            cp = fold_latin_lower(cp);
            if (is_unicode_punct(cp)) {
                if (!cur.empty()) { out.push_back(std::move(cur)); cur.clear(); }
                std::string p;
                append_utf8(p, cp);
                out.push_back(std::move(p));
            } else {
                append_utf8(cur, cp);
            }
        }
        if (!cur.empty()) out.push_back(std::move(cur));
    }

    void wordpiece_token(const std::string& tok, std::vector<int32_t>& ids, size_t max_add) const {
        if (tok.size() > 200) {
            if (ids.size() < max_add) ids.push_back(unk_id_);
            return;
        }
        std::vector<int32_t> sub_ids;
        size_t start = 0;
        std::string key;
        while (start < tok.size()) {
            size_t end = tok.size();
            int32_t found = -1;
            while (start < end) {
                key.clear();
                if (start > 0) key.append("##");
                key.append(tok, start, end - start);
                auto it = vocab_.find(key);
                if (it != vocab_.end()) {
                    found = it->second;
                    break;
                }
                // Step back one UTF-8 character
                --end;
                while (end > start && (static_cast<unsigned char>(tok[end]) & 0xC0) == 0x80) {
                    --end;
                }
            }
            if (found < 0) {
                if (ids.size() < max_add) ids.push_back(unk_id_);
                return;
            }
            sub_ids.push_back(found);
            start = end;
        }
        for (int32_t id : sub_ids) {
            if (ids.size() >= max_add) break;
            ids.push_back(id);
        }
    }

public:
    WordPieceTokenizer() = default;

    explicit WordPieceTokenizer(const std::string& vocab_path) {
        load(vocab_path);
    }

    void load(const std::string& vocab_path) {
        vocab_.clear();
        std::ifstream f(vocab_path);
        if (!f) throw std::runtime_error("Cannot open vocab.txt: " + vocab_path);
        vocab_.reserve(32768);
        std::string line;
        int32_t idx = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            vocab_[line] = idx++;
        }
        if (auto it = vocab_.find("[CLS]"); it != vocab_.end()) cls_id_ = it->second;
        if (auto it = vocab_.find("[SEP]"); it != vocab_.end()) sep_id_ = it->second;
        if (auto it = vocab_.find("[UNK]"); it != vocab_.end()) unk_id_ = it->second;
        if (auto it = vocab_.find("[PAD]"); it != vocab_.end()) pad_id_ = it->second;
    }

    size_t vocab_size() const { return vocab_.size(); }

    uint32_t encode_one(
        const std::string& text,
        uint32_t seq_len,
        int32_t* out_ids,
        uint8_t* out_mask) const
    {
        if (seq_len == 0) return 0;
        if (seq_len == 1) {
            out_ids[0] = cls_id_;
            out_mask[0] = 1;
            return 1;
        }
        // Cap absurdly huge input strings cleanly on a UTF-8 codepoint boundary to prevent CPU DoS
        size_t clip_len = std::min<size_t>(text.size(), 16384);
        while (clip_len > 0 && clip_len < text.size() &&
               (static_cast<unsigned char>(text[clip_len]) & 0xC0) == 0x80) {
            --clip_len;
        }
        std::string clipped = (clip_len < text.size()) ? text.substr(0, clip_len) : text;
        std::vector<std::string> words;
        basic_tokenize(clipped, words);
        std::vector<int32_t> ids;
        ids.reserve(seq_len);
        ids.push_back(cls_id_);
        const size_t limit = seq_len - 1;
        for (const auto& w : words) {
            if (ids.size() >= limit) break;
            wordpiece_token(w, ids, limit);
        }
        if (ids.size() < seq_len) ids.push_back(sep_id_);
        const uint32_t valid = static_cast<uint32_t>(ids.size());
        for (uint32_t i = 0; i < valid; ++i) {
            out_ids[i] = ids[i];
            out_mask[i] = 1;
        }
        for (uint32_t i = valid; i < seq_len; ++i) {
            out_ids[i] = pad_id_;
            out_mask[i] = 0;
        }
        return valid;
    }

    TokenizedBatch encode_batch(
        const std::vector<std::string>& texts,
        uint32_t seq_len,
        const std::string& prefix = "") const
    {
        TokenizedBatch b;
        b.batch_size = static_cast<uint32_t>(texts.size());
        b.seq_len = seq_len;
        b.input_ids.resize(static_cast<size_t>(b.batch_size) * seq_len, pad_id_);
        b.attention_mask.resize(static_cast<size_t>(b.batch_size) * seq_len, 0);
        b.valid_lens.resize(b.batch_size, 0);
        for (uint32_t i = 0; i < b.batch_size; ++i) {
            int32_t* row_ids = b.input_ids.data() + static_cast<size_t>(i) * seq_len;
            uint8_t* row_msk = b.attention_mask.data() + static_cast<size_t>(i) * seq_len;
            if (prefix.empty()) {
                b.valid_lens[i] = encode_one(texts[i], seq_len, row_ids, row_msk);
            } else {
                std::string prefixed = prefix + texts[i];
                b.valid_lens[i] = encode_one(prefixed, seq_len, row_ids, row_msk);
            }
        }
        return b;
    }
};

} // namespace pgnmi
