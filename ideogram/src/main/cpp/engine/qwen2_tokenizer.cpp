#include "qwen2_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>

namespace id46 {

namespace {

static std::string utf8EncodeCodepoint(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

static bool parseJsonString(const std::string& src, size_t& pos, std::string& out) {
    if (pos >= src.size() || src[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (pos >= src.size()) return false;
        char e = src[pos++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (pos + 4 > src.size()) return false;
                uint32_t cp = 0;
                for (int i = 0; i < 4; ++i) {
                    char h = src[pos++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                    src[pos] == '\\' && src[pos + 1] == 'u') {
                    pos += 2;
                    uint32_t lo = 0;
                    for (int i = 0; i < 4; ++i) {
                        char h = src[pos++];
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                    }
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                }
                out += utf8EncodeCodepoint(cp);
                break;
            }
            default: out.push_back(e); break;
        }
    }
    return false;
}

static void skipWs(const std::string& src, size_t& pos) {
    while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) ++pos;
}

static bool parseJsonInt(const std::string& src, size_t& pos, int32_t& out) {
    skipWs(src, pos);
    bool neg = false;
    if (pos < src.size() && src[pos] == '-') { neg = true; ++pos; }
    if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') return false;
    int64_t v = 0;
    while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') {
        v = v * 10 + (src[pos++] - '0');
    }
    out = (int32_t)(neg ? -v : v);
    return true;
}

}  // namespace

void Qwen2Tokenizer::initByteEncoder() {
    bool is_direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (is_direct[b]) byte_to_unicode_[b] = utf8EncodeCodepoint((uint32_t)b);
        else byte_to_unicode_[b] = utf8EncodeCodepoint(extra++);
    }
}

bool Qwen2Tokenizer::load(const std::string& tokenizer_json_path) {
    initByteEncoder();
    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "[Qwen2Tokenizer] failed to open %s\n", tokenizer_json_path.c_str());
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    vocab_.clear();
    special_.clear();
    special_sorted_.clear();
    merges_.clear();

    // 1. Parse "added_tokens": [...] for special tokens like <|im_start|>, <|im_end|>
    size_t at_pos = src.find("\"added_tokens\"");
    if (at_pos != std::string::npos) {
        size_t arr = src.find('[', at_pos);
        if (arr != std::string::npos) {
            size_t p = arr + 1;
            int depth = 1;
            while (p < src.size() && depth > 0) {
                skipWs(src, p);
                if (src[p] == ']') { --depth; ++p; break; }
                if (src[p] == '{') {
                    size_t obj_end = p + 1;
                    int od = 1;
                    bool in_str = false;
                    while (obj_end < src.size() && od > 0) {
                        char ch = src[obj_end];
                        if (ch == '"' && src[obj_end - 1] != '\\') in_str = !in_str;
                        else if (!in_str) {
                            if (ch == '{') ++od;
                            else if (ch == '}') --od;
                        }
                        ++obj_end;
                    }
                    std::string obj = src.substr(p, obj_end - p);
                    size_t id_k = obj.find("\"id\"");
                    size_t ct_k = obj.find("\"content\"");
                    if (id_k != std::string::npos && ct_k != std::string::npos) {
                        size_t ip = obj.find(':', id_k) + 1;
                        int32_t id_val = -1;
                        parseJsonInt(obj, ip, id_val);
                        size_t cp = obj.find('"', obj.find(':', ct_k) + 1);
                        std::string content;
                        if (cp != std::string::npos && parseJsonString(obj, cp, content) && id_val >= 0) {
                            special_[content] = id_val;
                            vocab_[content] = id_val;
                        }
                    }
                    p = obj_end;
                } else {
                    ++p;
                }
            }
        }
    }
    for (const auto& kv : special_) special_sorted_.push_back(kv.first);
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    // 2. Parse "vocab": { "tok": id, ... } inside "model"
    size_t m_pos = src.find("\"model\"");
    if (m_pos == std::string::npos) m_pos = 0;
    size_t v_pos = src.find("\"vocab\"", m_pos);
    if (v_pos == std::string::npos) return false;
    size_t p = src.find('{', v_pos);
    if (p == std::string::npos) return false;
    ++p;
    vocab_.reserve(160000);
    while (p < src.size()) {
        skipWs(src, p);
        if (p >= src.size() || src[p] == '}') { ++p; break; }
        if (src[p] == ',') { ++p; continue; }
        std::string key;
        if (!parseJsonString(src, p, key)) break;
        skipWs(src, p);
        if (p < src.size() && src[p] == ':') ++p;
        int32_t id_val = 0;
        if (!parseJsonInt(src, p, id_val)) break;
        vocab_[std::move(key)] = id_val;
    }

    // 3. Parse "merges": [ "a b", ... ] or [ ["a", "b"], ... ]
    size_t mg_pos = src.find("\"merges\"", p);
    if (mg_pos != std::string::npos) {
        size_t mp = src.find('[', mg_pos);
        if (mp != std::string::npos) {
            ++mp;
            merges_.reserve(160000);
            int32_t rank = 0;
            while (mp < src.size()) {
                skipWs(src, mp);
                if (mp >= src.size() || src[mp] == ']') break;
                if (src[mp] == ',') { ++mp; continue; }
                if (src[mp] == '"') {
                    std::string pair;
                    if (!parseJsonString(src, mp, pair)) break;
                    merges_[std::move(pair)] = rank++;
                } else if (src[mp] == '[') {
                    ++mp;
                    skipWs(src, mp);
                    std::string a, b;
                    if (!parseJsonString(src, mp, a)) break;
                    skipWs(src, mp);
                    if (mp < src.size() && src[mp] == ',') ++mp;
                    skipWs(src, mp);
                    if (!parseJsonString(src, mp, b)) break;
                    skipWs(src, mp);
                    if (mp < src.size() && src[mp] == ']') ++mp;
                    merges_[a + " " + b] = rank++;
                } else {
                    ++mp;
                }
            }
        }
    }

    loaded_ = !vocab_.empty();
    return loaded_;
}

std::vector<int32_t> Qwen2Tokenizer::encodeBpeWord(const std::string& utf8_word) const {
    if (utf8_word.empty()) return {};
    std::vector<std::string> syms;
    syms.reserve(utf8_word.size());
    for (unsigned char b : utf8_word) syms.push_back(byte_to_unicode_[b]);

    while (syms.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merges_.find(syms[i] + " " + syms[i + 1]);
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == std::string::npos) break;
        std::string merged = syms[best_idx] + syms[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size(); ++i) {
            if (i + 1 < syms.size() && syms[i] == syms[best_idx] && syms[i + 1] == syms[best_idx + 1]) {
                next.push_back(merged);
                ++i;
            } else {
                next.push_back(syms[i]);
            }
        }
        syms.swap(next);
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    return ids;
}

std::vector<int32_t> Qwen2Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    const size_t n = text.size();

    auto emitNormal = [&](const std::string& seg) {
        // GPT-2 / Qwen2 pre-tokenization: split into words with leading space attached, numbers, punctuation, newlines
        size_t i = 0, m = seg.size();
        while (i < m) {
            size_t start = i;
            unsigned char c = (unsigned char)seg[i];
            if (c == '\n' || c == '\r') {
                while (i < m && (seg[i] == '\n' || seg[i] == '\r')) ++i;
            } else if (c == ' ' && i + 1 < m && seg[i + 1] != ' ' && seg[i + 1] != '\n' && seg[i + 1] != '\r') {
                ++i;
                unsigned char nc = (unsigned char)seg[i];
                if ((nc >= 'a' && nc <= 'z') || (nc >= 'A' && nc <= 'Z') || nc >= 0x80) {
                    while (i < m) {
                        unsigned char ch = (unsigned char)seg[i];
                        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch >= 0x80) ++i;
                        else break;
                    }
                } else if (nc >= '0' && nc <= '9') {
                    ++i;  // Qwen2 splits digits individually
                } else {
                    while (i < m && seg[i] != ' ' && seg[i] != '\n' && seg[i] != '\r' &&
                           !((seg[i] >= 'a' && seg[i] <= 'z') || (seg[i] >= 'A' && seg[i] <= 'Z') ||
                             (seg[i] >= '0' && seg[i] <= '9') || (unsigned char)seg[i] >= 0x80)) ++i;
                }
            } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80) {
                while (i < m) {
                    unsigned char ch = (unsigned char)seg[i];
                    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch >= 0x80) ++i;
                    else break;
                }
            } else if (c >= '0' && c <= '9') {
                ++i;
            } else if (c == ' ') {
                while (i < m && seg[i] == ' ') ++i;
            } else {
                while (i < m && seg[i] != ' ' && seg[i] != '\n' && seg[i] != '\r' &&
                       !((seg[i] >= 'a' && seg[i] <= 'z') || (seg[i] >= 'A' && seg[i] <= 'Z') ||
                         (seg[i] >= '0' && seg[i] <= '9') || (unsigned char)seg[i] >= 0x80)) ++i;
            }
            auto wids = encodeBpeWord(seg.substr(start, i - start));
            ids.insert(ids.end(), wids.begin(), wids.end());
        }
    };

    while (pos < n) {
        size_t next_sp = std::string::npos;
        std::string matched;
        for (const auto& sp : special_sorted_) {
            size_t f = text.find(sp, pos);
            if (f != std::string::npos && (next_sp == std::string::npos || f < next_sp)) {
                next_sp = f;
                matched = sp;
            }
        }
        if (next_sp == std::string::npos) {
            emitNormal(text.substr(pos));
            break;
        }
        if (next_sp > pos) emitNormal(text.substr(pos, next_sp - pos));
        ids.push_back(special_.at(matched));
        pos = next_sp + matched.size();
    }
    return ids;
}

}  // namespace id46
