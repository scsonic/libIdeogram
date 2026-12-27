#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace id46 {

// Self-contained Qwen2 / Qwen3-VL byte-level BPE tokenizer reading HuggingFace tokenizer.json.
class Qwen2Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path);
    std::vector<int32_t> encode(const std::string& text) const;
    bool isLoaded() const { return loaded_; }

private:
    bool loaded_ = false;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, int32_t> special_;
    std::vector<std::string> special_sorted_;
    std::unordered_map<std::string, int32_t> merges_;
    std::string byte_to_unicode_[256];

    void initByteEncoder();
    std::vector<int32_t> encodeBpeWord(const std::string& utf8_word) const;
};

}  // namespace id46
