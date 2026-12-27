#pragma once

#include "qwen3vl_format.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

// Layer-by-layer streaming Qwen3-VL-8B Text-Only Encoder (Q4 ASFT, ~130 MiB peak RAM).
// Extracts the exact 13 intermediate hidden-state taps {0,3,6,9,12,15,18,21,24,27,30,33,35}
// and interleaves them channel-major into [L, 53248] fp32 for Ideogram 4.6 llm_cond_proj.
class Qwen3VlTextEncoder {
public:
    Qwen3VlTextEncoder() = default;
    ~Qwen3VlTextEncoder() { unload(); }
    Qwen3VlTextEncoder(const Qwen3VlTextEncoder&) = delete;
    Qwen3VlTextEncoder& operator=(const Qwen3VlTextEncoder&) = delete;

    bool load(const std::string& asft_path, bool verbose = true);
    bool loadProjector4bTo8b(const std::string& proj_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0; }
    uint32_t hiddenDim() const { return hdr_.dim; }
    bool hasProjector() const { return proj_fd_ >= 0; }

    bool encodeTaps(const std::vector<int32_t>& token_ids,
                    std::vector<float>& out_interleaved_f32,
                    std::function<void(int, int)> layer_cb = nullptr);

private:
    int fd_ = -1;
    TeFileHeader hdr_{};
    int proj_fd_ = -1;
    Proj4bHeader proj_hdr_{};
};

}  // namespace id46
