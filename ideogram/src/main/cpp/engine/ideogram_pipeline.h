#pragma once

#include "cl_dit_engine.h"
#include "cpu_dit_engine.h"
#include "flux2_vae.h"
#include "qnn_htp_engine.h"
#include "tri_hybrid_engine.h"
#include "qwen2_tokenizer.h"
#include "qwen3vl_te.h"
#include "vk_dit_engine.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

struct GenerateParams {
    std::string prompt;
    int width = 512;
    int height = 512;
    int steps = 2;              // DMD2 2-step default
    int64_t seed = 42;
    ComputeBackend backend = ComputeBackend::AUTO;
    bool vulkan_w4a8 = true;    // Use Vulkan 1.3 OpSDot (dp4a) W4A8 when supported
    // Optional reference image for Image-to-Image editing (RGB u8, W/H multiples of 32)
    const uint8_t* ref_rgb = nullptr;
    int ref_width = 0;
    int ref_height = 0;
};

struct GenerateResult {
    bool ok = false;
    std::string error;
    std::string backend_used;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    double te_ms = 0.0;
    double dit_ms = 0.0;
    double vae_ms = 0.0;
    double total_ms = 0.0;
    double peak_rss_mb = 0.0;
};

enum class TextEncoderMode : int {
    AUTO  = 0,  // Prefer 4B + 13-tap projector if present (low RAM), else 8B
    TE_4B = 1,  // Qwen3-VL-4B + proj_4b_to_8b_13tap.bin (~2.3 GB, low RAM)
    TE_8B = 2,  // Qwen3-VL-8B native (~4.4 GB, highest fidelity)
};

// End-to-end Ideogram 4.6 DMD2 2-step Pipeline (T2I & I2I) supporting CPU, OpenCL, Vulkan, and Qualcomm NPU (QNN HTP).
class IdeogramPipeline {
public:
    IdeogramPipeline() = default;
    ~IdeogramPipeline() { unload(); }

    void setQnnLibDir(const std::string& dir) { qnn_lib_dir_ = dir; }
    bool load(const std::string& model_dir,
              ComputeBackend backend = ComputeBackend::AUTO,
              bool verbose = true,
              TextEncoderMode te_mode = TextEncoderMode::AUTO);
    void unload();
    bool isLoaded() const { return loaded_; }
    std::string activeBackendName() const { return active_backend_name_; }
    std::string activeTextEncoderName() const { return active_te_name_; }

    GenerateResult generate(const GenerateParams& params,
                            std::function<void(int pct, const std::string& stage)> progress_cb = nullptr);

    static bool writePngRgb(const std::string& path, const uint8_t* rgb, int width, int height);

private:
    std::string model_dir_;
    std::string qnn_lib_dir_;
    ComputeBackend active_backend_ = ComputeBackend::CPU;
    std::string active_backend_name_ = "none";
    std::string active_te_name_ = "none";
    bool loaded_ = false;

    Qwen2Tokenizer tokenizer_;
    Qwen3VlTextEncoder text_enc_;
    Flux2Vae vae_;

    CpuDitEngine cpu_dit_;
    ClDitEngine cl_dit_;
    VkDitEngine vk_dit_;
    QnnDitEngine qnn_dit_;
    TriHybridDitEngine hybrid_dit_;
};

}  // namespace id46
