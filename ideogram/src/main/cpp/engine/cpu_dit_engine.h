#pragma once

#include "id46_format.h"
#include "id46_math.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

struct StepTimings {
    double total_ms = 0.0;
    double io_ms = 0.0;
    double compute_ms = 0.0;
    double peak_rss_mb = 0.0;
    double cur_rss_mb = 0.0;
};

// ARM64 NEON FP16 multi-threaded CPU Streaming DiT Engine for Ideogram 4.6 DMD2 2-step.
class CpuDitEngine {
public:
    CpuDitEngine() = default;
    ~CpuDitEngine() { unload(); }
    CpuDitEngine(const CpuDitEngine&) = delete;
    CpuDitEngine& operator=(const CpuDitEngine&) = delete;

    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0; }
    const FileHeader& header() const { return hdr_; }

    // Project 13-layer tapped Qwen3-VL features [l_text, 53248] fp32 -> cond_text [l_text, 4608] fp16
    bool projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16);

    // Project reference image 4x4 patchified latents [l_ref, 512] fp32 -> cond_ref [l_ref, 4608] fp16
    bool projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16);

    // Single DiT denoising step at timestep t_val over [cond_h | img_z] -> velocity [l_img, 128] fp32
    bool runStep(const uint16_t* cond_h_fp16, int l_cond,
                 const float* z_img_f32, int l_img,
                 float t_val,
                 const float* rope_cos, const float* rope_sin,
                 std::vector<float>& velocity_f32,
                 StepTimings* timings = nullptr,
                 std::function<void(int, int)> layer_cb = nullptr);

    // Static multi-threaded NEON W4A16 GEMM helper (also used by Qwen3-VL TE and benchmark)
    static void gemmQ4W4A16(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                            uint16_t* Y_fp16, int M, int N, int K, int threads = 0);
    static void gemmQ4W4A16F32(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                               const float* bias_f32, float* Y_f32, int M, int N, int K, int threads = 0);
    static void gemmFp16(const uint16_t* X, const uint16_t* W, const float* bias_f32,
                         uint16_t* Y, int M, int N, int K, int y_stride, int y_col_off, bool add_to_y, int threads = 0);

private:
    bool readGlobal(int gidx, void* dst, size_t nbytes);
    void computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu);

    int fd_ = -1;
    FileHeader hdr_{};
    std::vector<float> embed_img_ind_;
    std::vector<float> ref_lat_ind_;
    std::vector<uint16_t> input_proj_w_;
    std::vector<float> input_proj_b_;
    std::vector<uint16_t> ref_proj_w_;
    std::vector<float> ref_proj_b_;
    std::vector<uint16_t> t_mlp_in_w_;
    std::vector<float> t_mlp_in_b_;
    std::vector<uint16_t> t_mlp_out_w_;
    std::vector<float> t_mlp_out_b_;
    std::vector<uint16_t> adaln_proj_w_;
    std::vector<float> adaln_proj_b_;
    std::vector<uint16_t> final_adaln_w_;
    std::vector<float> final_adaln_b_;
    std::vector<uint16_t> final_lin_w_;
    std::vector<float> final_lin_b_;
};

}  // namespace id46
