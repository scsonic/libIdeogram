#pragma once

#include "cl_loader.h"
#include "cpu_dit_engine.h"
#include "id46_format.h"
#include "ring_streamer.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

// Native C++17 + OpenCL Layer-by-Layer Streaming DiT Engine for Ideogram 4.6 DMD2 2-step.
// Uses Adreno 4x4 register-tiled mad() W4A16 GEMM + d=256 FlashAttention-2 + 2-slot RingStreamer.
class ClDitEngine {
public:
    ClDitEngine() = default;
    ~ClDitEngine() { unload(); }
    ClDitEngine(const ClDitEngine&) = delete;
    ClDitEngine& operator=(const ClDitEngine&) = delete;

    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0 && program_ != nullptr; }
    const FileHeader& header() const { return hdr_; }
    std::string deviceName() const { return env_.device_name; }

    bool projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16);
    bool projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16);

    bool runStep(const uint16_t* cond_h_fp16, int l_cond,
                 const float* z_img_f32, int l_img,
                 float t_val,
                 const float* rope_cos, const float* rope_sin,
                 std::vector<float>& velocity_f32,
                 StepTimings* timings = nullptr,
                 std::function<void(int, int)> layer_cb = nullptr);

private:
    bool buildKernels();
    bool ensureWorkBuffers(int L);
    void releaseWorkBuffers();
    bool readGlobal(int gidx, void* dst, size_t nbytes);
    void computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu);

    bool runQ4Linear(cl_mem X, cl_mem layer_blob, uint64_t q_off, uint64_t sm_off, cl_mem Y, int M, int N, int K);
    bool runFp16Linear(cl_mem X, cl_mem w_blob, uint64_t w_off, cl_mem Y, int M, int N, int K,
                       int y_stride, int y_col_off, bool add_to_y);
    bool runLoRABranch(cl_mem X, cl_mem layer_blob, uint64_t la_off, uint64_t lb_off,
                       cl_mem Y, int M, int N, int K, int y_stride, int y_col_off);

    ClEnv env_;
    RingStreamer ring_;
    int fd_ = -1;
    FileHeader hdr_{};

    std::vector<float> embed_img_ind_, ref_lat_ind_;
    std::vector<uint16_t> input_proj_w_, ref_proj_w_, t_mlp_in_w_, t_mlp_out_w_, adaln_proj_w_, final_adaln_w_, final_lin_w_;
    std::vector<float> input_proj_b_, ref_proj_b_, t_mlp_in_b_, t_mlp_out_b_, adaln_proj_b_, final_adaln_b_, final_lin_b_;

    cl_program program_ = nullptr;
    cl_kernel k_gemm_q4_ = nullptr;
    cl_kernel k_gemm_fp16_ = nullptr;
    cl_kernel k_rms_ada_ = nullptr;
    cl_kernel k_rms_gate_add_ = nullptr;
    cl_kernel k_qk_rope_ = nullptr;
    cl_kernel k_flash_attn_ = nullptr;
    cl_kernel k_swiglu_ = nullptr;

    int max_L_ = 0;
    cl_mem buf_h_ = nullptr;
    cl_mem buf_xnorm_ = nullptr;
    cl_mem buf_qkv_ = nullptr;
    cl_mem buf_attn_ = nullptr;
    cl_mem buf_proj_ = nullptr;
    cl_mem buf_w13_ = nullptr;
    cl_mem buf_swiglu_ = nullptr;
    cl_mem buf_lora_ = nullptr;
    cl_mem buf_mod_ = nullptr;
    cl_mem buf_rope_cos_ = nullptr;
    cl_mem buf_rope_sin_ = nullptr;
};

}  // namespace id46
