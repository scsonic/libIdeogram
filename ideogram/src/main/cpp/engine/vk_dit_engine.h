#pragma once

#include "cpu_dit_engine.h"
#include "id46_format.h"
#include "vk_loader.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

// Native C++17 + Vulkan Compute Layer-by-Layer Streaming DiT Engine for Ideogram 4.6 DMD2 2-step.
// Supports both Vulkan 1.1+ W4A16 shared-mem GEMM and Vulkan 1.3 OpSDot (dp4a) W4A8 GEMM.
class VkDitEngine {
public:
    VkDitEngine() = default;
    ~VkDitEngine() { unload(); }
    VkDitEngine(const VkDitEngine&) = delete;
    VkDitEngine& operator=(const VkDitEngine&) = delete;

    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0 && p_gemm_q4_.pipeline != VK_NULL_HANDLE; }
    const FileHeader& header() const { return hdr_; }
    std::string deviceName() const { return env_.device_name; }
    bool usingW4A8() const { return use_w4a8_; }
    void setUseW4A8(bool enable) { use_w4a8_ = enable && env_.has_int_dot_product && p_gemm_w4a8_.pipeline != VK_NULL_HANDLE; }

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
    bool readGlobal(int gidx, void* dst, size_t nbytes);
    bool buildPipelines();
    bool ensureWorkBuffers(int L);
    void releaseWorkBuffers();
    void computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu);

    void cmdQ4Linear(VkBufferObj& X, VkBufferObj& lbuf, uint64_t q_off, uint64_t sm_off, VkBufferObj& Y, int M, int N, int K);
    void cmdFp16Linear(VkBufferObj& X, VkBufferObj& wbuf, uint64_t w_off, VkBufferObj& Y, int M, int N, int K,
                       int y_stride, int y_col_off, bool add_to_y);
    void cmdLoRABranch(VkBufferObj& X, VkBufferObj& lbuf, uint64_t la_off, uint64_t lb_off,
                       VkBufferObj& Y, int M, int N, int K, int y_stride, int y_col_off);

    VkEnv env_;
    int fd_ = -1;
    FileHeader hdr_{};
    bool use_w4a8_ = false;

    std::vector<float> embed_img_ind_, ref_lat_ind_;
    std::vector<uint16_t> input_proj_w_, ref_proj_w_, t_mlp_in_w_, t_mlp_out_w_, adaln_proj_w_, final_adaln_w_, final_lin_w_;
    std::vector<float> input_proj_b_, ref_proj_b_, t_mlp_in_b_, t_mlp_out_b_, adaln_proj_b_, final_adaln_b_, final_lin_b_;

    VkPipe p_gemm_q4_, p_quant_x_, p_gemm_w4a8_, p_gemm_fp16_;
    VkPipe p_rms_ada_, p_rms_gate_, p_qk_rope_, p_flash_attn_, p_swiglu_;

    VkBufferObj buf_layer_dev_, buf_layer_stage_;
    int max_L_ = 0;
    VkBufferObj buf_h_, buf_xnorm_, buf_qkv_, buf_attn_, buf_proj_, buf_w13_, buf_swiglu_, buf_lora_;
    VkBufferObj buf_xq_, buf_xmeta_, buf_mod_, buf_rope_cos_, buf_rope_sin_, buf_stage_;
};

}  // namespace id46
