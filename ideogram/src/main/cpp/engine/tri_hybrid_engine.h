#pragma once

#include "cl_loader.h"
#include "cpu_dit_engine.h"
#include "id46_format.h"
#include "id46_math.h"
#include "qnn_htp_engine.h"

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace id46 {

enum class HybridShapeId : int {
    Qkv = 0,
    OutProj = 1,
    W13 = 2,
    W2 = 3,
    Count = 4
};

struct TriSplit {
    int m_npu = 0;       // Rows for Qualcomm Hexagon NPU (256-aligned, or 0 if no NPU)
    int m_gpu = 0;       // Rows for GPU (OpenCL W4A16 or Vulkan, 4-aligned)
    int m_cpu = 0;       // Rows for ARM64 NEON CPU (remainder)
    int cpu_threads = 1; // Worker threads reserving >=10% CPU headroom for NPU/GPU dispatch
};

// Dynamic Tri-Engine Heterogeneous GEMM Scheduler (modeled after Android-Pi-H3):
// - Maintains per-shape dynamic ratios (r_npu, r_gpu, r_cpu) updated via EMA from real concurrent timings
// - Reserves 10% CPU headroom for FastRPC/OpenCL dispatch & OS
// - Automatically forces r_npu = 0 when Qualcomm NPU is absent (graceful GPU+CPU degradation)
class TriGemmScheduler {
public:
    TriGemmScheduler();

    void setCapabilities(bool has_npu, bool has_gpu, int total_cpu_threads);
    void setCpuHeadroom(float frac);

    bool hasNpu() const noexcept { return has_npu_; }
    bool hasGpu() const noexcept { return has_gpu_; }

    TriSplit plan(HybridShapeId shape, int M) const;
    void recordTiming(HybridShapeId shape, const TriSplit& split,
                      double npu_ms, double gpu_ms, double cpu_ms);
    std::string summary() const;

private:
    struct ShapeState {
        float r_npu = 0.0f;
        float r_gpu = 0.80f;
        float r_cpu = 0.20f;
        int samples = 0;
    };

    mutable std::mutex mu_;
    bool has_npu_ = false;
    bool has_gpu_ = false;
    int total_cpu_threads_ = 8;
    float cpu_headroom_ = 0.10f;
    std::array<ShapeState, static_cast<int>(HybridShapeId::Count)> states_;
};

// 3-Way Heterogeneous Streaming DiT Engine (Qualcomm Hexagon NPU + Adreno/Mali GPU + ARM64 NEON CPU).
// Dynamically probes hardware at load time:
// - If Qualcomm QNN HTP NPU is present: runs NPU + GPU + CPU concurrently per linear layer
// - If NPU is absent: NEVER touches QNN/NPU; runs GPU + CPU concurrently
// - Attention runs on OpenCL GPU (4-Query subgroup-tiled FlashAttention-2) when available
class TriHybridDitEngine {
public:
    TriHybridDitEngine() = default;
    ~TriHybridDitEngine() { unload(); }
    TriHybridDitEngine(const TriHybridDitEngine&) = delete;
    TriHybridDitEngine& operator=(const TriHybridDitEngine&) = delete;

    void setQnnLibDir(const std::string& dir) { qnn_lib_dir_ = dir; }
    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return loaded_; }
    std::string activeBackendName() const { return active_name_; }
    bool hasNpu() const { return has_npu_; }
    bool hasGpu() const { return has_cl_; }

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
    bool initOpenCl(bool verbose);
    void destroyOpenCl();
    bool ensureClGemmBuffers(int M, int N, int K);
    bool runClQ4GemmSlice(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                         uint16_t* Y_fp16, int M, int N, int K);
    bool runClAttention(uint16_t* qkv, const float* norm_q, const float* norm_k,
                        const float* rope_cos, const float* rope_sin,
                        uint16_t* attn_out, int L, int H);
    bool runHybridQ4Linear(HybridShapeId shape,
                           const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                           uint16_t* Y_fp16, int M, int N, int K);

    std::string qnn_lib_dir_;
    std::string active_name_ = "none";
    bool loaded_ = false;
    bool has_npu_ = false;
    bool has_cl_ = false;

    int fd_ = -1;
    FileHeader hdr_{};

    TriGemmScheduler sched_;
    QnnDitEngine npu_eng_;   // Used strictly for NPU HMX GEMM when has_npu_ == true
    CpuDitEngine cpu_eng_;   // Used for global projections & CPU slice

    // OpenCL context for concurrent GPU GEMM slice + FlashAttention-2
    ClEnv cl_;
    cl_program cl_prog_ = nullptr;
    cl_kernel k_gemm_q4_ = nullptr;
    cl_kernel k_qk_rope_ = nullptr;
    cl_kernel k_flash_attn_ = nullptr;
    cl_mem b_x_ = nullptr, b_q_ = nullptr, b_s_ = nullptr, b_y_ = nullptr;
    size_t cap_x_ = 0, cap_q_ = 0, cap_s_ = 0, cap_y_ = 0;
};

}  // namespace id46
