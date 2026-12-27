#pragma once

#include "cl_dit_engine.h"
#include "cpu_dit_engine.h"
#include "vk_dit_engine.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace id46 {

enum class ComputeBackend : int {
    AUTO    = 0,
    CPU     = 1,
    OPENCL  = 2,
    VULKAN  = 3,
    QNN_NPU = 4,
    HYBRID  = 5,
};

struct DeviceEnvInfo {
    bool is_qualcomm = false;
    bool has_cdsp_dev = false;
    bool has_qnn_htp = false;
    bool has_opencl = false;
    bool has_vulkan = false;
    bool has_vulkan_sdot = false;
    std::string soc_manufacturer;
    std::string soc_model;
    std::string platform;
    std::string opencl_device;
    std::string vulkan_device;
    std::string qnn_status;
    ComputeBackend recommended = ComputeBackend::CPU;
    std::string summary;
};

DeviceEnvInfo detectDeviceEnvironment(const std::string& qnnLibDir = "");

// Runs a W4A16 MatMul micro-benchmark on Qualcomm Hexagon HTP (NPU) via QAIRT QNN API.
bool benchmarkGemmQnnHtpW4A16(const std::string& qnnLibDir,
                              const std::vector<uint16_t>& hX,
                              const std::vector<uint8_t>& hWq,
                              const std::vector<uint16_t>& hWsm,
                              int M, int N, int K,
                              int warmup, int iters,
                              double& out_ms, double& out_gflops,
                              std::vector<uint16_t>& out_Y,
                              std::string& out_info);

// Qualcomm Hexagon HTP (QNN NPU) Streaming DiT Engine.
// Compiles reusable HMX tiled FP16 MatMul graphs ONCE at load time and executes
// all 34 DiT layers' QKV/O/W13/W2 projections on Hexagon HTP via fast LUT Q4 unpack.
// Automatically falls back to OpenCL -> Vulkan -> CPU if QNN HTP is unavailable.
class QnnDitEngine {
public:
    QnnDitEngine() = default;
    ~QnnDitEngine() { unload(); }
    QnnDitEngine(const QnnDitEngine&) = delete;
    QnnDitEngine& operator=(const QnnDitEngine&) = delete;

    void setQnnLibDir(const std::string& dir) { qnn_lib_dir_ = dir; }
    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return loaded_; }
    const FileHeader& header() const;
    std::string activeBackendName() const { return active_name_; }
    bool isUsingHardwareNpu() const { return npu_ready_; }
    bool runNpuQ4Gemm(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                      uint16_t* Y_fp16, int M, int N, int K) {
        return gemmQ4ViaNpu(X_fp16, Wq, Wsm, Y_fp16, M, N, K);
    }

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
    bool initQnnHmx(bool verbose);
    void destroyQnnHmx();
    bool runHmxTileMatmul(const uint16_t* X_tile, const uint16_t* W_tile, uint16_t* Y_tile,
                          int tile_m, int tile_n, int K);
    bool gemmQ4ViaNpu(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                      uint16_t* Y_fp16, int M, int N, int K);

    std::string qnn_lib_dir_;
    std::string active_name_ = "none";
    bool loaded_ = false;
    bool npu_ready_ = false;
    ComputeBackend fallback_ = ComputeBackend::CPU;

    // QNN HTP runtime handles (opaque void* to keep header clean of QNN SDK headers)
    void* qnn_lib_ = nullptr;
    const void* qnn_api_ = nullptr;
    void* qnn_backend_ = nullptr;
    void* qnn_device_ = nullptr;
    void* qnn_ctx_ = nullptr;
    void* qnn_graph_4608_ = nullptr;   // TileM=256 x TileN=512 x K=4608
    void* qnn_graph_12288_ = nullptr;  // TileM=256 x TileN=512 x K=12288
    uint32_t g4608_id_x_ = 0, g4608_id_w_ = 0, g4608_id_y_ = 0;
    uint32_t g12288_id_x_ = 0, g12288_id_w_ = 0, g12288_id_y_ = 0;

    int fd_ = -1;
    FileHeader hdr_{};
    CpuDitEngine cpu_eng_;
    ClDitEngine cl_eng_;
    VkDitEngine vk_eng_;
};

}  // namespace id46
