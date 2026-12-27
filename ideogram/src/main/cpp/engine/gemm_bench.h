#pragma once

#include <string>

namespace id46 {

// Runs an on-device GEMM micro-benchmark (M=256, N=4608, K=4608, W4A16 & W4A8)
// across CPU NEON, OpenCL, Vulkan W4A16, Vulkan 1.3 W4A8 OpSDot, and Qualcomm NPU (QNN HTP).
std::string runBackendGemmBenchmark(const std::string& qnnLibDir = "", int M = 256, int N = 4608, int K = 4608);

}  // namespace id46
