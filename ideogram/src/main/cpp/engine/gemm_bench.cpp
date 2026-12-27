#include "gemm_bench.h"
#include "cl_loader.h"
#include "cpu_dit_engine.h"
#include "id46_math.h"
#include "kernels_cl.h"
#include "qnn_htp_engine.h"
#include "vk_loader.h"
#include "vk_shaders_spv.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <random>
#include <sstream>
#include <vector>

namespace id46 {

namespace {

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double cosineSim(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = fp16ToF32(a[i]), y = fp16ToF32(b[i]);
        dot += x * y; na += x * x; nb += y * y;
    }
    return (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static size_t roundUp(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

}  // namespace

std::string runBackendGemmBenchmark(const std::string& qnnLibDir, int M, int N, int K) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);

    auto env = detectDeviceEnvironment(qnnLibDir);
    out << "=== Ideogram 4.6 Backend GEMM Benchmark (" << M << "x" << N << "x" << K << ", Q4) ===\n";
    out << env.summary << "\n\n";

    const int nblocks = K / 32;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> hX((size_t)M * K);
    for (auto& v : hX) v = f32ToFp16(dist(rng));

    std::vector<uint8_t> hWq((size_t)nblocks * N * 16);
    std::vector<uint16_t> hWsm((size_t)nblocks * N * 2);
    for (size_t i = 0; i < hWq.size(); ++i) hWq[i] = (uint8_t)(rng() & 0xFF);
    for (size_t i = 0; i < (size_t)nblocks * N; ++i) {
        hWsm[2 * i + 0] = f32ToFp16(0.02f);
        hWsm[2 * i + 1] = f32ToFp16(0.15f);
    }

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    double best_gf = 0.0;
    int best_backend_id = (int)ComputeBackend::CPU;
    std::string best_label = "CPU (NEON)";
    double gf_cpu = 0.0, gf_cl = 0.0, gf_vk = 0.0, gf_npu = 0.0;

    // 1. CPU NEON W4A16 (reference)
    std::vector<uint16_t> yCpu((size_t)M * N);
    {
        CpuDitEngine::gemmQ4W4A16(hX.data(), hWq.data(), hWsm.data(), yCpu.data(), M, N, K);
        double t0 = nowMs();
        CpuDitEngine::gemmQ4W4A16(hX.data(), hWq.data(), hWsm.data(), yCpu.data(), M, N, K);
        double ms = nowMs() - t0;
        gf_cpu = flops / (ms * 1e6);
        best_gf = gf_cpu;
        out << "[CPU NEON W4A16]       " << ms << " ms | " << gf_cpu << " GFLOPS | cos=1.00000\n";
    }

    // 2. OpenCL W4A16
    if (env.has_opencl) {
        ClEnv cl;
        if (cl.init(false)) {
            const char* src = kOpenCLSource;
            size_t len = std::strlen(src);
            cl_int err = 0;
            cl_program prog = cl.api.clCreateProgramWithSource(cl.context, 1, &src, &len, &err);
            if (prog && cl.api.clBuildProgram(prog, 1, &cl.device, "-cl-fast-relaxed-math", nullptr, nullptr) == CL_SUCCESS) {
                cl_kernel k = cl.api.clCreateKernel(prog, "gemm_q4_w4a16", &err);
                cl_mem bX = cl.api.clCreateBuffer(cl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hX.size() * 2, hX.data(), &err);
                cl_mem bQ = cl.api.clCreateBuffer(cl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hWq.size(), hWq.data(), &err);
                cl_mem bS = cl.api.clCreateBuffer(cl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, hWsm.size() * 2, hWsm.data(), &err);
                cl_mem bY = cl.api.clCreateBuffer(cl.context, CL_MEM_WRITE_ONLY, (size_t)M * N * 2, nullptr, &err);
                uint32_t zero = 0;
                cl.api.clSetKernelArg(k, 0, sizeof(cl_mem), &bX);
                cl.api.clSetKernelArg(k, 1, sizeof(cl_mem), &bQ);
                cl.api.clSetKernelArg(k, 2, sizeof(uint32_t), &zero);
                cl.api.clSetKernelArg(k, 3, sizeof(cl_mem), &bS);
                cl.api.clSetKernelArg(k, 4, sizeof(uint32_t), &zero);
                cl.api.clSetKernelArg(k, 5, sizeof(cl_mem), &bY);
                cl.api.clSetKernelArg(k, 6, sizeof(int), &M);
                cl.api.clSetKernelArg(k, 7, sizeof(int), &N);
                cl.api.clSetKernelArg(k, 8, sizeof(int), &K);
                size_t g[2] = { roundUp((size_t)((N + 3) / 4), 16), roundUp((size_t)((M + 3) / 4), 4) };
                size_t l[2] = { 16, 4 };
                cl.api.clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr);
                cl.api.clFinish(cl.queue);
                double t0 = nowMs();
                for (int it = 0; it < 3; ++it)
                    cl.api.clEnqueueNDRangeKernel(cl.queue, k, 2, nullptr, g, l, 0, nullptr, nullptr);
                cl.api.clFinish(cl.queue);
                double ms = (nowMs() - t0) / 3.0;
                std::vector<uint16_t> yCl((size_t)M * N);
                cl.api.clEnqueueReadBuffer(cl.queue, bY, CL_TRUE, 0, yCl.size() * 2, yCl.data(), 0, nullptr, nullptr);
                gf_cl = flops / (ms * 1e6);
                if (gf_cl > best_gf) { best_gf = gf_cl; best_backend_id = (int)ComputeBackend::OPENCL; best_label = "OpenCL GPU"; }
                out << "[OpenCL W4A16]         " << ms << " ms | " << gf_cl
                    << " GFLOPS | cos=" << std::setprecision(5) << cosineSim(yCpu, yCl) << std::setprecision(2) << "\n";
                cl.api.clReleaseMemObject(bX); cl.api.clReleaseMemObject(bQ);
                cl.api.clReleaseMemObject(bS); cl.api.clReleaseMemObject(bY);
                cl.api.clReleaseKernel(k);
            }
            if (prog) cl.api.clReleaseProgram(prog);
            cl.destroy();
        }
    } else {
        out << "[OpenCL W4A16]         Unavailable\n";
    }

    // 3. Vulkan W4A16 & Vulkan 1.3 W4A8 OpSDot
    if (env.has_vulkan) {
        VkEnv vk;
        if (vk.init(false)) {
            VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            VkBufferObj bX, bQ, bS, bY, bXq, bXm;
            vk.createBuffer(hX.size() * 2, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bX);
            vk.createBuffer(hWq.size(), su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bQ);
            vk.createBuffer(hWsm.size() * 2, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bS);
            vk.createBuffer((size_t)M * N * 2, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bY);
            vk.uploadBuffer(bX, hX.data(), hX.size() * 2);
            vk.uploadBuffer(bQ, hWq.data(), hWq.size());
            vk.uploadBuffer(bS, hWsm.data(), hWsm.size() * 2);

            VkPipe p4;
            if (vk.createPipe(kSpv_gemm_q4_w4a16, sizeof(kSpv_gemm_q4_w4a16), 4, 20, p4)) {
                struct PC { uint32_t q; uint32_t s; int M; int N; int K; } pc = {0, 0, M, N, K};
                VkBuffer bs[4] = {bX.buffer, bQ.buffer, bS.buffer, bY.buffer};
                VkDeviceSize sz[4] = {bX.size, bQ.size, bS.size, bY.size};
                auto runOnce = [&]() {
                    vk.api.vkResetDescriptorPool(vk.device, vk.desc_pool, 0);
                    vk.beginCmd();
                    VkDescriptorSet ds = vk.bindBuffers(p4, bs, sz);
                    vk.api.vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p4.pipeline);
                    vk.api.vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p4.layout, 0, 1, &ds, 0, nullptr);
                    vk.api.vkCmdPushConstants(vk.cmd, p4.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vk.api.vkCmdDispatch(vk.cmd, (uint32_t)((N + 31) / 32), (uint32_t)((M + 1) / 2), 1);
                    vk.submitAndWait();
                };
                runOnce();
                double t0 = nowMs();
                for (int it = 0; it < 3; ++it) runOnce();
                double ms = (nowMs() - t0) / 3.0;
                std::vector<uint16_t> yVk((size_t)M * N);
                vk.downloadBuffer(bY, yVk.data(), yVk.size() * 2);
                double gf_vk16 = flops / (ms * 1e6);
                if (gf_vk16 > gf_vk) gf_vk = gf_vk16;
                if (gf_vk16 > best_gf) { best_gf = gf_vk16; best_backend_id = (int)ComputeBackend::VULKAN; best_label = "Vulkan W4A16"; }
                out << "[Vulkan W4A16]         " << ms << " ms | " << gf_vk16
                    << " GFLOPS | cos=" << std::setprecision(5) << cosineSim(yCpu, yVk) << std::setprecision(2) << "\n";
                vk.destroyPipe(p4);
            }

            if (vk.has_int_dot_product) {
                vk.createBuffer((size_t)M * K, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bXq);
                vk.createBuffer((size_t)M * nblocks * 8, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bXm);
                VkPipe pq, p8;
                if (vk.createPipe(kSpv_quant_x_i8_blk32, sizeof(kSpv_quant_x_i8_blk32), 3, 8, pq) &&
                    vk.createPipe(kSpv_gemm_q4_w4a8_sdot, sizeof(kSpv_gemm_q4_w4a8_sdot), 5, 20, p8)) {
                    struct QPC { int M; int K; } qpc = {M, K};
                    struct PC { uint32_t q; uint32_t s; int M; int N; int K; } pc = {0, 0, M, N, K};
                    VkBuffer qb[3] = {bX.buffer, bXq.buffer, bXm.buffer};
                    VkDeviceSize qs[3] = {bX.size, bXq.size, bXm.size};
                    VkBuffer gb[5] = {bXq.buffer, bXm.buffer, bQ.buffer, bS.buffer, bY.buffer};
                    VkDeviceSize gs[5] = {bXq.size, bXm.size, bQ.size, bS.size, bY.size};
                    auto runOnce = [&]() {
                        vk.api.vkResetDescriptorPool(vk.device, vk.desc_pool, 0);
                        vk.beginCmd();
                        VkDescriptorSet qds = vk.bindBuffers(pq, qb, qs);
                        vk.api.vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pq.pipeline);
                        vk.api.vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pq.layout, 0, 1, &qds, 0, nullptr);
                        vk.api.vkCmdPushConstants(vk.cmd, pq.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
                        vk.api.vkCmdDispatch(vk.cmd, (uint32_t)nblocks, (uint32_t)M, 1);
                        vk.barrierCompute();
                        VkDescriptorSet gds = vk.bindBuffers(p8, gb, gs);
                        vk.api.vkCmdBindPipeline(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p8.pipeline);
                        vk.api.vkCmdBindDescriptorSets(vk.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p8.layout, 0, 1, &gds, 0, nullptr);
                        vk.api.vkCmdPushConstants(vk.cmd, p8.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                        vk.api.vkCmdDispatch(vk.cmd, (uint32_t)((N + 31) / 32), (uint32_t)((M + 1) / 2), 1);
                        vk.submitAndWait();
                    };
                    runOnce();
                    double t0 = nowMs();
                    for (int it = 0; it < 3; ++it) runOnce();
                    double ms = (nowMs() - t0) / 3.0;
                    std::vector<uint16_t> y8((size_t)M * N);
                    vk.downloadBuffer(bY, y8.data(), y8.size() * 2);
                    double gf_vk8 = flops / (ms * 1e6);
                    if (gf_vk8 > gf_vk) gf_vk = gf_vk8;
                    if (gf_vk8 > best_gf) { best_gf = gf_vk8; best_backend_id = (int)ComputeBackend::VULKAN; best_label = "Vulkan 1.3 W4A8"; }
                    out << "[Vulkan 1.3 W4A8 dp4a] " << ms << " ms | " << gf_vk8
                        << " GFLOPS | cos=" << std::setprecision(5) << cosineSim(yCpu, y8) << std::setprecision(2) << "\n";
                    vk.destroyPipe(pq); vk.destroyPipe(p8);
                }
                vk.destroyBuffer(bXq); vk.destroyBuffer(bXm);
            }
            vk.destroyBuffer(bX); vk.destroyBuffer(bQ); vk.destroyBuffer(bS); vk.destroyBuffer(bY);
            vk.destroy();
        }
    } else {
        out << "[Vulkan]               Unavailable\n";
    }

    // 4. Qualcomm NPU (QNN HTP W4A16) — dynamically skipped when NPU is absent
    if (env.has_qnn_htp) {
        double qms = 0, qgf = 0;
        std::vector<uint16_t> yQnn;
        std::string qinfo;
        if (benchmarkGemmQnnHtpW4A16(qnnLibDir, hX, hWq, hWsm, M, N, K, 1, 3, qms, qgf, yQnn, qinfo)) {
            gf_npu = qgf;
            out << "[Qualcomm NPU QNN HTP] " << qms << " ms | " << qgf
                << " GFLOPS | cos=" << std::setprecision(5) << cosineSim(yCpu, yQnn) << std::setprecision(2) << "\n";
        } else {
            out << "[Qualcomm NPU QNN HTP] " << qinfo << "\n";
        }
    } else {
        out << "[Qualcomm NPU QNN HTP] Not available on this device (disabled)\n";
    }

    // 5. Hybrid 3-Way / 2-Way estimated combined throughput
    double gpu_top = std::max(gf_cl, gf_vk);
    double hybrid_est = (env.has_qnn_htp && gf_npu > 0.0 && gpu_top > 0.0)
                            ? (gf_npu * 0.75 + gpu_top * 0.85 + gf_cpu * 0.80)
                            : ((gpu_top > 0.0) ? (gpu_top + gf_cpu * 0.85) : gf_cpu);
    if (env.has_qnn_htp && gf_npu > 0.0 && gpu_top > 0.0) {
        out << "[Hybrid NPU+GPU+CPU]   est. " << hybrid_est << " GFLOPS (3-way concurrent)\n";
        best_gf = hybrid_est;
        best_backend_id = (int)ComputeBackend::HYBRID;
        best_label = "Hybrid (NPU+GPU+CPU)";
    } else if (gpu_top > 0.0 && best_backend_id == (int)ComputeBackend::OPENCL) {
        out << "[Hybrid GPU+CPU]       est. " << hybrid_est << " GFLOPS (2-way concurrent, no NPU)\n";
    }

    out << "\nRECOMMENDED=" << best_backend_id << "|" << best_label << "|" << best_gf << "\n";
    return out.str();
}

}  // namespace id46
