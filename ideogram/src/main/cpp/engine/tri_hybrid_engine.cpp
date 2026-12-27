#include "tri_hybrid_engine.h"
#include "kernels_cl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

namespace id46 {

namespace {

constexpr int kNpuTileM = 256;

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static size_t roundUp(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

static bool preadAll(int fd, void* dst, size_t bytes, off_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, offset + static_cast<off_t>(done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace

// =============================================================================
// TriGemmScheduler (Dynamic EMA 3-Way Heterogeneous Split)
// =============================================================================

TriGemmScheduler::TriGemmScheduler() {
    for (auto& st : states_) st = {0.0f, 0.85f, 0.15f, 0};
}

void TriGemmScheduler::setCapabilities(bool has_npu, bool has_gpu, int total_cpu_threads) {
    std::lock_guard<std::mutex> lk(mu_);
    has_npu_ = has_npu;
    has_gpu_ = has_gpu;
    total_cpu_threads_ = std::max(1, total_cpu_threads);
    for (auto& st : states_) {
        if (has_npu_ && has_gpu_) {
            // QCS8550 empirical prior: Hexagon V73 HMX (with LUT unpack) + Adreno 740 OpenCL + ARM64 NEON
            st.r_npu = 0.45f;
            st.r_gpu = 0.48f;
            st.r_cpu = 0.07f;
        } else if (has_npu_) {
            st.r_npu = 0.85f;
            st.r_gpu = 0.00f;
            st.r_cpu = 0.15f;
        } else if (has_gpu_) {
            st.r_npu = 0.00f;
            st.r_gpu = 0.88f;
            st.r_cpu = 0.12f;
        } else {
            st.r_npu = 0.0f;
            st.r_gpu = 0.0f;
            st.r_cpu = 1.0f;
        }
        st.samples = 0;
    }
}

void TriGemmScheduler::setCpuHeadroom(float frac) {
    std::lock_guard<std::mutex> lk(mu_);
    cpu_headroom_ = std::clamp(frac, 0.0f, 0.50f);
}

TriSplit TriGemmScheduler::plan(HybridShapeId shape, int M) const {
    std::lock_guard<std::mutex> lk(mu_);
    TriSplit sp;
    sp.cpu_threads = std::max(1, (int)std::floor(total_cpu_threads_ * (1.0f - cpu_headroom_) + 1e-4f));

    const auto& st = states_[static_cast<int>(shape)];
    if (M < 128 || (!has_npu_ && !has_gpu_)) {
        if (has_gpu_ && M >= 32) sp.m_gpu = M;
        else sp.m_cpu = M;
        return sp;
    }

    int rem = M;
    if (has_npu_ && st.r_npu > 0.05f && rem >= kNpuTileM) {
        int want = (int)std::lround(M * st.r_npu);
        int tiles = std::max(1, (want + kNpuTileM / 2) / kNpuTileM);
        sp.m_npu = std::min(rem / kNpuTileM, tiles) * kNpuTileM;
        rem -= sp.m_npu;
    }

    if (has_gpu_ && st.r_gpu > 0.01f && rem > 0) {
        if (st.r_cpu <= 0.01f) {
            sp.m_gpu = rem;
            rem = 0;
        } else {
            float denom = st.r_gpu + st.r_cpu * (1.0f - cpu_headroom_);
            float gpu_share = denom > 1e-5f ? (st.r_gpu / denom) : 1.0f;
            int want = (int)std::lround(rem * gpu_share);
            sp.m_gpu = std::min(rem, want & ~3);
            rem -= sp.m_gpu;
        }
    }

    sp.m_cpu = rem;
    return sp;
}

void TriGemmScheduler::recordTiming(HybridShapeId shape, const TriSplit& split,
                                    double npu_ms, double gpu_ms, double cpu_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = states_[static_cast<int>(shape)];
    double v_npu = (has_npu_ && split.m_npu >= kNpuTileM && npu_ms > 0.5) ? (split.m_npu / npu_ms) : 0.0;
    double v_gpu = (has_gpu_ && split.m_gpu >= 32 && gpu_ms > 0.5) ? (split.m_gpu / gpu_ms) : 0.0;
    double v_cpu = (split.m_cpu >= 16 && cpu_ms > 0.5)
                       ? ((split.m_cpu / cpu_ms) * (double)(1.0f - cpu_headroom_)) : 0.0;
    double v_tot = v_npu + v_gpu + v_cpu;
    if (v_tot <= 1e-9) return;

    constexpr float kAlpha = 0.25f;
    if (has_npu_ && v_npu > 0.0) st.r_npu = (1.0f - kAlpha) * st.r_npu + kAlpha * (float)(v_npu / v_tot);
    else if (!has_npu_) st.r_npu = 0.0f;
    if (has_gpu_ && v_gpu > 0.0) st.r_gpu = (1.0f - kAlpha) * st.r_gpu + kAlpha * (float)(v_gpu / v_tot);
    if (v_cpu > 0.0) st.r_cpu = (1.0f - kAlpha) * st.r_cpu + kAlpha * (float)(v_cpu / v_tot);

    float sum = st.r_npu + st.r_gpu + st.r_cpu;
    if (sum > 1e-5f) { st.r_npu /= sum; st.r_gpu /= sum; st.r_cpu /= sum; }
    st.samples++;
}

std::string TriGemmScheduler::summary() const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto& q = states_[0];
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "TriHybrid(npu=%d, gpu=%d | split=%.0f%%/%.0f%%/%.0f%%)",
                  has_npu_ ? 1 : 0, has_gpu_ ? 1 : 0,
                  q.r_npu * 100.0f, q.r_gpu * 100.0f, q.r_cpu * 100.0f);
    return buf;
}

// =============================================================================
// TriHybridDitEngine
// =============================================================================

bool TriHybridDitEngine::initOpenCl(bool verbose) {
    if (!cl_.init(false)) return false;
    const char* src = kOpenCLSource;
    size_t len = std::strlen(src);
    cl_int err = CL_SUCCESS;
    cl_prog_ = cl_.api.clCreateProgramWithSource(cl_.context, 1, &src, &len, &err);
    if (!cl_prog_ || cl_.api.clBuildProgram(cl_prog_, 1, &cl_.device, "-cl-mad-enable", nullptr, nullptr) != CL_SUCCESS) {
        destroyOpenCl();
        return false;
    }
    k_gemm_q4_    = cl_.api.clCreateKernel(cl_prog_, "gemm_q4_w4a16", &err);
    k_qk_rope_    = cl_.api.clCreateKernel(cl_prog_, "qk_norm_rope_d256", &err);
    k_flash_attn_ = cl_.api.clCreateKernel(cl_prog_, "flash_attn_d256", &err);
    if (!k_gemm_q4_ || !k_qk_rope_ || !k_flash_attn_) {
        destroyOpenCl();
        return false;
    }
    if (verbose) printf("[TriHybrid] OpenCL GPU ready: %s\n", cl_.device_name.c_str());
    return true;
}

void TriHybridDitEngine::destroyOpenCl() {
    auto rel = [&](cl_mem& m) { if (m) { cl_.api.clReleaseMemObject(m); m = nullptr; } };
    rel(b_x_); rel(b_q_); rel(b_s_); rel(b_y_);
    cap_x_ = cap_q_ = cap_s_ = cap_y_ = 0;
    auto rk = [&](cl_kernel& k) { if (k) { cl_.api.clReleaseKernel(k); k = nullptr; } };
    rk(k_gemm_q4_); rk(k_qk_rope_); rk(k_flash_attn_);
    if (cl_prog_) { cl_.api.clReleaseProgram(cl_prog_); cl_prog_ = nullptr; }
    cl_.destroy();
    has_cl_ = false;
}

bool TriHybridDitEngine::ensureClGemmBuffers(int M, int N, int K) {
    size_t nx = (size_t)M * K * 2;
    size_t nq = (size_t)(K / 32) * N * 16;
    size_t ns = (size_t)(K / 32) * N * 4;
    size_t ny = (size_t)M * N * 2;
    auto ensure = [&](cl_mem& buf, size_t& cap, size_t need, cl_mem_flags flags) -> bool {
        if (buf && cap >= need) return true;
        if (buf) { cl_.api.clReleaseMemObject(buf); buf = nullptr; cap = 0; }
        cl_int e = CL_SUCCESS;
        buf = cl_.api.clCreateBuffer(cl_.context, flags, std::max<size_t>(need, 64), nullptr, &e);
        if (e != CL_SUCCESS || !buf) return false;
        cap = need;
        return true;
    };
    return ensure(b_x_, cap_x_, nx, CL_MEM_READ_ONLY) &&
           ensure(b_q_, cap_q_, nq, CL_MEM_READ_ONLY) &&
           ensure(b_s_, cap_s_, ns, CL_MEM_READ_ONLY) &&
           ensure(b_y_, cap_y_, ny, CL_MEM_WRITE_ONLY);
}

bool TriHybridDitEngine::runClQ4GemmSlice(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                                          uint16_t* Y_fp16, int M, int N, int K) {
    if (!has_cl_ || M <= 0) return true;
    if (!ensureClGemmBuffers(M, N, K)) return false;
    const size_t nx = (size_t)M * K * 2;
    const size_t nq = (size_t)(K / 32) * N * 16;
    const size_t ns = (size_t)(K / 32) * N * 4;
    const size_t ny = (size_t)M * N * 2;

    cl_.api.clEnqueueWriteBuffer(cl_.queue, b_x_, CL_FALSE, 0, nx, X_fp16, 0, nullptr, nullptr);
    cl_.api.clEnqueueWriteBuffer(cl_.queue, b_q_, CL_FALSE, 0, nq, Wq, 0, nullptr, nullptr);
    cl_.api.clEnqueueWriteBuffer(cl_.queue, b_s_, CL_FALSE, 0, ns, Wsm, 0, nullptr, nullptr);

    uint32_t zero = 0;
    cl_.api.clSetKernelArg(k_gemm_q4_, 0, sizeof(cl_mem), &b_x_);
    cl_.api.clSetKernelArg(k_gemm_q4_, 1, sizeof(cl_mem), &b_q_);
    cl_.api.clSetKernelArg(k_gemm_q4_, 2, sizeof(uint32_t), &zero);
    cl_.api.clSetKernelArg(k_gemm_q4_, 3, sizeof(cl_mem), &b_s_);
    cl_.api.clSetKernelArg(k_gemm_q4_, 4, sizeof(uint32_t), &zero);
    cl_.api.clSetKernelArg(k_gemm_q4_, 5, sizeof(cl_mem), &b_y_);
    cl_.api.clSetKernelArg(k_gemm_q4_, 6, sizeof(int), &M);
    cl_.api.clSetKernelArg(k_gemm_q4_, 7, sizeof(int), &N);
    cl_.api.clSetKernelArg(k_gemm_q4_, 8, sizeof(int), &K);
    size_t g[2] = { roundUp((size_t)((N + 3) / 4), 16), roundUp((size_t)((M + 3) / 4), 4) };
    size_t l[2] = { 16, 4 };
    if (cl_.api.clEnqueueNDRangeKernel(cl_.queue, k_gemm_q4_, 2, nullptr, g, l, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    return cl_.api.clEnqueueReadBuffer(cl_.queue, b_y_, CL_TRUE, 0, ny, Y_fp16, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool TriHybridDitEngine::runClAttention(uint16_t* qkv, const float* norm_q, const float* norm_k,
                                        const float* rope_cos, const float* rope_sin,
                                        uint16_t* attn_out, int L, int H) {
    if (!has_cl_) return false;
    const int D = H * 256;
    cl_int e = CL_SUCCESS;
    cl_mem b_qkv = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, (size_t)L * 3 * D * 2, qkv, &e);
    cl_mem b_nq  = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256 * 4, (void*)norm_q, &e);
    cl_mem b_nk  = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256 * 4, (void*)norm_k, &e);
    cl_mem b_rc  = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)L * 128 * 4, (void*)rope_cos, &e);
    cl_mem b_rs  = cl_.api.clCreateBuffer(cl_.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)L * 128 * 4, (void*)rope_sin, &e);
    cl_mem b_out = cl_.api.clCreateBuffer(cl_.context, CL_MEM_WRITE_ONLY, (size_t)L * D * 2, nullptr, &e);

    uint32_t zero = 0;
    float eps = kBlockRmsEps;
    cl_.api.clSetKernelArg(k_qk_rope_, 0, sizeof(cl_mem), &b_qkv);
    cl_.api.clSetKernelArg(k_qk_rope_, 1, sizeof(cl_mem), &b_nq);
    cl_.api.clSetKernelArg(k_qk_rope_, 2, sizeof(uint32_t), &zero);
    cl_.api.clSetKernelArg(k_qk_rope_, 3, sizeof(cl_mem), &b_nk);
    cl_.api.clSetKernelArg(k_qk_rope_, 4, sizeof(uint32_t), &zero);
    cl_.api.clSetKernelArg(k_qk_rope_, 5, sizeof(cl_mem), &b_rc);
    cl_.api.clSetKernelArg(k_qk_rope_, 6, sizeof(cl_mem), &b_rs);
    cl_.api.clSetKernelArg(k_qk_rope_, 7, sizeof(int), &L);
    cl_.api.clSetKernelArg(k_qk_rope_, 8, sizeof(int), &H);
    cl_.api.clSetKernelArg(k_qk_rope_, 9, sizeof(float), &eps);
    size_t g1 = (size_t)L * H * 2 * 128, l1 = 128;
    cl_.api.clEnqueueNDRangeKernel(cl_.queue, k_qk_rope_, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);

    cl_.api.clSetKernelArg(k_flash_attn_, 0, sizeof(cl_mem), &b_qkv);
    cl_.api.clSetKernelArg(k_flash_attn_, 1, sizeof(cl_mem), &b_out);
    cl_.api.clSetKernelArg(k_flash_attn_, 2, sizeof(int), &L);
    cl_.api.clSetKernelArg(k_flash_attn_, 3, sizeof(int), &H);
    const int q_chunk = 2048;
    for (int qs = 0; qs < L; qs += q_chunk) {
        int qc = std::min(q_chunk, L - qs);
        cl_.api.clSetKernelArg(k_flash_attn_, 4, sizeof(int), &qs);
        cl_.api.clSetKernelArg(k_flash_attn_, 5, sizeof(int), &qc);
        size_t g2[2] = { (size_t)H * 64, (size_t)((qc + 3) / 4) };
        size_t l2[2] = { 64, 1 };
        cl_.api.clEnqueueNDRangeKernel(cl_.queue, k_flash_attn_, 2, nullptr, g2, l2, 0, nullptr, nullptr);
        if (L > q_chunk) cl_.api.clFlush(cl_.queue);
    }

    cl_.api.clEnqueueReadBuffer(cl_.queue, b_out, CL_TRUE, 0, (size_t)L * D * 2, attn_out, 0, nullptr, nullptr);
    cl_.api.clReleaseMemObject(b_qkv); cl_.api.clReleaseMemObject(b_nq);
    cl_.api.clReleaseMemObject(b_nk);  cl_.api.clReleaseMemObject(b_rc);
    cl_.api.clReleaseMemObject(b_rs);  cl_.api.clReleaseMemObject(b_out);
    return true;
}

bool TriHybridDitEngine::runHybridQ4Linear(HybridShapeId shape,
                                           const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                                           uint16_t* Y_fp16, int M, int N, int K) {
    TriSplit sp = sched_.plan(shape, M);
    double npu_ms = 0.0, gpu_ms = 0.0, cpu_ms = 0.0;
    bool npu_ok = true, gpu_ok = true;

    std::thread t_npu, t_gpu;
    if (sp.m_npu > 0 && has_npu_) {
        t_npu = std::thread([&]() {
            double t0 = nowMs();
            npu_ok = npu_eng_.runNpuQ4Gemm(X_fp16, Wq, Wsm, Y_fp16, sp.m_npu, N, K);
            npu_ms = nowMs() - t0;
        });
    }
    if (sp.m_gpu > 0 && has_cl_) {
        const uint16_t* x_g = X_fp16 + (size_t)sp.m_npu * K;
        uint16_t* y_g = Y_fp16 + (size_t)sp.m_npu * N;
        t_gpu = std::thread([&, x_g, y_g]() {
            double t0 = nowMs();
            gpu_ok = runClQ4GemmSlice(x_g, Wq, Wsm, y_g, sp.m_gpu, N, K);
            gpu_ms = nowMs() - t0;
        });
    }
    if (sp.m_cpu > 0) {
        double t0 = nowMs();
        const int off = sp.m_npu + sp.m_gpu;
        CpuDitEngine::gemmQ4W4A16(X_fp16 + (size_t)off * K, Wq, Wsm, Y_fp16 + (size_t)off * N, sp.m_cpu, N, K, sp.cpu_threads);
        cpu_ms = nowMs() - t0;
    }
    if (t_npu.joinable()) t_npu.join();
    if (t_gpu.joinable()) t_gpu.join();
    if (!npu_ok || !gpu_ok) return false;

    sched_.recordTiming(shape, sp, npu_ms, gpu_ms, cpu_ms);
    return true;
}

bool TriHybridDitEngine::load(const std::string& asft_path, bool verbose) {
    unload();
    auto env = detectDeviceEnvironment(qnn_lib_dir_);

    if (!cpu_eng_.load(asft_path, false)) return false;
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0 || !preadAll(fd_, &hdr_, sizeof(FileHeader), 0)) { unload(); return false; }

    // Dynamic NPU detection: ONLY touch QNN HTP if device actually has Qualcomm NPU!
    has_npu_ = false;
    if (env.has_qnn_htp) {
        npu_eng_.setQnnLibDir(qnn_lib_dir_);
        if (npu_eng_.load(asft_path, verbose) && npu_eng_.isUsingHardwareNpu()) {
            has_npu_ = true;
        } else {
            npu_eng_.unload();
        }
    }

    has_cl_ = env.has_opencl && initOpenCl(verbose);
    int cores = (int)std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    sched_.setCapabilities(has_npu_, has_cl_, cores);

    if (has_npu_ && has_cl_) {
        active_name_ = "Hybrid 3-Way (Hexagon NPU + OpenCL GPU + CPU NEON)";
    } else if (has_cl_) {
        active_name_ = "Hybrid 2-Way (OpenCL GPU + CPU NEON · no NPU)";
    } else if (has_npu_) {
        active_name_ = "Hybrid 2-Way (Hexagon NPU + CPU NEON)";
    } else {
        active_name_ = "Hybrid Fallback (CPU NEON)";
    }
    loaded_ = true;
    if (verbose) printf("[TriHybrid] Ready: %s\n", active_name_.c_str());
    return true;
}

void TriHybridDitEngine::unload() {
    destroyOpenCl();
    npu_eng_.unload();
    cpu_eng_.unload();
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    has_npu_ = false;
    loaded_ = false;
    active_name_ = "none";
}

bool TriHybridDitEngine::projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16) {
    return cpu_eng_.projectTextCond(llm_feats_f32, l_text, out_fp16);
}

bool TriHybridDitEngine::projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16) {
    return cpu_eng_.projectRefCond(ref_tokens_f32, l_ref, out_fp16);
}

bool TriHybridDitEngine::runStep(const uint16_t* cond_h_fp16, int l_cond,
                                 const float* z_img_f32, int l_img,
                                 float t_val,
                                 const float* rope_cos, const float* rope_sin,
                                 std::vector<float>& velocity_f32,
                                 StepTimings* timings,
                                 std::function<void(int, int)> layer_cb) {
    if (!loaded_) return false;
    double t_start = nowMs(), io_ms = 0.0;
    const int D = (int)hdr_.dim, H = (int)hdr_.heads, HD = (int)hdr_.head_dim;
    const int MLP = (int)hdr_.mlp_dim, AD = (int)hdr_.adaln_dim, IC = (int)hdr_.in_ch, R = (int)hdr_.lora_rank;
    const int L = l_cond + l_img;

    auto rdG = [&](int gi, void* dst, size_t nb) {
        return preadAll(fd_, dst, nb, (off_t)(hdr_.global_offset + hdr_.global_offsets[gi]));
    };
    std::vector<float> embed_img_ind(2 * D), ref_lat_ind(2 * D);
    std::vector<uint16_t> input_proj_w((size_t)D * IC), t_in_w((size_t)D * D), t_out_w((size_t)D * D),
                          adaln_w((size_t)AD * D), fin_ad_w((size_t)D * AD), fin_l_w((size_t)IC * D);
    std::vector<float> input_proj_b(D), t_in_b(D), t_out_b(D), adaln_b(AD), fin_ad_b(D), fin_l_b(IC);
    rdG(G_EMBED_IMG_IND, embed_img_ind.data(), embed_img_ind.size() * 4);
    rdG(G_REF_LAT_IND, ref_lat_ind.data(), ref_lat_ind.size() * 4);
    rdG(G_INPUT_PROJ_W, input_proj_w.data(), input_proj_w.size() * 2);
    rdG(G_INPUT_PROJ_B, input_proj_b.data(), input_proj_b.size() * 4);
    rdG(G_T_MLP_IN_W, t_in_w.data(), t_in_w.size() * 2);
    rdG(G_T_MLP_IN_B, t_in_b.data(), t_in_b.size() * 4);
    rdG(G_T_MLP_OUT_W, t_out_w.data(), t_out_w.size() * 2);
    rdG(G_T_MLP_OUT_B, t_out_b.data(), t_out_b.size() * 4);
    rdG(G_ADALN_PROJ_W, adaln_w.data(), adaln_w.size() * 2);
    rdG(G_ADALN_PROJ_B, adaln_b.data(), adaln_b.size() * 4);
    rdG(G_FINAL_ADALN_W, fin_ad_w.data(), fin_ad_w.size() * 2);
    rdG(G_FINAL_ADALN_B, fin_ad_b.data(), fin_ad_b.size() * 4);
    rdG(G_FINAL_LIN_W, fin_l_w.data(), fin_l_w.size() * 2);
    rdG(G_FINAL_LIN_B, fin_l_b.data(), fin_l_b.size() * 4);

    auto sin_f = buildSinusoidalEmbeddings(t_val, D);
    std::vector<uint16_t> t_sin(D), t_h1(D), t_cond(D), adaln_emb(AD), final_silu(AD);
    for (int i = 0; i < D; ++i) t_sin[i] = f32ToFp16(sin_f[i]);
    CpuDitEngine::gemmFp16(t_sin.data(), t_in_w.data(), t_in_b.data(), t_h1.data(), 1, D, D, D, 0, false);
    for (int i = 0; i < D; ++i) { float v = fp16ToF32(t_h1[i]); t_h1[i] = f32ToFp16(v / (1.0f + std::exp(-v))); }
    CpuDitEngine::gemmFp16(t_h1.data(), t_out_w.data(), t_out_b.data(), t_cond.data(), 1, D, D, D, 0, false);
    CpuDitEngine::gemmFp16(t_cond.data(), adaln_w.data(), adaln_b.data(), adaln_emb.data(), 1, AD, D, AD, 0, false);
    for (int i = 0; i < AD; ++i) {
        float v = fp16ToF32(adaln_emb[i]); float s1 = v / (1.0f + std::exp(-v));
        adaln_emb[i] = f32ToFp16(s1); final_silu[i] = f32ToFp16(s1 / (1.0f + std::exp(-s1)));
    }

    std::vector<uint16_t> h((size_t)L * D);
    if (l_cond > 0) std::memcpy(h.data(), cond_h_fp16, (size_t)l_cond * D * 2);
    {
        std::vector<uint16_t> z_h((size_t)l_img * IC);
        for (size_t i = 0; i < z_h.size(); ++i) z_h[i] = f32ToFp16(z_img_f32[i]);
        uint16_t* h_img = h.data() + (size_t)l_cond * D;
        CpuDitEngine::gemmFp16(z_h.data(), input_proj_w.data(), input_proj_b.data(), h_img, l_img, D, IC, D, 0, false);
        for (int t = 0; t < l_img; ++t)
            for (int c = 0; c < D; ++c)
                h_img[(size_t)t * D + c] = f32ToFp16(fp16ToF32(h_img[(size_t)t * D + c]) + embed_img_ind[D + c] + ref_lat_ind[c]);
    }

    std::vector<uint8_t> lbuf(hdr_.layer_stride);
    std::vector<uint16_t> x_norm((size_t)L * D), qkv((size_t)L * 3 * D), attn_out((size_t)L * D),
                          proj_out((size_t)L * D), w13((size_t)L * 2 * MLP), swiglu((size_t)L * MLP),
                          lora_tmp((size_t)L * std::max(1, R));
    std::vector<float> mod(4 * D);

    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        if (layer_cb) layer_cb((int)li, (int)hdr_.num_layers);
        double ti0 = nowMs();
        off_t loff = (off_t)(hdr_.layers_offset + (uint64_t)li * hdr_.layer_stride);
        if (!preadAll(fd_, lbuf.data(), hdr_.layer_stride, loff)) return false;
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, loff, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
        io_ms += nowMs() - ti0;

        auto ptr = [&](int idx) -> const uint8_t* { return lbuf.data() + hdr_.layer_offsets[idx]; };
        const float* attn_n1 = (const float*)ptr(L_ATTN_NORM1);
        const float* attn_n2 = (const float*)ptr(L_ATTN_NORM2);
        const float* ffn_n1  = (const float*)ptr(L_FFN_NORM1);
        const float* ffn_n2  = (const float*)ptr(L_FFN_NORM2);
        const float* norm_q  = (const float*)ptr(L_NORM_Q);
        const float* norm_k  = (const float*)ptr(L_NORM_K);

        CpuDitEngine::gemmQ4W4A16F32(adaln_emb.data(), ptr(L_ADALN_Q), (const uint16_t*)ptr(L_ADALN_SM),
                                     (const float*)ptr(L_ADALN_B), mod.data(), 1, 4 * D, AD);
        const float* scale_msa = mod.data();
        float* tgate_msa       = mod.data() + D;
        const float* scale_mlp = mod.data() + 2 * D;
        float* tgate_mlp       = mod.data() + 3 * D;
        for (int c = 0; c < D; ++c) { tgate_msa[c] = std::tanh(tgate_msa[c]); tgate_mlp[c] = std::tanh(tgate_mlp[c]); }

        // 1. Attention Norm + 3-Way Hybrid QKV
        for (int r = 0; r < L; ++r) {
            const uint16_t* hr = h.data() + (size_t)r * D;
            uint16_t* xr = x_norm.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * attn_n1[c] * (1.0f + scale_msa[c]));
        }
        if (!runHybridQ4Linear(HybridShapeId::Qkv, x_norm.data(), ptr(L_QKV_Q), (const uint16_t*)ptr(L_QKV_SM), qkv.data(), L, 3 * D, D))
            return false;
        if (R > 0) {
            for (int qi = 0; qi < 3; ++qi) {
                int la_idx = L_Q_LA + qi * 2;
                CpuDitEngine::gemmFp16(x_norm.data(), (const uint16_t*)ptr(la_idx), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
                CpuDitEngine::gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(la_idx + 1), nullptr, qkv.data(), L, D, R, 3 * D, qi * D, true);
            }
        }

        // 2. Attention on OpenCL GPU (if available) else CPU NEON
        if (!has_cl_ || !runClAttention(qkv.data(), norm_q, norm_k, rope_cos, rope_sin, attn_out.data(), L, H)) {
            const int half = HD / 2;
            for (int tok = 0; tok < L; ++tok) {
                const float* cs = rope_cos + (size_t)tok * half;
                const float* sn = rope_sin + (size_t)tok * half;
                for (int qk = 0; qk < 2; ++qk) {
                    const float* nw = (qk == 0) ? norm_q : norm_k;
                    for (int hd = 0; hd < H; ++hd) {
                        uint16_t* p = qkv.data() + (size_t)tok * (3 * D) + qk * D + hd * HD;
                        float ss = 0.0f; for (int j = 0; j < HD; ++j) { float v = fp16ToF32(p[j]); ss += v * v; }
                        float inv = 1.0f / std::sqrt(ss / HD + kBlockRmsEps);
                        for (int j = 0; j < half; ++j) {
                            float x0 = fp16ToF32(p[j]) * inv * nw[j], x1 = fp16ToF32(p[j + half]) * inv * nw[j + half];
                            p[j] = f32ToFp16(x0 * cs[j] - x1 * sn[j]);
                            p[j + half] = f32ToFp16(x1 * cs[j] + x0 * sn[j]);
                        }
                    }
                }
            }
            const float attn_scale = 1.0f / std::sqrt((float)HD);
            int nt = std::min(8, H);
            std::vector<std::thread> pool;
            auto runA = [&](int h0, int h1) {
                std::vector<float> scores(L), acc(HD);
                for (int hd = h0; hd < h1; ++hd) {
                    for (int qt = 0; qt < L; ++qt) {
                        const uint16_t* qp = qkv.data() + (size_t)qt * (3 * D) + hd * HD;
                        float qf[256]; for (int j = 0; j < HD; ++j) qf[j] = fp16ToF32(qp[j]) * attn_scale;
                        float mx = -1e30f;
                        for (int kt = 0; kt < L; ++kt) {
                            const uint16_t* kp = qkv.data() + (size_t)kt * (3 * D) + D + hd * HD;
                            float s = 0.0f; for (int j = 0; j < HD; ++j) s += qf[j] * fp16ToF32(kp[j]);
                            scores[kt] = s; if (s > mx) mx = s;
                        }
                        float se = 0.0f;
                        for (int kt = 0; kt < L; ++kt) { scores[kt] = std::exp(scores[kt] - mx); se += scores[kt]; }
                        float inv_e = 1.0f / se;
                        std::fill(acc.begin(), acc.end(), 0.0f);
                        for (int kt = 0; kt < L; ++kt) {
                            float p = scores[kt] * inv_e;
                            const uint16_t* vp = qkv.data() + (size_t)kt * (3 * D) + 2 * D + hd * HD;
                            for (int j = 0; j < HD; ++j) acc[j] += p * fp16ToF32(vp[j]);
                        }
                        uint16_t* op = attn_out.data() + (size_t)qt * D + hd * HD;
                        for (int j = 0; j < HD; ++j) op[j] = f32ToFp16(acc[j]);
                    }
                }
            };
            int hc = (H + nt - 1) / nt;
            for (int t = 1; t < nt; ++t) { int s = t * hc, e = std::min(H, s + hc); if (s < e) pool.emplace_back(runA, s, e); }
            runA(0, std::min(H, hc));
            for (auto& th : pool) th.join();
        }

        // 3. 3-Way Hybrid OutProj + Gate Residual
        if (!runHybridQ4Linear(HybridShapeId::OutProj, attn_out.data(), ptr(L_O_Q), (const uint16_t*)ptr(L_O_SM), proj_out.data(), L, D, D))
            return false;
        if (R > 0) {
            CpuDitEngine::gemmFp16(attn_out.data(), (const uint16_t*)ptr(L_O_LA), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
            CpuDitEngine::gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(L_O_LB), nullptr, proj_out.data(), L, D, R, D, 0, true);
        }
        for (int r = 0; r < L; ++r) {
            uint16_t* hr = h.data() + (size_t)r * D;
            const uint16_t* yr = proj_out.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) hr[c] = f32ToFp16(fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * attn_n2[c]) * tgate_msa[c]);
        }

        // 4. 3-Way Hybrid FFN W13 + SwiGLU + W2 + Gate Residual
        for (int r = 0; r < L; ++r) {
            const uint16_t* hr = h.data() + (size_t)r * D;
            uint16_t* xr = x_norm.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * ffn_n1[c] * (1.0f + scale_mlp[c]));
        }
        if (!runHybridQ4Linear(HybridShapeId::W13, x_norm.data(), ptr(L_W13_Q), (const uint16_t*)ptr(L_W13_SM), w13.data(), L, 2 * MLP, D))
            return false;
        for (int r = 0; r < L; ++r) {
            const uint16_t* wr = w13.data() + (size_t)r * (2 * MLP);
            uint16_t* sr = swiglu.data() + (size_t)r * MLP;
            for (int c = 0; c < MLP; ++c) { float g = fp16ToF32(wr[c]); sr[c] = f32ToFp16((g / (1.0f + std::exp(-g))) * fp16ToF32(wr[MLP + c])); }
        }
        if (!runHybridQ4Linear(HybridShapeId::W2, swiglu.data(), ptr(L_W2_Q), (const uint16_t*)ptr(L_W2_SM), proj_out.data(), L, D, MLP))
            return false;
        for (int r = 0; r < L; ++r) {
            uint16_t* hr = h.data() + (size_t)r * D;
            const uint16_t* yr = proj_out.data() + (size_t)r * D;
            float ss = 0.0f; for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
            float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
            for (int c = 0; c < D; ++c) hr[c] = f32ToFp16(fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * ffn_n2[c]) * tgate_mlp[c]);
        }
    }

    // Final LayerNorm + Linear
    std::vector<uint16_t> fin_scale_h(D);
    CpuDitEngine::gemmFp16(final_silu.data(), fin_ad_w.data(), fin_ad_b.data(), fin_scale_h.data(), 1, D, AD, D, 0, false);
    std::vector<float> fin_scale(D);
    for (int c = 0; c < D; ++c) fin_scale[c] = 1.0f + fp16ToF32(fin_scale_h[c]);

    std::vector<uint16_t> x_fin((size_t)l_img * D);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* hr = h.data() + (size_t)(l_cond + t) * D;
        double mean = 0.0; for (int c = 0; c < D; ++c) mean += fp16ToF32(hr[c]); mean /= D;
        double var = 0.0; for (int c = 0; c < D; ++c) { double d = fp16ToF32(hr[c]) - mean; var += d * d; }
        float inv = 1.0f / std::sqrt((float)(var / D) + kCondFinalEps);
        uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int c = 0; c < D; ++c) xr[c] = f32ToFp16((fp16ToF32(hr[c]) - (float)mean) * inv * fin_scale[c]);
    }
    velocity_f32.resize((size_t)l_img * IC);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int n = 0; n < IC; ++n) {
            const uint16_t* wr = fin_l_w.data() + (size_t)n * D;
            float acc = fin_l_b[n];
            for (int k = 0; k < D; ++k) acc += fp16ToF32(xr[k]) * fp16ToF32(wr[k]);
            velocity_f32[(size_t)t * IC + n] = acc;
        }
    }

    if (timings) {
        timings->total_ms = nowMs() - t_start;
        timings->io_ms = io_ms;
        timings->compute_ms = std::max(0.0, timings->total_ms - io_ms);
        readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    printf("[TriHybrid] %s\n", sched_.summary().c_str());
    return true;
}

}  // namespace id46
