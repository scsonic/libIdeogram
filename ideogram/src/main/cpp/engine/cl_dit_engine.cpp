#include "cl_dit_engine.h"
#include "kernels_cl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace id46 {

namespace {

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

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static size_t roundUp(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

}  // namespace

bool ClDitEngine::readGlobal(int gidx, void* dst, size_t nbytes) {
    return preadAll(fd_, dst, nbytes, (off_t)(hdr_.global_offset + hdr_.global_offsets[gidx]));
}

bool ClDitEngine::buildKernels() {
    const char* src = kOpenCLSource;
    size_t len = std::strlen(src);
    cl_int err = CL_SUCCESS;
    program_ = env_.api.clCreateProgramWithSource(env_.context, 1, &src, &len, &err);
    if (err != CL_SUCCESS || !program_) return false;
    err = env_.api.clBuildProgram(program_, 1, &env_.device, "-cl-mad-enable", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        env_.api.clGetProgramBuildInfo(program_, env_.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        env_.api.clGetProgramBuildInfo(program_, env_.device, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        fprintf(stderr, "[ClDitEngine] OpenCL build failed (%d):\n%s\n", err, log.c_str());
        return false;
    }
    auto mk = [&](const char* name) -> cl_kernel {
        cl_int e = CL_SUCCESS;
        cl_kernel k = env_.api.clCreateKernel(program_, name, &e);
        if (e != CL_SUCCESS) fprintf(stderr, "[ClDitEngine] clCreateKernel(%s) failed: %d\n", name, e);
        return k;
    };
    k_gemm_q4_      = mk("gemm_q4_w4a16");
    k_gemm_fp16_    = mk("gemm_fp16");
    k_rms_ada_      = mk("rms_ada_norm");
    k_rms_gate_add_ = mk("rms_norm_gate_add");
    k_qk_rope_      = mk("qk_norm_rope_d256");
    k_flash_attn_   = mk("flash_attn_d256");
    k_swiglu_       = mk("swiglu_f16");
    return k_gemm_q4_ && k_gemm_fp16_ && k_rms_ada_ && k_rms_gate_add_ && k_qk_rope_ && k_flash_attn_ && k_swiglu_;
}

bool ClDitEngine::load(const std::string& asft_path, bool verbose) {
    unload();
    if (!env_.init(verbose)) return false;
    if (!buildKernels()) { unload(); return false; }

    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) { unload(); return false; }
    if (!preadAll(fd_, &hdr_, sizeof(FileHeader), 0) || std::memcmp(hdr_.magic, "ASFTID46", 8) != 0) {
        fprintf(stderr, "[ClDitEngine] invalid ASFTID46 header in %s\n", asft_path.c_str());
        unload();
        return false;
    }

    const int D = (int)hdr_.dim, AD = (int)hdr_.adaln_dim, IC = (int)hdr_.in_ch, RIC = (int)hdr_.ref_in_ch;
    embed_img_ind_.resize(2 * D); ref_lat_ind_.resize(2 * D);
    input_proj_w_.resize((size_t)D * IC); input_proj_b_.resize(D);
    ref_proj_w_.resize((size_t)D * RIC);  ref_proj_b_.resize(D);
    t_mlp_in_w_.resize((size_t)D * D);    t_mlp_in_b_.resize(D);
    t_mlp_out_w_.resize((size_t)D * D);   t_mlp_out_b_.resize(D);
    adaln_proj_w_.resize((size_t)AD * D); adaln_proj_b_.resize(AD);
    final_adaln_w_.resize((size_t)D * AD); final_adaln_b_.resize(D);
    final_lin_w_.resize((size_t)IC * D);  final_lin_b_.resize(IC);

    bool ok = readGlobal(G_EMBED_IMG_IND, embed_img_ind_.data(), embed_img_ind_.size() * 4) &&
              readGlobal(G_REF_LAT_IND, ref_lat_ind_.data(), ref_lat_ind_.size() * 4) &&
              readGlobal(G_INPUT_PROJ_W, input_proj_w_.data(), input_proj_w_.size() * 2) &&
              readGlobal(G_INPUT_PROJ_B, input_proj_b_.data(), input_proj_b_.size() * 4) &&
              readGlobal(G_REF_PROJ_W, ref_proj_w_.data(), ref_proj_w_.size() * 2) &&
              readGlobal(G_REF_PROJ_B, ref_proj_b_.data(), ref_proj_b_.size() * 4) &&
              readGlobal(G_T_MLP_IN_W, t_mlp_in_w_.data(), t_mlp_in_w_.size() * 2) &&
              readGlobal(G_T_MLP_IN_B, t_mlp_in_b_.data(), t_mlp_in_b_.size() * 4) &&
              readGlobal(G_T_MLP_OUT_W, t_mlp_out_w_.data(), t_mlp_out_w_.size() * 2) &&
              readGlobal(G_T_MLP_OUT_B, t_mlp_out_b_.data(), t_mlp_out_b_.size() * 4) &&
              readGlobal(G_ADALN_PROJ_W, adaln_proj_w_.data(), adaln_proj_w_.size() * 2) &&
              readGlobal(G_ADALN_PROJ_B, adaln_proj_b_.data(), adaln_proj_b_.size() * 4) &&
              readGlobal(G_FINAL_ADALN_W, final_adaln_w_.data(), final_adaln_w_.size() * 2) &&
              readGlobal(G_FINAL_ADALN_B, final_adaln_b_.data(), final_adaln_b_.size() * 4) &&
              readGlobal(G_FINAL_LIN_W, final_lin_w_.data(), final_lin_w_.size() * 2) &&
              readGlobal(G_FINAL_LIN_B, final_lin_b_.data(), final_lin_b_.size() * 4);
    if (!ok || !ring_.init(&env_, fd_, hdr_.layers_offset, hdr_.layer_stride, hdr_.num_layers)) {
        unload();
        return false;
    }
    if (verbose) {
        printf("[ClDitEngine] Ready on %s (%u layers, %.1f MiB/layer, lora_r=%u)\n",
               env_.device_name.c_str(), hdr_.num_layers, hdr_.layer_stride / 1048576.0, hdr_.lora_rank);
    }
    return true;
}

void ClDitEngine::releaseWorkBuffers() {
    auto rel = [&](cl_mem& m) { if (m) { env_.api.clReleaseMemObject(m); m = nullptr; } };
    rel(buf_h_); rel(buf_xnorm_); rel(buf_qkv_); rel(buf_attn_);
    rel(buf_proj_); rel(buf_w13_); rel(buf_swiglu_); rel(buf_lora_);
    rel(buf_mod_); rel(buf_rope_cos_); rel(buf_rope_sin_);
    max_L_ = 0;
}

void ClDitEngine::unload() {
    ring_.destroy();
    releaseWorkBuffers();
    auto rk = [&](cl_kernel& k) { if (k) { env_.api.clReleaseKernel(k); k = nullptr; } };
    rk(k_gemm_q4_); rk(k_gemm_fp16_); rk(k_rms_ada_); rk(k_rms_gate_add_);
    rk(k_qk_rope_); rk(k_flash_attn_); rk(k_swiglu_);
    if (program_) { env_.api.clReleaseProgram(program_); program_ = nullptr; }
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    env_.destroy();
}

bool ClDitEngine::ensureWorkBuffers(int L) {
    if (L <= max_L_) return true;
    releaseWorkBuffers();
    const size_t D = hdr_.dim, MLP = hdr_.mlp_dim, HD = hdr_.head_dim, R = std::max(1u, hdr_.lora_rank);
    auto mk = [&](size_t bytes) -> cl_mem {
        cl_int e = CL_SUCCESS;
        cl_mem b = env_.api.clCreateBuffer(env_.context, CL_MEM_READ_WRITE, std::max<size_t>(bytes, 64), nullptr, &e);
        return (e == CL_SUCCESS) ? b : nullptr;
    };
    buf_h_        = mk((size_t)L * D * 2);
    buf_xnorm_    = mk((size_t)L * D * 2);
    buf_qkv_      = mk((size_t)L * 3 * D * 2);
    buf_attn_     = mk((size_t)L * D * 2);
    buf_proj_     = mk((size_t)L * D * 2);
    buf_w13_      = mk((size_t)L * 2 * MLP * 2);
    buf_swiglu_   = mk((size_t)L * MLP * 2);
    buf_lora_     = mk((size_t)L * R * 2);
    buf_mod_      = mk(4 * D * 4);
    buf_rope_cos_ = mk((size_t)L * (HD / 2) * 4);
    buf_rope_sin_ = mk((size_t)L * (HD / 2) * 4);
    if (!buf_h_ || !buf_xnorm_ || !buf_qkv_ || !buf_attn_ || !buf_proj_ ||
        !buf_w13_ || !buf_swiglu_ || !buf_lora_ || !buf_mod_ || !buf_rope_cos_ || !buf_rope_sin_) {
        releaseWorkBuffers();
        return false;
    }
    max_L_ = L;
    return true;
}

bool ClDitEngine::runQ4Linear(cl_mem X, cl_mem layer_blob, uint64_t q_off, uint64_t sm_off, cl_mem Y, int M, int N, int K) {
    uint32_t q_u4 = (uint32_t)(q_off / 16);
    uint32_t sm_h2 = (uint32_t)(sm_off / 4);
    env_.api.clSetKernelArg(k_gemm_q4_, 0, sizeof(cl_mem), &X);
    env_.api.clSetKernelArg(k_gemm_q4_, 1, sizeof(cl_mem), &layer_blob);
    env_.api.clSetKernelArg(k_gemm_q4_, 2, sizeof(uint32_t), &q_u4);
    env_.api.clSetKernelArg(k_gemm_q4_, 3, sizeof(cl_mem), &layer_blob);
    env_.api.clSetKernelArg(k_gemm_q4_, 4, sizeof(uint32_t), &sm_h2);
    env_.api.clSetKernelArg(k_gemm_q4_, 5, sizeof(cl_mem), &Y);
    env_.api.clSetKernelArg(k_gemm_q4_, 6, sizeof(int), &M);
    env_.api.clSetKernelArg(k_gemm_q4_, 7, sizeof(int), &N);
    env_.api.clSetKernelArg(k_gemm_q4_, 8, sizeof(int), &K);
    size_t g[2] = { roundUp((size_t)((N + 3) / 4), 16), roundUp((size_t)((M + 3) / 4), 4) };
    size_t l[2] = { 16, 4 };
    return env_.api.clEnqueueNDRangeKernel(env_.queue, k_gemm_q4_, 2, nullptr, g, l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool ClDitEngine::runFp16Linear(cl_mem X, cl_mem w_blob, uint64_t w_off, cl_mem Y, int M, int N, int K,
                                int y_stride, int y_col_off, bool add_to_y) {
    uint32_t w_h = (uint32_t)(w_off / 2);
    int add = add_to_y ? 1 : 0;
    env_.api.clSetKernelArg(k_gemm_fp16_, 0, sizeof(cl_mem), &X);
    env_.api.clSetKernelArg(k_gemm_fp16_, 1, sizeof(cl_mem), &w_blob);
    env_.api.clSetKernelArg(k_gemm_fp16_, 2, sizeof(uint32_t), &w_h);
    env_.api.clSetKernelArg(k_gemm_fp16_, 3, sizeof(cl_mem), &Y);
    env_.api.clSetKernelArg(k_gemm_fp16_, 4, sizeof(int), &M);
    env_.api.clSetKernelArg(k_gemm_fp16_, 5, sizeof(int), &N);
    env_.api.clSetKernelArg(k_gemm_fp16_, 6, sizeof(int), &K);
    env_.api.clSetKernelArg(k_gemm_fp16_, 7, sizeof(int), &y_stride);
    env_.api.clSetKernelArg(k_gemm_fp16_, 8, sizeof(int), &y_col_off);
    env_.api.clSetKernelArg(k_gemm_fp16_, 9, sizeof(int), &add);
    size_t g[2] = { roundUp((size_t)N, 16), roundUp((size_t)M, 4) };
    size_t l[2] = { 16, 4 };
    return env_.api.clEnqueueNDRangeKernel(env_.queue, k_gemm_fp16_, 2, nullptr, g, l, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool ClDitEngine::runLoRABranch(cl_mem X, cl_mem layer_blob, uint64_t la_off, uint64_t lb_off,
                                cl_mem Y, int M, int N, int K, int y_stride, int y_col_off) {
    int R = (int)hdr_.lora_rank;
    if (R <= 0) return true;
    if (!runFp16Linear(X, layer_blob, la_off, buf_lora_, M, R, K, R, 0, false)) return false;
    return runFp16Linear(buf_lora_, layer_blob, lb_off, Y, M, N, R, y_stride, y_col_off, true);
}

bool ClDitEngine::projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16) {
    // Runs once per prompt; uses CPU NEON + immediate page cache eviction so GPU VRAM stays minimal.
    if (fd_ < 0) return false;
    const int D = (int)hdr_.dim, F = (int)hdr_.llm_feat_dim;
    std::vector<float> norm_w(F), proj_b(D);
    const size_t q_bytes = (size_t)(F / 32) * D * 16;
    const size_t sm_bytes = (size_t)(F / 32) * D * 4;
    std::vector<uint8_t> proj_q(q_bytes);
    std::vector<uint16_t> proj_sm(sm_bytes / 2);
    if (!readGlobal(G_LLM_COND_NORM, norm_w.data(), F * 4) ||
        !readGlobal(G_LLM_COND_PROJ_B, proj_b.data(), D * 4) ||
        !readGlobal(G_LLM_COND_PROJ_Q, proj_q.data(), q_bytes) ||
        !readGlobal(G_LLM_COND_PROJ_SM, proj_sm.data(), sm_bytes)) return false;
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd_, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_LLM_COND_PROJ_Q]),
                  (off_t)(q_bytes + sm_bytes), POSIX_FADV_DONTNEED);
#endif
    std::vector<uint16_t> normed((size_t)l_text * F);
    for (int t = 0; t < l_text; ++t) {
        const float* src = llm_feats_f32 + (size_t)t * F;
        double ss = 0.0;
        for (int c = 0; c < F; ++c) ss += (double)src[c] * src[c];
        float inv = 1.0f / std::sqrt((float)(ss / F) + kCondFinalEps);
        uint16_t* dst = normed.data() + (size_t)t * F;
        for (int c = 0; c < F; ++c) dst[c] = f32ToFp16(src[c] * inv * norm_w[c]);
    }
    std::vector<float> proj_out((size_t)l_text * D);
    CpuDitEngine::gemmQ4W4A16F32(normed.data(), proj_q.data(), proj_sm.data(), proj_b.data(), proj_out.data(), l_text, D, F);
    out_fp16.resize((size_t)l_text * D);
    for (int t = 0; t < l_text; ++t) {
        for (int c = 0; c < D; ++c) {
            out_fp16[(size_t)t * D + c] = f32ToFp16(proj_out[(size_t)t * D + c] + embed_img_ind_[c] + ref_lat_ind_[c]);
        }
    }
    return true;
}

bool ClDitEngine::projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16) {
    if (fd_ < 0 || l_ref <= 0) return true;
    const int D = (int)hdr_.dim, RIC = (int)hdr_.ref_in_ch;
    std::vector<uint16_t> ref_h((size_t)l_ref * RIC);
    for (size_t i = 0; i < ref_h.size(); ++i) ref_h[i] = f32ToFp16(ref_tokens_f32[i]);
    out_fp16.resize((size_t)l_ref * D);
    CpuDitEngine::gemmFp16(ref_h.data(), ref_proj_w_.data(), ref_proj_b_.data(), out_fp16.data(), l_ref, D, RIC, D, 0, false);
    for (int t = 0; t < l_ref; ++t) {
        for (int c = 0; c < D; ++c) {
            out_fp16[(size_t)t * D + c] = f32ToFp16(fp16ToF32(out_fp16[(size_t)t * D + c]) + embed_img_ind_[c] + ref_lat_ind_[D + c]);
        }
    }
    return true;
}

void ClDitEngine::computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu) {
    const int D = (int)hdr_.dim, AD = (int)hdr_.adaln_dim;
    auto sin_f = buildSinusoidalEmbeddings(t_val, D);
    std::vector<uint16_t> t_sin(D), t_h1(D), t_cond(D);
    for (int i = 0; i < D; ++i) t_sin[i] = f32ToFp16(sin_f[i]);
    CpuDitEngine::gemmFp16(t_sin.data(), t_mlp_in_w_.data(), t_mlp_in_b_.data(), t_h1.data(), 1, D, D, D, 0, false);
    for (int i = 0; i < D; ++i) { float v = fp16ToF32(t_h1[i]); t_h1[i] = f32ToFp16(v / (1.0f + std::exp(-v))); }
    CpuDitEngine::gemmFp16(t_h1.data(), t_mlp_out_w_.data(), t_mlp_out_b_.data(), t_cond.data(), 1, D, D, D, 0, false);
    adaln_emb.resize(AD); final_silu.resize(AD);
    CpuDitEngine::gemmFp16(t_cond.data(), adaln_proj_w_.data(), adaln_proj_b_.data(), adaln_emb.data(), 1, AD, D, AD, 0, false);
    for (int i = 0; i < AD; ++i) {
        float v = fp16ToF32(adaln_emb[i]);
        float s1 = v / (1.0f + std::exp(-v));
        adaln_emb[i] = f32ToFp16(s1);
        final_silu[i] = f32ToFp16(s1 / (1.0f + std::exp(-s1)));
    }
}

bool ClDitEngine::runStep(const uint16_t* cond_h_fp16, int l_cond,
                          const float* z_img_f32, int l_img,
                          float t_val,
                          const float* rope_cos, const float* rope_sin,
                          std::vector<float>& velocity_f32,
                          StepTimings* timings,
                          std::function<void(int, int)> layer_cb) {
    if (!isLoaded()) return false;
    double t_start = nowMs();

    const int D = (int)hdr_.dim, H = (int)hdr_.heads, HD = (int)hdr_.head_dim;
    const int MLP = (int)hdr_.mlp_dim, AD = (int)hdr_.adaln_dim, IC = (int)hdr_.in_ch;
    const int L = l_cond + l_img;
    if (!ensureWorkBuffers(L)) return false;

    std::vector<uint16_t> adaln_emb, final_silu;
    computeTimestepCond(t_val, adaln_emb, final_silu);

    // Prepare H[L, D] host -> GPU
    std::vector<uint16_t> h_init((size_t)L * D);
    if (l_cond > 0) std::memcpy(h_init.data(), cond_h_fp16, (size_t)l_cond * D * 2);
    {
        std::vector<uint16_t> z_h((size_t)l_img * IC);
        for (size_t i = 0; i < z_h.size(); ++i) z_h[i] = f32ToFp16(z_img_f32[i]);
        uint16_t* h_img = h_init.data() + (size_t)l_cond * D;
        CpuDitEngine::gemmFp16(z_h.data(), input_proj_w_.data(), input_proj_b_.data(), h_img, l_img, D, IC, D, 0, false);
        for (int t = 0; t < l_img; ++t) {
            for (int c = 0; c < D; ++c) {
                h_img[(size_t)t * D + c] = f32ToFp16(fp16ToF32(h_img[(size_t)t * D + c]) + embed_img_ind_[D + c] + ref_lat_ind_[c]);
            }
        }
    }
    env_.api.clEnqueueWriteBuffer(env_.queue, buf_h_, CL_FALSE, 0, h_init.size() * 2, h_init.data(), 0, nullptr, nullptr);
    env_.api.clEnqueueWriteBuffer(env_.queue, buf_rope_cos_, CL_FALSE, 0, (size_t)L * (HD / 2) * 4, rope_cos, 0, nullptr, nullptr);
    env_.api.clEnqueueWriteBuffer(env_.queue, buf_rope_sin_, CL_FALSE, 0, (size_t)L * (HD / 2) * 4, rope_sin, 0, nullptr, nullptr);

    // Pre-compute AdaLN modulation for each layer directly from host staging (tiny 512->18432 Q4 matvec)
    // while RingStreamer streams layers asynchronously!
    ring_.beginPass((int)hdr_.num_layers);

    std::vector<uint8_t> adaln_q_tmp((size_t)(AD / 32) * (4 * D) * 16);
    std::vector<uint16_t> adaln_sm_tmp((size_t)(AD / 32) * (4 * D) * 2);
    std::vector<float> adaln_b_tmp(4 * D), mod_f32(4 * D);

    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        if (layer_cb) layer_cb((int)li, (int)hdr_.num_layers);

        // Compute AdaLN modulation on CPU (M=1 matvec takes <0.5 ms)
        off_t base_off = (off_t)(hdr_.layers_offset + (uint64_t)li * hdr_.layer_stride);
        preadAll(fd_, adaln_q_tmp.data(), adaln_q_tmp.size(), base_off + (off_t)hdr_.layer_offsets[L_ADALN_Q]);
        preadAll(fd_, adaln_sm_tmp.data(), adaln_sm_tmp.size() * 2, base_off + (off_t)hdr_.layer_offsets[L_ADALN_SM]);
        preadAll(fd_, adaln_b_tmp.data(), adaln_b_tmp.size() * 4, base_off + (off_t)hdr_.layer_offsets[L_ADALN_B]);
        CpuDitEngine::gemmQ4W4A16F32(adaln_emb.data(), adaln_q_tmp.data(), adaln_sm_tmp.data(),
                                     adaln_b_tmp.data(), mod_f32.data(), 1, 4 * D, AD);
        for (int c = 0; c < D; ++c) {
            mod_f32[D + c] = std::tanh(mod_f32[D + c]);
            mod_f32[3 * D + c] = std::tanh(mod_f32[3 * D + c]);
        }

        cl_mem lbuf = ring_.acquire((int)li);
        if (!lbuf) { ring_.endPass(); return false; }

        env_.api.clEnqueueWriteBuffer(env_.queue, buf_mod_, CL_FALSE, 0, mod_f32.size() * 4, mod_f32.data(), 0, nullptr, nullptr);

        const float eps = kBlockRmsEps;
        auto runRmsAda = [&](int nw_idx, uint32_t sc_off_f) {
            uint32_t nw_f = (uint32_t)(hdr_.layer_offsets[nw_idx] / 4);
            env_.api.clSetKernelArg(k_rms_ada_, 0, sizeof(cl_mem), &buf_h_);
            env_.api.clSetKernelArg(k_rms_ada_, 1, sizeof(cl_mem), &lbuf);
            env_.api.clSetKernelArg(k_rms_ada_, 2, sizeof(uint32_t), &nw_f);
            env_.api.clSetKernelArg(k_rms_ada_, 3, sizeof(cl_mem), &buf_mod_);
            env_.api.clSetKernelArg(k_rms_ada_, 4, sizeof(uint32_t), &sc_off_f);
            env_.api.clSetKernelArg(k_rms_ada_, 5, sizeof(cl_mem), &buf_xnorm_);
            env_.api.clSetKernelArg(k_rms_ada_, 6, sizeof(int), &L);
            env_.api.clSetKernelArg(k_rms_ada_, 7, sizeof(int), &D);
            env_.api.clSetKernelArg(k_rms_ada_, 8, sizeof(float), &eps);
            size_t g = (size_t)L * 256, l = 256;
            env_.api.clEnqueueNDRangeKernel(env_.queue, k_rms_ada_, 1, nullptr, &g, &l, 0, nullptr, nullptr);
        };
        auto runGateAdd = [&](int nw_idx, uint32_t tg_off_f) {
            uint32_t nw_f = (uint32_t)(hdr_.layer_offsets[nw_idx] / 4);
            env_.api.clSetKernelArg(k_rms_gate_add_, 0, sizeof(cl_mem), &buf_h_);
            env_.api.clSetKernelArg(k_rms_gate_add_, 1, sizeof(cl_mem), &buf_proj_);
            env_.api.clSetKernelArg(k_rms_gate_add_, 2, sizeof(cl_mem), &lbuf);
            env_.api.clSetKernelArg(k_rms_gate_add_, 3, sizeof(uint32_t), &nw_f);
            env_.api.clSetKernelArg(k_rms_gate_add_, 4, sizeof(cl_mem), &buf_mod_);
            env_.api.clSetKernelArg(k_rms_gate_add_, 5, sizeof(uint32_t), &tg_off_f);
            env_.api.clSetKernelArg(k_rms_gate_add_, 6, sizeof(int), &L);
            env_.api.clSetKernelArg(k_rms_gate_add_, 7, sizeof(int), &D);
            env_.api.clSetKernelArg(k_rms_gate_add_, 8, sizeof(float), &eps);
            size_t g = (size_t)L * 256, l = 256;
            env_.api.clEnqueueNDRangeKernel(env_.queue, k_rms_gate_add_, 1, nullptr, &g, &l, 0, nullptr, nullptr);
        };

        // 1. Attention
        runRmsAda(L_ATTN_NORM1, 0);
        runQ4Linear(buf_xnorm_, lbuf, hdr_.layer_offsets[L_QKV_Q], hdr_.layer_offsets[L_QKV_SM], buf_qkv_, L, 3 * D, D);
        if (hdr_.lora_rank > 0) {
            runLoRABranch(buf_xnorm_, lbuf, hdr_.layer_offsets[L_Q_LA], hdr_.layer_offsets[L_Q_LB], buf_qkv_, L, D, D, 3 * D, 0);
            runLoRABranch(buf_xnorm_, lbuf, hdr_.layer_offsets[L_K_LA], hdr_.layer_offsets[L_K_LB], buf_qkv_, L, D, D, 3 * D, D);
            runLoRABranch(buf_xnorm_, lbuf, hdr_.layer_offsets[L_V_LA], hdr_.layer_offsets[L_V_LB], buf_qkv_, L, D, D, 3 * D, 2 * D);
        }
        {
            uint32_t nq_f = (uint32_t)(hdr_.layer_offsets[L_NORM_Q] / 4);
            uint32_t nk_f = (uint32_t)(hdr_.layer_offsets[L_NORM_K] / 4);
            env_.api.clSetKernelArg(k_qk_rope_, 0, sizeof(cl_mem), &buf_qkv_);
            env_.api.clSetKernelArg(k_qk_rope_, 1, sizeof(cl_mem), &lbuf);
            env_.api.clSetKernelArg(k_qk_rope_, 2, sizeof(uint32_t), &nq_f);
            env_.api.clSetKernelArg(k_qk_rope_, 3, sizeof(cl_mem), &lbuf);
            env_.api.clSetKernelArg(k_qk_rope_, 4, sizeof(uint32_t), &nk_f);
            env_.api.clSetKernelArg(k_qk_rope_, 5, sizeof(cl_mem), &buf_rope_cos_);
            env_.api.clSetKernelArg(k_qk_rope_, 6, sizeof(cl_mem), &buf_rope_sin_);
            env_.api.clSetKernelArg(k_qk_rope_, 7, sizeof(int), &L);
            env_.api.clSetKernelArg(k_qk_rope_, 8, sizeof(int), &H);
            env_.api.clSetKernelArg(k_qk_rope_, 9, sizeof(float), &eps);
            size_t g = (size_t)L * H * 2 * 128, l = 128;
            env_.api.clEnqueueNDRangeKernel(env_.queue, k_qk_rope_, 1, nullptr, &g, &l, 0, nullptr, nullptr);
        }
        {
            env_.api.clSetKernelArg(k_flash_attn_, 0, sizeof(cl_mem), &buf_qkv_);
            env_.api.clSetKernelArg(k_flash_attn_, 1, sizeof(cl_mem), &buf_attn_);
            env_.api.clSetKernelArg(k_flash_attn_, 2, sizeof(int), &L);
            env_.api.clSetKernelArg(k_flash_attn_, 3, sizeof(int), &H);
            const int q_chunk = 2048;
            for (int qs = 0; qs < L; qs += q_chunk) {
                int qc = std::min(q_chunk, L - qs);
                env_.api.clSetKernelArg(k_flash_attn_, 4, sizeof(int), &qs);
                env_.api.clSetKernelArg(k_flash_attn_, 5, sizeof(int), &qc);
                size_t g[2] = { (size_t)H * 64, (size_t)((qc + 3) / 4) };
                size_t l[2] = { 64, 1 };
                env_.api.clEnqueueNDRangeKernel(env_.queue, k_flash_attn_, 2, nullptr, g, l, 0, nullptr, nullptr);
                if (L > q_chunk) env_.api.clFlush(env_.queue);
            }
        }
        runQ4Linear(buf_attn_, lbuf, hdr_.layer_offsets[L_O_Q], hdr_.layer_offsets[L_O_SM], buf_proj_, L, D, D);
        if (hdr_.lora_rank > 0) {
            runLoRABranch(buf_attn_, lbuf, hdr_.layer_offsets[L_O_LA], hdr_.layer_offsets[L_O_LB], buf_proj_, L, D, D, D, 0);
        }
        runGateAdd(L_ATTN_NORM2, (uint32_t)D);

        // 2. FFN
        runRmsAda(L_FFN_NORM1, (uint32_t)(2 * D));
        runQ4Linear(buf_xnorm_, lbuf, hdr_.layer_offsets[L_W13_Q], hdr_.layer_offsets[L_W13_SM], buf_w13_, L, 2 * MLP, D);
        {
            env_.api.clSetKernelArg(k_swiglu_, 0, sizeof(cl_mem), &buf_w13_);
            env_.api.clSetKernelArg(k_swiglu_, 1, sizeof(cl_mem), &buf_swiglu_);
            env_.api.clSetKernelArg(k_swiglu_, 2, sizeof(int), &L);
            env_.api.clSetKernelArg(k_swiglu_, 3, sizeof(int), &MLP);
            size_t g[2] = { roundUp((size_t)MLP, 16), roundUp((size_t)L, 4) };
            size_t l[2] = { 16, 4 };
            env_.api.clEnqueueNDRangeKernel(env_.queue, k_swiglu_, 2, nullptr, g, l, 0, nullptr, nullptr);
        }
        runQ4Linear(buf_swiglu_, lbuf, hdr_.layer_offsets[L_W2_Q], hdr_.layer_offsets[L_W2_SM], buf_proj_, L, D, MLP);
        runGateAdd(L_FFN_NORM2, (uint32_t)(3 * D));

        env_.api.clFinish(env_.queue);
        ring_.release((int)li);
    }
    ring_.endPass();

    // Read back image tokens h[l_cond .. L) and run Final LayerNorm + AdaLN + Linear on CPU
    std::vector<uint16_t> h_img((size_t)l_img * D);
    env_.api.clEnqueueReadBuffer(env_.queue, buf_h_, CL_TRUE, (size_t)l_cond * D * 2,
                                 h_img.size() * 2, h_img.data(), 0, nullptr, nullptr);

    std::vector<uint16_t> fin_scale_h(D);
    CpuDitEngine::gemmFp16(final_silu.data(), final_adaln_w_.data(), final_adaln_b_.data(), fin_scale_h.data(), 1, D, AD, D, 0, false);
    std::vector<float> fin_scale(D);
    for (int c = 0; c < D; ++c) fin_scale[c] = 1.0f + fp16ToF32(fin_scale_h[c]);

    std::vector<uint16_t> x_fin((size_t)l_img * D);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* hr = h_img.data() + (size_t)t * D;
        double mean = 0.0;
        for (int c = 0; c < D; ++c) mean += fp16ToF32(hr[c]);
        mean /= D;
        double var = 0.0;
        for (int c = 0; c < D; ++c) { double d = fp16ToF32(hr[c]) - mean; var += d * d; }
        float inv = 1.0f / std::sqrt((float)(var / D) + kCondFinalEps);
        uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int c = 0; c < D; ++c) xr[c] = f32ToFp16((fp16ToF32(hr[c]) - (float)mean) * inv * fin_scale[c]);
    }
    velocity_f32.resize((size_t)l_img * IC);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int n = 0; n < IC; ++n) {
            const uint16_t* wr = final_lin_w_.data() + (size_t)n * D;
            float acc = final_lin_b_[n];
            for (int k = 0; k < D; ++k) acc += fp16ToF32(xr[k]) * fp16ToF32(wr[k]);
            velocity_f32[(size_t)t * IC + n] = acc;
        }
    }

    if (timings) {
        timings->total_ms = nowMs() - t_start;
        timings->io_ms = ring_.totalIoMs();
        timings->compute_ms = std::max(0.0, timings->total_ms - timings->io_ms);
        readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

}  // namespace id46
