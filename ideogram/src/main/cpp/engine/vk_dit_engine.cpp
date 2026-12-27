#include "vk_dit_engine.h"
#include "vk_shaders_spv.h"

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

}  // namespace

bool VkDitEngine::readGlobal(int gidx, void* dst, size_t nbytes) {
    return preadAll(fd_, dst, nbytes, (off_t)(hdr_.global_offset + hdr_.global_offsets[gidx]));
}

bool VkDitEngine::buildPipelines() {
    bool ok =
        env_.createPipe(kSpv_gemm_q4_w4a16, sizeof(kSpv_gemm_q4_w4a16), 4, 20, p_gemm_q4_) &&
        env_.createPipe(kSpv_quant_x_i8_blk32, sizeof(kSpv_quant_x_i8_blk32), 3, 8, p_quant_x_) &&
        env_.createPipe(kSpv_gemm_fp16, sizeof(kSpv_gemm_fp16), 3, 28, p_gemm_fp16_) &&
        env_.createPipe(kSpv_rms_ada_norm, sizeof(kSpv_rms_ada_norm), 4, 20, p_rms_ada_) &&
        env_.createPipe(kSpv_rms_norm_gate_add, sizeof(kSpv_rms_norm_gate_add), 4, 20, p_rms_gate_) &&
        env_.createPipe(kSpv_qk_norm_rope_d256, sizeof(kSpv_qk_norm_rope_d256), 4, 20, p_qk_rope_) &&
        env_.createPipe(kSpv_flash_attn_d256, sizeof(kSpv_flash_attn_d256), 2, 8, p_flash_attn_) &&
        env_.createPipe(kSpv_swiglu_f16, sizeof(kSpv_swiglu_f16), 2, 8, p_swiglu_);
    if (!ok) return false;

    if (env_.has_int_dot_product) {
        if (env_.createPipe(kSpv_gemm_q4_w4a8_sdot, sizeof(kSpv_gemm_q4_w4a8_sdot), 5, 20, p_gemm_w4a8_)) {
            use_w4a8_ = true;
        }
    }
    return true;
}

bool VkDitEngine::load(const std::string& asft_path, bool verbose) {
    unload();
    if (!env_.init(verbose)) return false;
    if (!buildPipelines()) { unload(); return false; }

    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) { unload(); return false; }
    if (!preadAll(fd_, &hdr_, sizeof(FileHeader), 0) || std::memcmp(hdr_.magic, "ASFTID46", 8) != 0) {
        fprintf(stderr, "[VkDitEngine] invalid ASFTID46 header\n");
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
    if (!ok) { unload(); return false; }

    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!env_.createBuffer(hdr_.layer_stride, su, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, buf_layer_dev_) ||
        !env_.createBuffer(hdr_.layer_stride, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf_layer_stage_)) {
        unload();
        return false;
    }
    if (verbose) {
        printf("[VkDitEngine] Ready on %s (W4A8 dp4a=%d, %u layers, %.1f MiB/layer)\n",
               env_.device_name.c_str(), use_w4a8_ ? 1 : 0, hdr_.num_layers, hdr_.layer_stride / 1048576.0);
    }
    return true;
}

void VkDitEngine::releaseWorkBuffers() {
    env_.destroyBuffer(buf_h_); env_.destroyBuffer(buf_xnorm_); env_.destroyBuffer(buf_qkv_);
    env_.destroyBuffer(buf_attn_); env_.destroyBuffer(buf_proj_); env_.destroyBuffer(buf_w13_);
    env_.destroyBuffer(buf_swiglu_); env_.destroyBuffer(buf_lora_);
    env_.destroyBuffer(buf_xq_); env_.destroyBuffer(buf_xmeta_);
    env_.destroyBuffer(buf_mod_); env_.destroyBuffer(buf_rope_cos_); env_.destroyBuffer(buf_rope_sin_);
    env_.destroyBuffer(buf_stage_);
    max_L_ = 0;
}

void VkDitEngine::unload() {
    releaseWorkBuffers();
    env_.destroyBuffer(buf_layer_dev_);
    env_.destroyBuffer(buf_layer_stage_);
    env_.destroyPipe(p_gemm_q4_); env_.destroyPipe(p_quant_x_); env_.destroyPipe(p_gemm_w4a8_);
    env_.destroyPipe(p_gemm_fp16_); env_.destroyPipe(p_rms_ada_); env_.destroyPipe(p_rms_gate_);
    env_.destroyPipe(p_qk_rope_); env_.destroyPipe(p_flash_attn_); env_.destroyPipe(p_swiglu_);
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    env_.destroy();
}

bool VkDitEngine::ensureWorkBuffers(int L) {
    if (L <= max_L_) return true;
    releaseWorkBuffers();
    const size_t D = hdr_.dim, MLP = hdr_.mlp_dim, HD = hdr_.head_dim, R = std::max(1u, hdr_.lora_rank);
    const size_t maxK = std::max(D, MLP);
    VkBufferUsageFlags su = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkMemoryPropertyFlags dl = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool ok =
        env_.createBuffer((size_t)L * D * 2, su, dl, buf_h_) &&
        env_.createBuffer((size_t)L * D * 2, su, dl, buf_xnorm_) &&
        env_.createBuffer((size_t)L * 3 * D * 2, su, dl, buf_qkv_) &&
        env_.createBuffer((size_t)L * D * 2, su, dl, buf_attn_) &&
        env_.createBuffer((size_t)L * D * 2, su, dl, buf_proj_) &&
        env_.createBuffer((size_t)L * 2 * MLP * 2, su, dl, buf_w13_) &&
        env_.createBuffer((size_t)L * MLP * 2, su, dl, buf_swiglu_) &&
        env_.createBuffer((size_t)L * R * 2, su, dl, buf_lora_) &&
        env_.createBuffer((size_t)L * maxK, su, dl, buf_xq_) &&
        env_.createBuffer((size_t)L * (maxK / 32) * 8, su, dl, buf_xmeta_) &&
        env_.createBuffer(4 * D * 4, su, dl, buf_mod_) &&
        env_.createBuffer((size_t)L * (HD / 2) * 4, su, dl, buf_rope_cos_) &&
        env_.createBuffer((size_t)L * (HD / 2) * 4, su, dl, buf_rope_sin_) &&
        env_.createBuffer(std::max((size_t)L * D * 2, (size_t)4 * D * 4),
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hv, buf_stage_);
    if (!ok) { releaseWorkBuffers(); return false; }
    max_L_ = L;
    return true;
}

void VkDitEngine::cmdQ4Linear(VkBufferObj& X, VkBufferObj& lbuf, uint64_t q_off, uint64_t sm_off,
                              VkBufferObj& Y, int M, int N, int K) {
    struct PC { uint32_t q_u4; uint32_t sm_h2; int M; int N; int K; };
    PC pc = { (uint32_t)(q_off / 16), (uint32_t)(sm_off / 4), M, N, K };
    if (use_w4a8_) {
        struct QPC { int M; int K; } qpc = { M, K };
        VkBuffer qb[3] = { X.buffer, buf_xq_.buffer, buf_xmeta_.buffer };
        VkDeviceSize qs[3] = { X.size, buf_xq_.size, buf_xmeta_.size };
        VkDescriptorSet qds = env_.bindBuffers(p_quant_x_, qb, qs);
        env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_x_.pipeline);
        env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_x_.layout, 0, 1, &qds, 0, nullptr);
        env_.api.vkCmdPushConstants(env_.cmd, p_quant_x_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
        env_.api.vkCmdDispatch(env_.cmd, (uint32_t)(K / 32), (uint32_t)M, 1);
        env_.barrierCompute();

        VkBuffer gb[5] = { buf_xq_.buffer, buf_xmeta_.buffer, lbuf.buffer, lbuf.buffer, Y.buffer };
        VkDeviceSize gs[5] = { buf_xq_.size, buf_xmeta_.size, lbuf.size, lbuf.size, Y.size };
        VkDescriptorSet gds = env_.bindBuffers(p_gemm_w4a8_, gb, gs);
        env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_w4a8_.pipeline);
        env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_w4a8_.layout, 0, 1, &gds, 0, nullptr);
        env_.api.vkCmdPushConstants(env_.cmd, p_gemm_w4a8_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        env_.api.vkCmdDispatch(env_.cmd, (uint32_t)((N + 31) / 32), (uint32_t)((M + 1) / 2), 1);
    } else {
        VkBuffer gb[4] = { X.buffer, lbuf.buffer, lbuf.buffer, Y.buffer };
        VkDeviceSize gs[4] = { X.size, lbuf.size, lbuf.size, Y.size };
        VkDescriptorSet gds = env_.bindBuffers(p_gemm_q4_, gb, gs);
        env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_q4_.pipeline);
        env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_q4_.layout, 0, 1, &gds, 0, nullptr);
        env_.api.vkCmdPushConstants(env_.cmd, p_gemm_q4_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        env_.api.vkCmdDispatch(env_.cmd, (uint32_t)((N + 31) / 32), (uint32_t)((M + 1) / 2), 1);
    }
    env_.barrierCompute();
}

void VkDitEngine::cmdFp16Linear(VkBufferObj& X, VkBufferObj& wbuf, uint64_t w_off, VkBufferObj& Y,
                                int M, int N, int K, int y_stride, int y_col_off, bool add_to_y) {
    struct PC { uint32_t w_h; int M; int N; int K; int ys; int yc; int add; };
    PC pc = { (uint32_t)(w_off / 2), M, N, K, y_stride, y_col_off, add_to_y ? 1 : 0 };
    VkBuffer b[3] = { X.buffer, wbuf.buffer, Y.buffer };
    VkDeviceSize s[3] = { X.size, wbuf.size, Y.size };
    VkDescriptorSet ds = env_.bindBuffers(p_gemm_fp16_, b, s);
    env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_fp16_.pipeline);
    env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_fp16_.layout, 0, 1, &ds, 0, nullptr);
    env_.api.vkCmdPushConstants(env_.cmd, p_gemm_fp16_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    env_.api.vkCmdDispatch(env_.cmd, (uint32_t)((N + 15) / 16), (uint32_t)((M + 3) / 4), 1);
    env_.barrierCompute();
}

void VkDitEngine::cmdLoRABranch(VkBufferObj& X, VkBufferObj& lbuf, uint64_t la_off, uint64_t lb_off,
                                VkBufferObj& Y, int M, int N, int K, int y_stride, int y_col_off) {
    int R = (int)hdr_.lora_rank;
    if (R <= 0) return;
    cmdFp16Linear(X, lbuf, la_off, buf_lora_, M, R, K, R, 0, false);
    cmdFp16Linear(buf_lora_, lbuf, lb_off, Y, M, N, R, y_stride, y_col_off, true);
}

bool VkDitEngine::projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16) {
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

bool VkDitEngine::projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16) {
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

void VkDitEngine::computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu) {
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

bool VkDitEngine::runStep(const uint16_t* cond_h_fp16, int l_cond,
                          const float* z_img_f32, int l_img,
                          float t_val,
                          const float* rope_cos, const float* rope_sin,
                          std::vector<float>& velocity_f32,
                          StepTimings* timings,
                          std::function<void(int, int)> layer_cb) {
    if (!isLoaded()) return false;
    double t_start = nowMs();
    double io_ms = 0.0;

    const int D = (int)hdr_.dim, H = (int)hdr_.heads, HD = (int)hdr_.head_dim;
    const int MLP = (int)hdr_.mlp_dim, AD = (int)hdr_.adaln_dim, IC = (int)hdr_.in_ch;
    const int L = l_cond + l_img;
    if (!ensureWorkBuffers(L)) return false;

    std::vector<uint16_t> adaln_emb, final_silu;
    computeTimestepCond(t_val, adaln_emb, final_silu);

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
    env_.uploadBuffer(buf_h_, h_init.data(), h_init.size() * 2, &buf_stage_);
    env_.uploadBuffer(buf_rope_cos_, rope_cos, (size_t)L * (HD / 2) * 4, &buf_stage_);
    env_.uploadBuffer(buf_rope_sin_, rope_sin, (size_t)L * (HD / 2) * 4, &buf_stage_);

    std::vector<float> mod_f32(4 * D);
    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        if (layer_cb) layer_cb((int)li, (int)hdr_.num_layers);

        double ti0 = nowMs();
        off_t loff = (off_t)(hdr_.layers_offset + (uint64_t)li * hdr_.layer_stride);
        if (!preadAll(fd_, buf_layer_stage_.mapped, hdr_.layer_stride, loff)) return false;
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, loff, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
        io_ms += nowMs() - ti0;

        // Compute AdaLN modulation directly from mapped staging memory
        const uint8_t* lbase = (const uint8_t*)buf_layer_stage_.mapped;
        CpuDitEngine::gemmQ4W4A16F32(adaln_emb.data(),
                                     lbase + hdr_.layer_offsets[L_ADALN_Q],
                                     (const uint16_t*)(lbase + hdr_.layer_offsets[L_ADALN_SM]),
                                     (const float*)(lbase + hdr_.layer_offsets[L_ADALN_B]),
                                     mod_f32.data(), 1, 4 * D, AD);
        for (int c = 0; c < D; ++c) {
            mod_f32[D + c] = std::tanh(mod_f32[D + c]);
            mod_f32[3 * D + c] = std::tanh(mod_f32[3 * D + c]);
        }
        env_.uploadBuffer(buf_mod_, mod_f32.data(), mod_f32.size() * 4, &buf_stage_);

        env_.api.vkResetDescriptorPool(env_.device, env_.desc_pool, 0);
        if (!env_.beginCmd()) return false;

        // Copy layer staging -> device local
        VkBufferCopy reg{0, 0, hdr_.layer_stride};
        env_.api.vkCmdCopyBuffer(env_.cmd, buf_layer_stage_.buffer, buf_layer_dev_.buffer, 1, &reg);
        env_.barrierCompute();

        auto cmdRmsAda = [&](int nw_idx, uint32_t sc_off_f) {
            struct PC { uint32_t nw; uint32_t sc; int M; int D; float eps; };
            PC pc = { (uint32_t)(hdr_.layer_offsets[nw_idx] / 4), sc_off_f, L, D, kBlockRmsEps };
            VkBuffer b[4] = { buf_h_.buffer, buf_layer_dev_.buffer, buf_mod_.buffer, buf_xnorm_.buffer };
            VkDeviceSize s[4] = { buf_h_.size, buf_layer_dev_.size, buf_mod_.size, buf_xnorm_.size };
            VkDescriptorSet ds = env_.bindBuffers(p_rms_ada_, b, s);
            env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_ada_.pipeline);
            env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_ada_.layout, 0, 1, &ds, 0, nullptr);
            env_.api.vkCmdPushConstants(env_.cmd, p_rms_ada_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            env_.api.vkCmdDispatch(env_.cmd, (uint32_t)L, 1, 1);
            env_.barrierCompute();
        };
        auto cmdGateAdd = [&](int nw_idx, uint32_t tg_off_f) {
            struct PC { uint32_t nw; uint32_t tg; int M; int D; float eps; };
            PC pc = { (uint32_t)(hdr_.layer_offsets[nw_idx] / 4), tg_off_f, L, D, kBlockRmsEps };
            VkBuffer b[4] = { buf_h_.buffer, buf_proj_.buffer, buf_layer_dev_.buffer, buf_mod_.buffer };
            VkDeviceSize s[4] = { buf_h_.size, buf_proj_.size, buf_layer_dev_.size, buf_mod_.size };
            VkDescriptorSet ds = env_.bindBuffers(p_rms_gate_, b, s);
            env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_gate_.pipeline);
            env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_gate_.layout, 0, 1, &ds, 0, nullptr);
            env_.api.vkCmdPushConstants(env_.cmd, p_rms_gate_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            env_.api.vkCmdDispatch(env_.cmd, (uint32_t)L, 1, 1);
            env_.barrierCompute();
        };

        // 1. Attention
        cmdRmsAda(L_ATTN_NORM1, 0);
        cmdQ4Linear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_QKV_Q], hdr_.layer_offsets[L_QKV_SM], buf_qkv_, L, 3 * D, D);
        if (hdr_.lora_rank > 0) {
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_Q_LA], hdr_.layer_offsets[L_Q_LB], buf_qkv_, L, D, D, 3 * D, 0);
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_K_LA], hdr_.layer_offsets[L_K_LB], buf_qkv_, L, D, D, 3 * D, D);
            cmdLoRABranch(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_V_LA], hdr_.layer_offsets[L_V_LB], buf_qkv_, L, D, D, 3 * D, 2 * D);
        }
        {
            struct PC { uint32_t nq; uint32_t nk; int L; int H; float eps; };
            PC pc = { (uint32_t)(hdr_.layer_offsets[L_NORM_Q] / 4), (uint32_t)(hdr_.layer_offsets[L_NORM_K] / 4), L, H, kBlockRmsEps };
            VkBuffer b[4] = { buf_qkv_.buffer, buf_layer_dev_.buffer, buf_rope_cos_.buffer, buf_rope_sin_.buffer };
            VkDeviceSize s[4] = { buf_qkv_.size, buf_layer_dev_.size, buf_rope_cos_.size, buf_rope_sin_.size };
            VkDescriptorSet ds = env_.bindBuffers(p_qk_rope_, b, s);
            env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope_.pipeline);
            env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qk_rope_.layout, 0, 1, &ds, 0, nullptr);
            env_.api.vkCmdPushConstants(env_.cmd, p_qk_rope_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            env_.api.vkCmdDispatch(env_.cmd, (uint32_t)(L * H * 2), 1, 1);
            env_.barrierCompute();
        }
        {
            struct PC { int L; int H; } pc = { L, H };
            VkBuffer b[2] = { buf_qkv_.buffer, buf_attn_.buffer };
            VkDeviceSize s[2] = { buf_qkv_.size, buf_attn_.size };
            VkDescriptorSet ds = env_.bindBuffers(p_flash_attn_, b, s);
            env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_flash_attn_.pipeline);
            env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_flash_attn_.layout, 0, 1, &ds, 0, nullptr);
            env_.api.vkCmdPushConstants(env_.cmd, p_flash_attn_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            env_.api.vkCmdDispatch(env_.cmd, (uint32_t)H, (uint32_t)L, 1);
            env_.barrierCompute();
        }
        cmdQ4Linear(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_O_Q], hdr_.layer_offsets[L_O_SM], buf_proj_, L, D, D);
        if (hdr_.lora_rank > 0) {
            cmdLoRABranch(buf_attn_, buf_layer_dev_, hdr_.layer_offsets[L_O_LA], hdr_.layer_offsets[L_O_LB], buf_proj_, L, D, D, D, 0);
        }
        cmdGateAdd(L_ATTN_NORM2, (uint32_t)D);

        // 2. FFN
        cmdRmsAda(L_FFN_NORM1, (uint32_t)(2 * D));
        cmdQ4Linear(buf_xnorm_, buf_layer_dev_, hdr_.layer_offsets[L_W13_Q], hdr_.layer_offsets[L_W13_SM], buf_w13_, L, 2 * MLP, D);
        {
            struct PC { int M; int MLP; } pc = { L, MLP };
            VkBuffer b[2] = { buf_w13_.buffer, buf_swiglu_.buffer };
            VkDeviceSize s[2] = { buf_w13_.size, buf_swiglu_.size };
            VkDescriptorSet ds = env_.bindBuffers(p_swiglu_, b, s);
            env_.api.vkCmdBindPipeline(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_.pipeline);
            env_.api.vkCmdBindDescriptorSets(env_.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_swiglu_.layout, 0, 1, &ds, 0, nullptr);
            env_.api.vkCmdPushConstants(env_.cmd, p_swiglu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            env_.api.vkCmdDispatch(env_.cmd, (uint32_t)((MLP + 15) / 16), (uint32_t)((L + 3) / 4), 1);
            env_.barrierCompute();
        }
        cmdQ4Linear(buf_swiglu_, buf_layer_dev_, hdr_.layer_offsets[L_W2_Q], hdr_.layer_offsets[L_W2_SM], buf_proj_, L, D, MLP);
        cmdGateAdd(L_FFN_NORM2, (uint32_t)(3 * D));

        if (!env_.submitAndWait()) return false;
    }

    // Download H -> final LayerNorm + Linear
    std::vector<uint16_t> h_all((size_t)L * D);
    env_.downloadBuffer(buf_h_, h_all.data(), h_all.size() * 2, &buf_stage_);

    std::vector<uint16_t> fin_scale_h(D);
    CpuDitEngine::gemmFp16(final_silu.data(), final_adaln_w_.data(), final_adaln_b_.data(), fin_scale_h.data(), 1, D, AD, D, 0, false);
    std::vector<float> fin_scale(D);
    for (int c = 0; c < D; ++c) fin_scale[c] = 1.0f + fp16ToF32(fin_scale_h[c]);

    std::vector<uint16_t> x_fin((size_t)l_img * D);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* hr = h_all.data() + (size_t)(l_cond + t) * D;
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
        timings->io_ms = io_ms;
        timings->compute_ms = std::max(0.0, timings->total_ms - io_ms);
        readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

}  // namespace id46
