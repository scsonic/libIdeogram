#include "cpu_dit_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define ID46_HAVE_NEON_FP16 1
#else
#define ID46_HAVE_NEON_FP16 0
#endif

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

static int resolveThreads(int req) {
    if (req > 0) return req;
    int hw = (int)std::thread::hardware_concurrency();
    return std::max(1, std::min(hw > 0 ? hw : 4, 8));
}

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void parallelFor(int total, int threads, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    int nt = std::min(resolveThreads(threads), total);
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nt - 1);
    int chunk = (total + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int s = t * chunk;
        int e = std::min(total, s + chunk);
        if (s < e) pool.emplace_back(fn, s, e);
    }
    fn(0, std::min(total, chunk));
    for (auto& th : pool) th.join();
}

}  // namespace

void CpuDitEngine::gemmQ4W4A16(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                               uint16_t* Y_fp16, int M, int N, int K, int threads) {
    const int nblocks = K / 32;
    // Pre-convert X to float32 + per-block sums once (tiny memory, huge speedup)
    std::vector<float> Xf((size_t)M * K);
    std::vector<float> Xsum((size_t)M * nblocks);
    parallelFor(M, threads, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const uint16_t* xr = X_fp16 + (size_t)m * K;
            float* xf = Xf.data() + (size_t)m * K;
            for (int kb = 0; kb < nblocks; ++kb) {
                float s = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = fp16ToF32(xr[kb * 32 + i]);
                    xf[kb * 32 + i] = v;
                    s += v;
                }
                Xsum[(size_t)m * nblocks + kb] = s;
            }
        }
    });

    parallelFor(N, threads, [&](int n0, int n1) {
        std::vector<float> acc(M);
        for (int n = n0; n < n1; ++n) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int kb = 0; kb < nblocks; ++kb) {
                size_t idx = (size_t)kb * N + n;
                const uint8_t* qp = Wq + idx * 16;
                float sc = fp16ToF32(Wsm[2 * idx + 0]);
                float mn = fp16ToF32(Wsm[2 * idx + 1]);
                float qf[32];
                for (int b = 0; b < 16; ++b) {
                    qf[2 * b + 0] = (float)(qp[b] & 0xFu);
                    qf[2 * b + 1] = (float)(qp[b] >> 4);
                }
#if ID46_HAVE_NEON_FP16
                float32x4_t w0 = vld1q_f32(qf + 0),  w1 = vld1q_f32(qf + 4);
                float32x4_t w2 = vld1q_f32(qf + 8),  w3 = vld1q_f32(qf + 12);
                float32x4_t w4 = vld1q_f32(qf + 16), w5 = vld1q_f32(qf + 20);
                float32x4_t w6 = vld1q_f32(qf + 24), w7 = vld1q_f32(qf + 28);
                for (int m = 0; m < M; ++m) {
                    const float* xr = Xf.data() + (size_t)m * K + kb * 32;
                    float32x4_t a0 = vmulq_f32(vld1q_f32(xr + 0), w0);
                    float32x4_t a1 = vmulq_f32(vld1q_f32(xr + 4), w1);
                    a0 = vfmaq_f32(a0, vld1q_f32(xr + 8),  w2);
                    a1 = vfmaq_f32(a1, vld1q_f32(xr + 12), w3);
                    a0 = vfmaq_f32(a0, vld1q_f32(xr + 16), w4);
                    a1 = vfmaq_f32(a1, vld1q_f32(xr + 20), w5);
                    a0 = vfmaq_f32(a0, vld1q_f32(xr + 24), w6);
                    a1 = vfmaq_f32(a1, vld1q_f32(xr + 28), w7);
                    float dot = vaddvq_f32(vaddq_f32(a0, a1));
                    acc[m] += sc * dot - mn * Xsum[(size_t)m * nblocks + kb];
                }
#else
                for (int m = 0; m < M; ++m) {
                    const float* xr = Xf.data() + (size_t)m * K + kb * 32;
                    float dot = 0.0f;
                    for (int i = 0; i < 32; ++i) dot += xr[i] * qf[i];
                    acc[m] += sc * dot - mn * Xsum[(size_t)m * nblocks + kb];
                }
#endif
            }
            for (int m = 0; m < M; ++m) {
                Y_fp16[(size_t)m * N + n] = f32ToFp16(acc[m]);
            }
        }
    });
}

void CpuDitEngine::gemmQ4W4A16F32(const uint16_t* X_fp16, const uint8_t* Wq, const uint16_t* Wsm,
                                  const float* bias_f32, float* Y_f32, int M, int N, int K, int threads) {
    const int nblocks = K / 32;
    std::vector<float> Xf((size_t)M * K);
    std::vector<float> Xsum((size_t)M * nblocks);
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = X_fp16 + (size_t)m * K;
        float* xf = Xf.data() + (size_t)m * K;
        for (int kb = 0; kb < nblocks; ++kb) {
            float s = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = fp16ToF32(xr[kb * 32 + i]);
                xf[kb * 32 + i] = v;
                s += v;
            }
            Xsum[(size_t)m * nblocks + kb] = s;
        }
    }
    parallelFor(N, threads, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            float b = bias_f32 ? bias_f32[n] : 0.0f;
            for (int m = 0; m < M; ++m) Y_f32[(size_t)m * N + n] = b;
            for (int kb = 0; kb < nblocks; ++kb) {
                size_t idx = (size_t)kb * N + n;
                const uint8_t* qp = Wq + idx * 16;
                float sc = fp16ToF32(Wsm[2 * idx + 0]);
                float mn = fp16ToF32(Wsm[2 * idx + 1]);
                float qf[32];
                for (int b0 = 0; b0 < 16; ++b0) {
                    qf[2 * b0 + 0] = (float)(qp[b0] & 0xFu);
                    qf[2 * b0 + 1] = (float)(qp[b0] >> 4);
                }
                for (int m = 0; m < M; ++m) {
                    const float* xr = Xf.data() + (size_t)m * K + kb * 32;
                    float dot = 0.0f;
                    for (int i = 0; i < 32; ++i) dot += xr[i] * qf[i];
                    Y_f32[(size_t)m * N + n] += sc * dot - mn * Xsum[(size_t)m * nblocks + kb];
                }
            }
        }
    });
}

void CpuDitEngine::gemmFp16(const uint16_t* X, const uint16_t* W, const float* bias_f32,
                            uint16_t* Y, int M, int N, int K, int y_stride, int y_col_off, bool add_to_y, int threads) {
    parallelFor(M, threads, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const uint16_t* xr = X + (size_t)m * K;
            for (int n = 0; n < N; ++n) {
                const uint16_t* wr = W + (size_t)n * K;
                float acc = bias_f32 ? bias_f32[n] : 0.0f;
                for (int k = 0; k < K; ++k) acc += fp16ToF32(xr[k]) * fp16ToF32(wr[k]);
                size_t yidx = (size_t)m * y_stride + y_col_off + n;
                if (add_to_y) acc += fp16ToF32(Y[yidx]);
                Y[yidx] = f32ToFp16(acc);
            }
        }
    });
}

bool CpuDitEngine::readGlobal(int gidx, void* dst, size_t nbytes) {
    off_t off = (off_t)(hdr_.global_offset + hdr_.global_offsets[gidx]);
    return preadAll(fd_, dst, nbytes, off);
}

bool CpuDitEngine::load(const std::string& asft_path, bool verbose) {
    unload();
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[CpuDitEngine] failed to open %s\n", asft_path.c_str());
        return false;
    }
    if (!preadAll(fd_, &hdr_, sizeof(FileHeader), 0) || std::memcmp(hdr_.magic, "ASFTID46", 8) != 0) {
        fprintf(stderr, "[CpuDitEngine] invalid ASFTID46 header in %s\n", asft_path.c_str());
        unload();
        return false;
    }

    const int D = (int)hdr_.dim;
    const int AD = (int)hdr_.adaln_dim;
    const int IC = (int)hdr_.in_ch;
    const int RIC = (int)hdr_.ref_in_ch;

    embed_img_ind_.resize(2 * D);
    ref_lat_ind_.resize(2 * D);
    input_proj_w_.resize((size_t)D * IC);
    input_proj_b_.resize(D);
    ref_proj_w_.resize((size_t)D * RIC);
    ref_proj_b_.resize(D);
    t_mlp_in_w_.resize((size_t)D * D);
    t_mlp_in_b_.resize(D);
    t_mlp_out_w_.resize((size_t)D * D);
    t_mlp_out_b_.resize(D);
    adaln_proj_w_.resize((size_t)AD * D);
    adaln_proj_b_.resize(AD);
    final_adaln_w_.resize((size_t)D * AD);
    final_adaln_b_.resize(D);
    final_lin_w_.resize((size_t)IC * D);
    final_lin_b_.resize(IC);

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
    if (!ok) {
        unload();
        return false;
    }
    if (verbose) {
        printf("[CpuDitEngine] Loaded %s (%u layers, dim=%u, heads=%u, d=%u, lora_r=%u)\n",
               asft_path.c_str(), hdr_.num_layers, hdr_.dim, hdr_.heads, hdr_.head_dim, hdr_.lora_rank);
    }
    return true;
}

void CpuDitEngine::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
}

bool CpuDitEngine::projectTextCond(const float* llm_feats_f32, int l_text, std::vector<uint16_t>& out_fp16) {
    if (fd_ < 0) return false;
    const int D = (int)hdr_.dim;
    const int F = (int)hdr_.llm_feat_dim;  // 53248

    std::vector<float> norm_w(F);
    std::vector<float> proj_b(D);
    const size_t q_bytes = (size_t)(F / 32) * D * 16;
    const size_t sm_bytes = (size_t)(F / 32) * D * 4;
    std::vector<uint8_t> proj_q(q_bytes);
    std::vector<uint16_t> proj_sm(sm_bytes / 2);

    if (!readGlobal(G_LLM_COND_NORM, norm_w.data(), F * 4) ||
        !readGlobal(G_LLM_COND_PROJ_B, proj_b.data(), D * 4) ||
        !readGlobal(G_LLM_COND_PROJ_Q, proj_q.data(), q_bytes) ||
        !readGlobal(G_LLM_COND_PROJ_SM, proj_sm.data(), sm_bytes)) {
        return false;
    }
#if defined(__linux__) || defined(__ANDROID__)
    posix_fadvise(fd_, (off_t)(hdr_.global_offset + hdr_.global_offsets[G_LLM_COND_PROJ_Q]),
                  (off_t)(q_bytes + sm_bytes), POSIX_FADV_DONTNEED);
#endif

    // RMSNorm [l_text, F] -> fp16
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
    gemmQ4W4A16F32(normed.data(), proj_q.data(), proj_sm.data(), proj_b.data(), proj_out.data(), l_text, D, F);

    out_fp16.resize((size_t)l_text * D);
    for (int t = 0; t < l_text; ++t) {
        for (int c = 0; c < D; ++c) {
            float v = proj_out[(size_t)t * D + c] + embed_img_ind_[c] + ref_lat_ind_[c];
            out_fp16[(size_t)t * D + c] = f32ToFp16(v);
        }
    }
    return true;
}

bool CpuDitEngine::projectRefCond(const float* ref_tokens_f32, int l_ref, std::vector<uint16_t>& out_fp16) {
    if (fd_ < 0 || l_ref <= 0) return true;
    const int D = (int)hdr_.dim;
    const int RIC = (int)hdr_.ref_in_ch;
    std::vector<uint16_t> ref_h((size_t)l_ref * RIC);
    for (size_t i = 0; i < ref_h.size(); ++i) ref_h[i] = f32ToFp16(ref_tokens_f32[i]);
    out_fp16.resize((size_t)l_ref * D);
    gemmFp16(ref_h.data(), ref_proj_w_.data(), ref_proj_b_.data(), out_fp16.data(), l_ref, D, RIC, D, 0, false);
    for (int t = 0; t < l_ref; ++t) {
        for (int c = 0; c < D; ++c) {
            float v = fp16ToF32(out_fp16[(size_t)t * D + c]) + embed_img_ind_[c] + ref_lat_ind_[D + c];
            out_fp16[(size_t)t * D + c] = f32ToFp16(v);
        }
    }
    return true;
}

void CpuDitEngine::computeTimestepCond(float t_val, std::vector<uint16_t>& adaln_emb, std::vector<uint16_t>& final_silu) {
    const int D = (int)hdr_.dim;
    const int AD = (int)hdr_.adaln_dim;
    auto sin_f = buildSinusoidalEmbeddings(t_val, D);
    std::vector<uint16_t> t_sin(D), t_h1(D), t_cond(D);
    for (int i = 0; i < D; ++i) t_sin[i] = f32ToFp16(sin_f[i]);
    gemmFp16(t_sin.data(), t_mlp_in_w_.data(), t_mlp_in_b_.data(), t_h1.data(), 1, D, D, D, 0, false);
    for (int i = 0; i < D; ++i) {
        float v = fp16ToF32(t_h1[i]);
        t_h1[i] = f32ToFp16(v / (1.0f + std::exp(-v)));
    }
    gemmFp16(t_h1.data(), t_mlp_out_w_.data(), t_mlp_out_b_.data(), t_cond.data(), 1, D, D, D, 0, false);
    adaln_emb.resize(AD);
    final_silu.resize(AD);
    gemmFp16(t_cond.data(), adaln_proj_w_.data(), adaln_proj_b_.data(), adaln_emb.data(), 1, AD, D, AD, 0, false);
    for (int i = 0; i < AD; ++i) {
        float v = fp16ToF32(adaln_emb[i]);
        float s1 = v / (1.0f + std::exp(-v));
        float s2 = s1 / (1.0f + std::exp(-s1));
        adaln_emb[i] = f32ToFp16(s1);
        final_silu[i] = f32ToFp16(s2);
    }
}

bool CpuDitEngine::runStep(const uint16_t* cond_h_fp16, int l_cond,
                           const float* z_img_f32, int l_img,
                           float t_val,
                           const float* rope_cos, const float* rope_sin,
                           std::vector<float>& velocity_f32,
                           StepTimings* timings,
                           std::function<void(int, int)> layer_cb) {
    if (fd_ < 0) return false;
    double t_start = nowMs();
    double io_ms = 0.0;

    const int D = (int)hdr_.dim;
    const int H = (int)hdr_.heads;
    const int HD = (int)hdr_.head_dim;
    const int MLP = (int)hdr_.mlp_dim;
    const int AD = (int)hdr_.adaln_dim;
    const int IC = (int)hdr_.in_ch;
    const int R = (int)hdr_.lora_rank;
    const int L = l_cond + l_img;

    std::vector<uint16_t> adaln_emb, final_silu;
    computeTimestepCond(t_val, adaln_emb, final_silu);

    // Build H[L, D] = [cond_h | input_proj(z_img) + embed_img_ind[1] + ref_lat_ind[0]]
    std::vector<uint16_t> h((size_t)L * D);
    if (l_cond > 0) std::memcpy(h.data(), cond_h_fp16, (size_t)l_cond * D * 2);
    {
        std::vector<uint16_t> z_h((size_t)l_img * IC);
        for (size_t i = 0; i < z_h.size(); ++i) z_h[i] = f32ToFp16(z_img_f32[i]);
        uint16_t* h_img = h.data() + (size_t)l_cond * D;
        gemmFp16(z_h.data(), input_proj_w_.data(), input_proj_b_.data(), h_img, l_img, D, IC, D, 0, false);
        for (int t = 0; t < l_img; ++t) {
            for (int c = 0; c < D; ++c) {
                float v = fp16ToF32(h_img[(size_t)t * D + c]) + embed_img_ind_[D + c] + ref_lat_ind_[c];
                h_img[(size_t)t * D + c] = f32ToFp16(v);
            }
        }
    }

    std::vector<uint8_t> lbuf(hdr_.layer_stride);
    std::vector<uint16_t> x_norm((size_t)L * D);
    std::vector<uint16_t> qkv((size_t)L * 3 * D);
    std::vector<uint16_t> attn_out((size_t)L * D);
    std::vector<uint16_t> proj_out((size_t)L * D);
    std::vector<uint16_t> w13((size_t)L * 2 * MLP);
    std::vector<uint16_t> swiglu((size_t)L * MLP);
    std::vector<uint16_t> lora_tmp((size_t)L * std::max(1, R));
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

        // 1. AdaLN modulation
        gemmQ4W4A16F32(adaln_emb.data(), ptr(L_ADALN_Q), (const uint16_t*)ptr(L_ADALN_SM),
                       (const float*)ptr(L_ADALN_B), mod.data(), 1, 4 * D, AD);
        const float* scale_msa = mod.data() + 0 * D;
        float* tgate_msa       = mod.data() + 1 * D;
        const float* scale_mlp = mod.data() + 2 * D;
        float* tgate_mlp       = mod.data() + 3 * D;
        for (int c = 0; c < D; ++c) {
            tgate_msa[c] = std::tanh(tgate_msa[c]);
            tgate_mlp[c] = std::tanh(tgate_mlp[c]);
        }

        // 2. RMSNorm + AdaLN scale for Attention
        parallelFor(L, 0, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* hr = h.data() + (size_t)r * D;
                uint16_t* xr = x_norm.data() + (size_t)r * D;
                float ss = 0.0f;
                for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
                float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
                for (int c = 0; c < D; ++c) {
                    xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * attn_n1[c] * (1.0f + scale_msa[c]));
                }
            }
        });

        // 3. QKV projection + DMD2 LoRA branch
        gemmQ4W4A16(x_norm.data(), ptr(L_QKV_Q), (const uint16_t*)ptr(L_QKV_SM), qkv.data(), L, 3 * D, D);
        if (R > 0) {
            // to_q -> col 0, to_k -> col D, to_v -> col 2*D
            for (int qi = 0; qi < 3; ++qi) {
                int la_idx = L_Q_LA + qi * 2;
                gemmFp16(x_norm.data(), (const uint16_t*)ptr(la_idx), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
                gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(la_idx + 1), nullptr, qkv.data(), L, D, R, 3 * D, qi * D, true);
            }
        }

        // 4. QK RMSNorm + Split-Half mRoPE
        const int half = HD / 2;
        parallelFor(L, 0, [&](int t0, int t1) {
            for (int tok = t0; tok < t1; ++tok) {
                const float* cs = rope_cos + (size_t)tok * half;
                const float* sn = rope_sin + (size_t)tok * half;
                for (int qk = 0; qk < 2; ++qk) {
                    const float* nw = (qk == 0) ? norm_q : norm_k;
                    for (int hd = 0; hd < H; ++hd) {
                        uint16_t* p = qkv.data() + (size_t)tok * (3 * D) + qk * D + hd * HD;
                        float ss = 0.0f;
                        for (int j = 0; j < HD; ++j) { float v = fp16ToF32(p[j]); ss += v * v; }
                        float inv = 1.0f / std::sqrt(ss / HD + kBlockRmsEps);
                        for (int j = 0; j < half; ++j) {
                            float x0 = fp16ToF32(p[j]) * inv * nw[j];
                            float x1 = fp16ToF32(p[j + half]) * inv * nw[j + half];
                            p[j]        = f32ToFp16(x0 * cs[j] - x1 * sn[j]);
                            p[j + half] = f32ToFp16(x1 * cs[j] + x0 * sn[j]);
                        }
                    }
                }
            }
        });

        // 5. Full Bidirectional Attention (head_dim = 256)
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        parallelFor(H, 0, [&](int h0, int h1) {
            std::vector<float> scores(L);
            std::vector<float> acc(HD);
            for (int hd = h0; hd < h1; ++hd) {
                for (int qt = 0; qt < L; ++qt) {
                    const uint16_t* qp = qkv.data() + (size_t)qt * (3 * D) + hd * HD;
                    float qf[256];
                    for (int j = 0; j < HD; ++j) qf[j] = fp16ToF32(qp[j]) * attn_scale;
                    float mx = -1e30f;
                    for (int kt = 0; kt < L; ++kt) {
                        const uint16_t* kp = qkv.data() + (size_t)kt * (3 * D) + D + hd * HD;
                        float s = 0.0f;
                        for (int j = 0; j < HD; ++j) s += qf[j] * fp16ToF32(kp[j]);
                        scores[kt] = s;
                        if (s > mx) mx = s;
                    }
                    float sum_e = 0.0f;
                    for (int kt = 0; kt < L; ++kt) {
                        scores[kt] = std::exp(scores[kt] - mx);
                        sum_e += scores[kt];
                    }
                    float inv_e = 1.0f / sum_e;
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
        });

        // 6. Output projection + LoRA + RMSNorm Gate Residual Add
        gemmQ4W4A16(attn_out.data(), ptr(L_O_Q), (const uint16_t*)ptr(L_O_SM), proj_out.data(), L, D, D);
        if (R > 0) {
            gemmFp16(attn_out.data(), (const uint16_t*)ptr(L_O_LA), nullptr, lora_tmp.data(), L, R, D, R, 0, false);
            gemmFp16(lora_tmp.data(), (const uint16_t*)ptr(L_O_LB), nullptr, proj_out.data(), L, D, R, D, 0, true);
        }
        parallelFor(L, 0, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                uint16_t* hr = h.data() + (size_t)r * D;
                const uint16_t* yr = proj_out.data() + (size_t)r * D;
                float ss = 0.0f;
                for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
                float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
                for (int c = 0; c < D; ++c) {
                    float v = fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * attn_n2[c]) * tgate_msa[c];
                    hr[c] = f32ToFp16(v);
                }
            }
        });

        // 7. FFN: RMSNorm + AdaLN -> W13 -> SwiGLU -> W2 -> RMSNorm Gate Add
        parallelFor(L, 0, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* hr = h.data() + (size_t)r * D;
                uint16_t* xr = x_norm.data() + (size_t)r * D;
                float ss = 0.0f;
                for (int c = 0; c < D; ++c) { float v = fp16ToF32(hr[c]); ss += v * v; }
                float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
                for (int c = 0; c < D; ++c) {
                    xr[c] = f32ToFp16(fp16ToF32(hr[c]) * inv * ffn_n1[c] * (1.0f + scale_mlp[c]));
                }
            }
        });
        gemmQ4W4A16(x_norm.data(), ptr(L_W13_Q), (const uint16_t*)ptr(L_W13_SM), w13.data(), L, 2 * MLP, D);
        parallelFor(L, 0, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* wr = w13.data() + (size_t)r * (2 * MLP);
                uint16_t* sr = swiglu.data() + (size_t)r * MLP;
                for (int c = 0; c < MLP; ++c) {
                    float g = fp16ToF32(wr[c]);
                    float u = fp16ToF32(wr[MLP + c]);
                    sr[c] = f32ToFp16((g / (1.0f + std::exp(-g))) * u);
                }
            }
        });
        gemmQ4W4A16(swiglu.data(), ptr(L_W2_Q), (const uint16_t*)ptr(L_W2_SM), proj_out.data(), L, D, MLP);
        parallelFor(L, 0, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                uint16_t* hr = h.data() + (size_t)r * D;
                const uint16_t* yr = proj_out.data() + (size_t)r * D;
                float ss = 0.0f;
                for (int c = 0; c < D; ++c) { float v = fp16ToF32(yr[c]); ss += v * v; }
                float inv = 1.0f / std::sqrt(ss / D + kBlockRmsEps);
                for (int c = 0; c < D; ++c) {
                    float v = fp16ToF32(hr[c]) + (fp16ToF32(yr[c]) * inv * ffn_n2[c]) * tgate_mlp[c];
                    hr[c] = f32ToFp16(v);
                }
            }
        });
    }

    // Final LayerNorm + AdaLN + Linear on image tokens h[l_cond .. L)
    std::vector<uint16_t> fin_scale_h(D);
    gemmFp16(final_silu.data(), final_adaln_w_.data(), final_adaln_b_.data(), fin_scale_h.data(), 1, D, AD, D, 0, false);
    std::vector<float> fin_scale(D);
    for (int c = 0; c < D; ++c) fin_scale[c] = 1.0f + fp16ToF32(fin_scale_h[c]);

    std::vector<uint16_t> x_fin((size_t)l_img * D);
    for (int t = 0; t < l_img; ++t) {
        const uint16_t* hr = h.data() + (size_t)(l_cond + t) * D;
        double mean = 0.0;
        for (int c = 0; c < D; ++c) mean += fp16ToF32(hr[c]);
        mean /= D;
        double var = 0.0;
        for (int c = 0; c < D; ++c) { double d = fp16ToF32(hr[c]) - mean; var += d * d; }
        float inv = 1.0f / std::sqrt((float)(var / D) + kCondFinalEps);
        uint16_t* xr = x_fin.data() + (size_t)t * D;
        for (int c = 0; c < D; ++c) {
            xr[c] = f32ToFp16((fp16ToF32(hr[c]) - (float)mean) * inv * fin_scale[c]);
        }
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
        timings->compute_ms = timings->total_ms - io_ms;
        readMemoryMB(timings->cur_rss_mb, timings->peak_rss_mb);
    }
    return true;
}

}  // namespace id46
