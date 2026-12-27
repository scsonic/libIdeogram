#include "qwen3vl_te.h"
#include "cpu_dit_engine.h"
#include "id46_math.h"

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

static void rmsNormF32ToF16(const float* x, const float* w, uint16_t* out, int L, int D, float eps) {
    for (int t = 0; t < L; ++t) {
        const float* xr = x + (size_t)t * D;
        uint16_t* orow = out + (size_t)t * D;
        double ss = 0.0;
        for (int c = 0; c < D; ++c) { double v = xr[c]; ss += v * v; }
        float inv = 1.0f / std::sqrt((float)(ss / D) + eps);
        for (int c = 0; c < D; ++c) {
            float v = xr[c] * inv * w[c];
            orow[c] = f32ToFp16(std::clamp(v, -65000.0f, 65000.0f));
        }
    }
}

}  // namespace

bool Qwen3VlTextEncoder::load(const std::string& asft_path, bool verbose) {
    unload();
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[Qwen3VlTE] failed to open %s\n", asft_path.c_str());
        return false;
    }
    if (!preadAll(fd_, &hdr_, sizeof(TeFileHeader), 0) || std::memcmp(hdr_.magic, "ASFTQ3VL", 8) != 0) {
        fprintf(stderr, "[Qwen3VlTE] invalid ASFTQ3VL header in %s\n", asft_path.c_str());
        unload();
        return false;
    }
    if (verbose) {
        printf("[Qwen3VlTE] Loaded %s (%u layers, dim=%u, heads=%u/%u, %.1f MiB/layer)\n",
               asft_path.c_str(), hdr_.num_layers, hdr_.dim, hdr_.heads, hdr_.kv_heads,
               hdr_.layer_stride / 1048576.0);
    }
    return true;
}

bool Qwen3VlTextEncoder::loadProjector4bTo8b(const std::string& proj_path, bool verbose) {
    if (proj_fd_ >= 0) { close(proj_fd_); proj_fd_ = -1; }
    proj_fd_ = open(proj_path.c_str(), O_RDONLY);
    if (proj_fd_ < 0) {
        fprintf(stderr, "[Qwen3VlTE] failed to open 4B->8B projector %s\n", proj_path.c_str());
        return false;
    }
    if (!preadAll(proj_fd_, &proj_hdr_, sizeof(Proj4bHeader), 0) ||
        std::memcmp(proj_hdr_.magic, "ASFTPRJ1", 8) != 0) {
        fprintf(stderr, "[Qwen3VlTE] invalid ASFTPRJ1 header in %s\n", proj_path.c_str());
        close(proj_fd_);
        proj_fd_ = -1;
        return false;
    }
    if (verbose) {
        printf("[Qwen3VlTE] Loaded 4B->8B projector %s (%u taps, %u->%u, %.1f MiB/tap)\n",
               proj_path.c_str(), proj_hdr_.num_taps, proj_hdr_.d_in, proj_hdr_.d_out,
               proj_hdr_.tap_stride / 1048576.0);
    }
    return true;
}

void Qwen3VlTextEncoder::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    if (proj_fd_ >= 0) { close(proj_fd_); proj_fd_ = -1; }
}

bool Qwen3VlTextEncoder::encodeTaps(const std::vector<int32_t>& token_ids,
                                    std::vector<float>& out_interleaved_f32,
                                    std::function<void(int, int)> layer_cb) {
    if (fd_ < 0 || token_ids.empty()) return false;

    const int L = (int)token_ids.size();
    const int D = (int)hdr_.dim;            // 4096 (8B) or 2560 (4B)
    const int H = (int)hdr_.heads;          // 32
    const int KVH = (int)hdr_.kv_heads;     // 8
    const int HD = (int)hdr_.head_dim;      // 128
    const int Q_DIM = H * HD;               // 4096 (even for 4B!)
    const int KV_DIM = KVH * HD;            // 1024
    const int MLP = (int)hdr_.mlp_dim;      // 12288 (8B) or 9728 (4B)
    const int GQA = H / KVH;                // 4
    const int HALF = HD / 2;
    const float eps = hdr_.rms_eps;
    const bool use_proj = (D != 4096);
    if (use_proj && proj_fd_ < 0) {
        fprintf(stderr, "[Qwen3VlTE] dim=%d requires proj_4b_to_8b_13tap.bin\n", D);
        return false;
    }
    const int OUT_D = 4096;

    // 1. Row-wise Q4 embedding lookup into FP32 residual stream (avoids FP16 overflow on Qwen3-VL outliers)
    std::vector<float> h((size_t)L * D);
    std::vector<uint8_t> erow(hdr_.embed_row_bytes);
    const int kb = D / 32;
    for (int t = 0; t < L; ++t) {
        uint32_t tid = (uint32_t)std::clamp(token_ids[t], 0, (int)hdr_.vocab_size - 1);
        off_t eoff = (off_t)(hdr_.embed_offset + (uint64_t)tid * hdr_.embed_row_bytes);
        if (!preadAll(fd_, erow.data(), hdr_.embed_row_bytes, eoff)) return false;
        const uint8_t* qp = erow.data();
        const uint16_t* sm = (const uint16_t*)(erow.data() + kb * 16);
        float* dst = h.data() + (size_t)t * D;
        for (int b = 0; b < kb; ++b) {
            float sc = fp16ToF32(sm[2 * b + 0]);
            float mn = fp16ToF32(sm[2 * b + 1]);
            for (int i = 0; i < 16; ++i) {
                uint8_t byte = qp[b * 16 + i];
                dst[b * 32 + 2 * i + 0] = sc * (float)(byte & 0xFu) - mn;
                dst[b * 32 + 2 * i + 1] = sc * (float)(byte >> 4) - mn;
            }
        }
    }

    // Precompute 1D RoPE tables for text positions 0..L-1
    std::vector<float> rope_cos((size_t)L * HALF), rope_sin((size_t)L * HALF);
    for (int k = 0; k < HALF; ++k) {
        double inv_f = 1.0 / std::pow((double)hdr_.rope_theta, double(2 * k) / double(HD));
        for (int t = 0; t < L; ++t) {
            double ang = (double)t * inv_f;
            rope_cos[(size_t)t * HALF + k] = (float)std::cos(ang);
            rope_sin[(size_t)t * HALF + k] = (float)std::sin(ang);
        }
    }

    constexpr int kNumTaps = (int)kQwen3VlTapLayers.size();  // 13
    out_interleaved_f32.assign((size_t)L * OUT_D * kNumTaps, 0.0f);

    std::vector<uint8_t> lbuf(hdr_.layer_stride);
    std::vector<uint8_t> pbuf(use_proj ? proj_hdr_.tap_stride : 0);
    std::vector<uint16_t> xnorm((size_t)L * D);
    std::vector<uint16_t> q((size_t)L * Q_DIM), k((size_t)L * KV_DIM), v((size_t)L * KV_DIM);
    std::vector<uint16_t> attn_out((size_t)L * Q_DIM);
    std::vector<uint16_t> gate((size_t)L * MLP), up((size_t)L * MLP);
    std::vector<uint16_t> tap_in_h(use_proj ? (size_t)L * D : 0);
    std::vector<float> tap_out_f32(use_proj ? (size_t)L * OUT_D : 0);

    const float attn_scale = 1.0f / std::sqrt((float)HD);

    for (uint32_t li = 0; li < hdr_.num_layers; ++li) {
        if (layer_cb) layer_cb((int)li, (int)hdr_.num_layers);

        off_t loff = (off_t)(hdr_.layers_offset + (uint64_t)li * hdr_.layer_stride);
        if (!preadAll(fd_, lbuf.data(), hdr_.layer_stride, loff)) return false;
#if defined(__linux__) || defined(__ANDROID__)
        posix_fadvise(fd_, loff, (off_t)hdr_.layer_stride, POSIX_FADV_DONTNEED);
#endif
        auto ptr = [&](int idx) -> const uint8_t* { return lbuf.data() + hdr_.layer_offsets[idx]; };
        const float* in_norm   = (const float*)ptr(TE_INPUT_NORM);
        const float* post_norm = (const float*)ptr(TE_POST_NORM);
        const float* q_norm    = (const float*)ptr(TE_Q_NORM);
        const float* k_norm    = (const float*)ptr(TE_K_NORM);

        // Self-Attention
        rmsNormF32ToF16(h.data(), in_norm, xnorm.data(), L, D, eps);
        CpuDitEngine::gemmQ4W4A16(xnorm.data(), ptr(TE_Q_Q), (const uint16_t*)ptr(TE_Q_SM), q.data(), L, Q_DIM, D);
        CpuDitEngine::gemmQ4W4A16(xnorm.data(), ptr(TE_K_Q), (const uint16_t*)ptr(TE_K_SM), k.data(), L, KV_DIM, D);
        CpuDitEngine::gemmQ4W4A16(xnorm.data(), ptr(TE_V_Q), (const uint16_t*)ptr(TE_V_SM), v.data(), L, KV_DIM, D);

        // QK RMSNorm + Split-Half RoPE
        for (int t = 0; t < L; ++t) {
            const float* cs = rope_cos.data() + (size_t)t * HALF;
            const float* sn = rope_sin.data() + (size_t)t * HALF;
            for (int hd = 0; hd < H; ++hd) {
                uint16_t* qp = q.data() + (size_t)t * Q_DIM + hd * HD;
                float ss = 0.0f; for (int j = 0; j < HD; ++j) { float x = fp16ToF32(qp[j]); ss += x * x; }
                float inv = 1.0f / std::sqrt(ss / HD + eps);
                for (int j = 0; j < HALF; ++j) {
                    float x0 = fp16ToF32(qp[j]) * inv * q_norm[j];
                    float x1 = fp16ToF32(qp[j + HALF]) * inv * q_norm[j + HALF];
                    qp[j] = f32ToFp16(x0 * cs[j] - x1 * sn[j]);
                    qp[j + HALF] = f32ToFp16(x1 * cs[j] + x0 * sn[j]);
                }
            }
            for (int hd = 0; hd < KVH; ++hd) {
                uint16_t* kp = k.data() + (size_t)t * KV_DIM + hd * HD;
                float ss = 0.0f; for (int j = 0; j < HD; ++j) { float x = fp16ToF32(kp[j]); ss += x * x; }
                float inv = 1.0f / std::sqrt(ss / HD + eps);
                for (int j = 0; j < HALF; ++j) {
                    float x0 = fp16ToF32(kp[j]) * inv * k_norm[j];
                    float x1 = fp16ToF32(kp[j + HALF]) * inv * k_norm[j + HALF];
                    kp[j] = f32ToFp16(x0 * cs[j] - x1 * sn[j]);
                    kp[j + HALF] = f32ToFp16(x1 * cs[j] + x0 * sn[j]);
                }
            }
        }

        // Causal GQA Attention
        std::vector<float> scores(L), acc(HD);
        for (int hd = 0; hd < H; ++hd) {
            int kvhd = hd / GQA;
            for (int qt = 0; qt < L; ++qt) {
                const uint16_t* qp = q.data() + (size_t)qt * Q_DIM + hd * HD;
                float mx = -1e30f;
                for (int kt = 0; kt <= qt; ++kt) {
                    const uint16_t* kp = k.data() + (size_t)kt * KV_DIM + kvhd * HD;
                    float s = 0.0f;
                    for (int j = 0; j < HD; ++j) s += fp16ToF32(qp[j]) * fp16ToF32(kp[j]);
                    s *= attn_scale;
                    scores[kt] = s;
                    if (s > mx) mx = s;
                }
                float se = 0.0f;
                for (int kt = 0; kt <= qt; ++kt) { scores[kt] = std::exp(scores[kt] - mx); se += scores[kt]; }
                float inv_e = 1.0f / se;
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (int kt = 0; kt <= qt; ++kt) {
                    float p = scores[kt] * inv_e;
                    const uint16_t* vp = v.data() + (size_t)kt * KV_DIM + kvhd * HD;
                    for (int j = 0; j < HD; ++j) acc[j] += p * fp16ToF32(vp[j]);
                }
                uint16_t* op = attn_out.data() + (size_t)qt * Q_DIM + hd * HD;
                for (int j = 0; j < HD; ++j) op[j] = f32ToFp16(acc[j]);
            }
        }

        std::vector<float> o_out_f32((size_t)L * D);
        CpuDitEngine::gemmQ4W4A16F32(attn_out.data(), ptr(TE_O_Q), (const uint16_t*)ptr(TE_O_SM), nullptr, o_out_f32.data(), L, D, Q_DIM);
        for (size_t i = 0; i < h.size(); ++i) h[i] += o_out_f32[i];

        // SwiGLU MLP
        rmsNormF32ToF16(h.data(), post_norm, xnorm.data(), L, D, eps);
        CpuDitEngine::gemmQ4W4A16(xnorm.data(), ptr(TE_GATE_Q), (const uint16_t*)ptr(TE_GATE_SM), gate.data(), L, MLP, D);
        CpuDitEngine::gemmQ4W4A16(xnorm.data(), ptr(TE_UP_Q), (const uint16_t*)ptr(TE_UP_SM), up.data(), L, MLP, D);
        for (size_t i = 0; i < gate.size(); ++i) {
            float g = fp16ToF32(gate[i]);
            float v_val = (g / (1.0f + std::exp(-g))) * fp16ToF32(up[i]);
            gate[i] = f32ToFp16(std::clamp(v_val, -65000.0f, 65000.0f));
        }
        std::vector<float> down_f32((size_t)L * D);
        CpuDitEngine::gemmQ4W4A16F32(gate.data(), ptr(TE_DOWN_Q), (const uint16_t*)ptr(TE_DOWN_SM), nullptr, down_f32.data(), L, D, MLP);
        for (size_t i = 0; i < h.size(); ++i) h[i] += down_f32[i];

        // Record tap if this layer is in kQwen3VlTapLayers (interleaved channel-major: [l, 4096*13 + tap])
        for (int ti = 0; ti < kNumTaps; ++ti) {
            if ((int)li == kQwen3VlTapLayers[ti]) {
                if (use_proj) {
                    off_t poff = (off_t)(proj_hdr_.data_offset + (uint64_t)ti * proj_hdr_.tap_stride);
                    if (!preadAll(proj_fd_, pbuf.data(), proj_hdr_.tap_stride, poff)) return false;
#if defined(__linux__) || defined(__ANDROID__)
                    posix_fadvise(proj_fd_, poff, (off_t)proj_hdr_.tap_stride, POSIX_FADV_DONTNEED);
#endif
                    for (size_t i = 0; i < h.size(); ++i) tap_in_h[i] = f32ToFp16(std::clamp(h[i], -65000.0f, 65000.0f));
                    CpuDitEngine::gemmQ4W4A16F32(tap_in_h.data(),
                                                 pbuf.data(),
                                                 (const uint16_t*)(pbuf.data() + proj_hdr_.off_sm),
                                                 (const float*)(pbuf.data() + proj_hdr_.off_b),
                                                 tap_out_f32.data(), L, OUT_D, D);
                    for (int t = 0; t < L; ++t) {
                        const float* hr = tap_out_f32.data() + (size_t)t * OUT_D;
                        float* dst = out_interleaved_f32.data() + (size_t)t * (OUT_D * kNumTaps);
                        for (int c = 0; c < OUT_D; ++c) dst[(size_t)c * kNumTaps + ti] = hr[c];
                    }
                } else {
                    for (int t = 0; t < L; ++t) {
                        const float* hr = h.data() + (size_t)t * D;
                        float* dst = out_interleaved_f32.data() + (size_t)t * (OUT_D * kNumTaps);
                        for (int c = 0; c < OUT_D; ++c) dst[(size_t)c * kNumTaps + ti] = hr[c];
                    }
                }
                break;
            }
        }
    }
    return true;
}

}  // namespace id46
