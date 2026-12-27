#include "flux2_vae.h"
#include "id46_math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#define FVAE_NEON 1
#else
#define FVAE_NEON 0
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

static void parallelFor(int total, const std::function<void(int, int)>& fn) {
    if (total <= 0) return;
    int nt = std::min((int)std::max(1u, std::min(8u, std::thread::hardware_concurrency())), total);
    if (nt <= 1) { fn(0, total); return; }
    std::vector<std::thread> pool;
    int chunk = (total + nt - 1) / nt;
    for (int t = 1; t < nt; ++t) {
        int s = t * chunk, e = std::min(total, s + chunk);
        if (s < e) pool.emplace_back(fn, s, e);
    }
    fn(0, std::min(total, chunk));
    for (auto& th : pool) th.join();
}

}  // namespace

bool Flux2Vae::load(const std::string& asft_path, bool verbose) {
    unload();
    fd_ = open(asft_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        fprintf(stderr, "[Flux2Vae] failed to open %s\n", asft_path.c_str());
        return false;
    }
    if (!preadAll(fd_, &hdr_, sizeof(VaeFileHeader), 0) || std::memcmp(hdr_.magic, "ASFTFVAE", 8) != 0) {
        fprintf(stderr, "[Flux2Vae] invalid ASFTFVAE header in %s\n", asft_path.c_str());
        unload();
        return false;
    }
    std::vector<VaeTensorEntry> entries(hdr_.num_tensors);
    if (!preadAll(fd_, entries.data(), entries.size() * sizeof(VaeTensorEntry), (off_t)hdr_.toc_offset)) {
        unload();
        return false;
    }
    toc_.clear();
    for (const auto& e : entries) {
        TensorInfo ti{e.dtype, e.ndim, {e.shape[0], e.shape[1], e.shape[2], e.shape[3]}, e.offset, e.nbytes};
        toc_[std::string(e.name)] = ti;
    }
    is_taef2_ = hasTensor("decoder.layers.0.weight");
    if (verbose) {
        printf("[Flux2Vae] Loaded %s (%s, %u tensors, z_ch=%u)\n",
               asft_path.c_str(), is_taef2_ ? "TAEF2 Tiny VAE" : "Full Flux.2 VAE",
               hdr_.num_tensors, hdr_.z_channels);
    }
    return true;
}

void Flux2Vae::unload() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    toc_.clear();
}

bool Flux2Vae::loadTensorF32(const std::string& name, std::vector<float>& out) const {
    auto it = toc_.find(name);
    if (it == toc_.end()) return false;
    const auto& ti = it->second;
    if (ti.dtype == 0) {
        out.resize(ti.nbytes / 4);
        return preadAll(fd_, out.data(), ti.nbytes, (off_t)ti.offset);
    } else {
        std::vector<uint16_t> tmp(ti.nbytes / 2);
        if (!preadAll(fd_, tmp.data(), ti.nbytes, (off_t)ti.offset)) return false;
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fp16ToF32(tmp[i]);
        return true;
    }
}

void Flux2Vae::runGroupNormSilu(const std::vector<float>& x, int C, int H, int W,
                                const std::string& prefix, bool silu, std::vector<float>& out) const {
    std::vector<float> gamma, beta;
    loadTensorF32(prefix + ".weight", gamma);
    loadTensorF32(prefix + ".bias", beta);
    const int G = (int)hdr_.norm_groups;
    const int cpg = C / G;
    const int HW = H * W;
    out.resize((size_t)C * HW);
    parallelFor(G, [&](int g0, int g1) {
        for (int g = g0; g < g1; ++g) {
            double mean = 0.0;
            const int count = cpg * HW;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = x.data() + (size_t)c * HW;
                for (int i = 0; i < HW; ++i) mean += xp[i];
            }
            mean /= count;
            double var = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = x.data() + (size_t)c * HW;
                for (int i = 0; i < HW; ++i) { double d = xp[i] - mean; var += d * d; }
            }
            float inv = 1.0f / std::sqrt((float)(var / count) + hdr_.eps);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = x.data() + (size_t)c * HW;
                float* op = out.data() + (size_t)c * HW;
                float gm = gamma[c], bt = beta[c];
                for (int i = 0; i < HW; ++i) {
                    float v = (xp[i] - (float)mean) * inv * gm + bt;
                    if (silu) v = v / (1.0f + std::exp(-v));
                    op[i] = v;
                }
            }
        }
    });
}

void Flux2Vae::runConv2d(const std::vector<float>& x, int Cin, int H, int W,
                         const std::string& prefix, int stride, int pad,
                         std::vector<float>& out, int& Hout, int& Wout) const {
    auto it = toc_.find(prefix + ".weight");
    if (it == toc_.end()) {
        fprintf(stderr, "[Flux2Vae] missing conv tensor %s.weight\n", prefix.c_str());
        return;
    }
    const int Cout = (int)it->second.shape[0];
    const int K = (int)it->second.shape[2];
    std::vector<float> weight, bias;
    loadTensorF32(prefix + ".weight", weight);
    loadTensorF32(prefix + ".bias", bias);

    Hout = (H + 2 * pad - K) / stride + 1;
    Wout = (W + 2 * pad - K) / stride + 1;
    out.resize((size_t)Cout * Hout * Wout);

    parallelFor(Cout, [&](int co0, int co1) {
        for (int co = co0; co < co1; ++co) {
            float bval = bias.empty() ? 0.0f : bias[co];
            float* op = out.data() + (size_t)co * Hout * Wout;
            std::fill(op, op + (size_t)Hout * Wout, bval);
            for (int ci = 0; ci < Cin; ++ci) {
                const float* xp = x.data() + (size_t)ci * H * W;
                const float* wp = weight.data() + ((size_t)co * Cin + ci) * K * K;
                if (K == 1 && stride == 1 && pad == 0) {
                    float w0 = wp[0];
                    int HW = H * W;
                    int i = 0;
#if FVAE_NEON
                    float32x4_t vw = vdupq_n_f32(w0);
                    for (; i + 3 < HW; i += 4) {
                        vst1q_f32(op + i, vfmaq_f32(vld1q_f32(op + i), vld1q_f32(xp + i), vw));
                    }
#endif
                    for (; i < HW; ++i) op[i] += xp[i] * w0;
                } else if (stride == 1) {
                    for (int ky = 0; ky < K; ++ky) {
                        for (int kx = 0; kx < K; ++kx) {
                            float wv = wp[ky * K + kx];
                            int ox_start = std::max(0, pad - kx);
                            int ox_end = std::min(Wout, W + pad - kx);
                            if (ox_start >= ox_end) continue;
#if FVAE_NEON
                            float32x4_t vw = vdupq_n_f32(wv);
#endif
                            for (int oy = 0; oy < Hout; ++oy) {
                                int iy = oy + ky - pad;
                                if (iy < 0 || iy >= H) continue;
                                const float* xrow = xp + (size_t)iy * W + (kx - pad);
                                float* orow = op + (size_t)oy * Wout;
                                int ox = ox_start;
#if FVAE_NEON
                                for (; ox + 3 < ox_end; ox += 4) {
                                    vst1q_f32(orow + ox, vfmaq_f32(vld1q_f32(orow + ox), vld1q_f32(xrow + ox), vw));
                                }
#endif
                                for (; ox < ox_end; ++ox) orow[ox] += xrow[ox] * wv;
                            }
                        }
                    }
                } else {
                    for (int ky = 0; ky < K; ++ky) {
                        for (int kx = 0; kx < K; ++kx) {
                            float wv = wp[ky * K + kx];
                            for (int oy = 0; oy < Hout; ++oy) {
                                int iy = oy * stride + ky - pad;
                                if (iy < 0 || iy >= H) continue;
                                const float* xrow = xp + (size_t)iy * W;
                                float* orow = op + (size_t)oy * Wout;
                                for (int ox = 0; ox < Wout; ++ox) {
                                    int ix = ox * stride + kx - pad;
                                    if (ix >= 0 && ix < W) orow[ox] += xrow[ix] * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

void Flux2Vae::runResnetBlock(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                              const std::string& prefix, std::vector<float>& out) const {
    std::vector<float> h1, h2, skip;
    int ho = 0, wo = 0;
    runGroupNormSilu(x, Cin, H, W, prefix + ".norm1", true, h1);
    runConv2d(h1, Cin, H, W, prefix + ".conv1", 1, 1, h2, ho, wo);
    runGroupNormSilu(h2, Cout, H, W, prefix + ".norm2", true, h1);
    runConv2d(h1, Cout, H, W, prefix + ".conv2", 1, 1, out, ho, wo);
    if (Cin != Cout && hasTensor(prefix + ".conv_shortcut.weight")) {
        runConv2d(x, Cin, H, W, prefix + ".conv_shortcut", 1, 0, skip, ho, wo);
        for (size_t i = 0; i < out.size(); ++i) out[i] += skip[i];
    } else {
        for (size_t i = 0; i < out.size(); ++i) out[i] += x[i];
    }
}

void Flux2Vae::runMidAttn(const std::vector<float>& x, int C, int H, int W,
                          const std::string& prefix, std::vector<float>& out) const {
    const int HW = H * W;
    std::vector<float> xn;
    runGroupNormSilu(x, C, H, W, prefix + ".group_norm", false, xn);

    // Diffusers Attention uses linear weights [C, C] (to_q, to_k, to_v, to_out.0)
    auto runLin = [&](const std::string& name, const std::vector<float>& in_chw, std::vector<float>& out_hwc) {
        std::vector<float> w, b;
        loadTensorF32(name + ".weight", w);
        loadTensorF32(name + ".bias", b);
        out_hwc.resize((size_t)HW * C);
        parallelFor(HW, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                for (int co = 0; co < C; ++co) {
                    float acc = b.empty() ? 0.0f : b[co];
                    const float* wr = w.data() + (size_t)co * C;
                    for (int ci = 0; ci < C; ++ci) acc += in_chw[(size_t)ci * HW + p] * wr[ci];
                    out_hwc[(size_t)p * C + co] = acc;
                }
            }
        });
    };

    std::vector<float> q, k, v;
    runLin(prefix + ".to_q", xn, q);
    runLin(prefix + ".to_k", xn, k);
    runLin(prefix + ".to_v", xn, v);

    const float scale = 1.0f / std::sqrt((float)C);
    std::vector<float> attn_chw((size_t)C * HW);
    parallelFor(HW, [&](int q0, int q1) {
        std::vector<float> sc(HW);
        std::vector<float> acc(C);
        for (int qi = q0; qi < q1; ++qi) {
            const float* qp = q.data() + (size_t)qi * C;
            float mx = -1e30f;
            for (int ki = 0; ki < HW; ++ki) {
                const float* kp = k.data() + (size_t)ki * C;
                float s = 0.0f;
                int c = 0;
#if FVAE_NEON
                float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
                for (; c + 7 < C; c += 8) {
                    vs0 = vfmaq_f32(vs0, vld1q_f32(qp + c),     vld1q_f32(kp + c));
                    vs1 = vfmaq_f32(vs1, vld1q_f32(qp + c + 4), vld1q_f32(kp + c + 4));
                }
                s = vaddvq_f32(vaddq_f32(vs0, vs1));
#endif
                for (; c < C; ++c) s += qp[c] * kp[c];
                s *= scale;
                sc[ki] = s;
                if (s > mx) mx = s;
            }
            float se = 0.0f;
            for (int ki = 0; ki < HW; ++ki) { sc[ki] = std::exp(sc[ki] - mx); se += sc[ki]; }
            float inv = 1.0f / se;
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int ki = 0; ki < HW; ++ki) {
                float p = sc[ki] * inv;
                const float* vp = v.data() + (size_t)ki * C;
                int c = 0;
#if FVAE_NEON
                float32x4_t vp4 = vdupq_n_f32(p);
                for (; c + 3 < C; c += 4) {
                    vst1q_f32(acc.data() + c, vfmaq_f32(vld1q_f32(acc.data() + c), vld1q_f32(vp + c), vp4));
                }
#endif
                for (; c < C; ++c) acc[c] += p * vp[c];
            }
            for (int c = 0; c < C; ++c) attn_chw[(size_t)c * HW + qi] = acc[c];
        }
    });

    std::vector<float> proj_hwc;
    runLin(prefix + ".to_out.0", attn_chw, proj_hwc);
    out.resize((size_t)C * HW);
    for (int c = 0; c < C; ++c) {
        for (int p = 0; p < HW; ++p) {
            out[(size_t)c * HW + p] = x[(size_t)c * HW + p] + proj_hwc[(size_t)p * C + c];
        }
    }
}

void Flux2Vae::runTaef2Block(const std::vector<float>& x, int H, int W,
                             const std::string& prefix, std::vector<float>& out) const {
    const int C = 64;
    const int HW = H * W;
    std::vector<float> base = x;
    if (hasTensor(prefix + ".pool.0.weight")) {
        // pool: Conv1x1(64->256) -> GroupNorm(4, 256) -> ReLU -> Conv1x1(256->64) + residual
        std::vector<float> p1, p2, p3;
        int ho = 0, wo = 0;
        runConv2d(base, C, H, W, prefix + ".pool.0", 1, 0, p1, ho, wo);
        // GroupNorm(4 groups, 256 ch, eps=1e-5) + ReLU
        std::vector<float> gamma, beta;
        loadTensorF32(prefix + ".pool.1.weight", gamma);
        loadTensorF32(prefix + ".pool.1.bias", beta);
        p2.resize((size_t)256 * HW);
        for (int g = 0; g < 4; ++g) {
            double mean = 0.0;
            const int cpg = 64, cnt = cpg * HW;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = p1.data() + (size_t)c * HW;
                for (int i = 0; i < HW; ++i) mean += xp[i];
            }
            mean /= cnt;
            double var = 0.0;
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = p1.data() + (size_t)c * HW;
                for (int i = 0; i < HW; ++i) { double d = xp[i] - mean; var += d * d; }
            }
            float inv = 1.0f / std::sqrt((float)(var / cnt) + 1e-5f);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                const float* xp = p1.data() + (size_t)c * HW;
                float* op = p2.data() + (size_t)c * HW;
                float gm = gamma[c], bt = beta[c];
                for (int i = 0; i < HW; ++i) {
                    float v = (xp[i] - (float)mean) * inv * gm + bt;
                    op[i] = v > 0.0f ? v : 0.0f;
                }
            }
        }
        runConv2d(p2, 256, H, W, prefix + ".pool.3", 1, 0, p3, ho, wo);
        for (size_t i = 0; i < base.size(); ++i) base[i] += p3[i];
    }
    std::vector<float> h1, h2;
    int ho = 0, wo = 0;
    runConv2d(base, C, H, W, prefix + ".conv.0", 1, 1, h1, ho, wo);
    for (float& v : h1) if (v < 0.0f) v = 0.0f;
    runConv2d(h1, C, H, W, prefix + ".conv.2", 1, 1, h2, ho, wo);
    for (float& v : h2) if (v < 0.0f) v = 0.0f;
    runConv2d(h2, C, H, W, prefix + ".conv.4", 1, 1, out, ho, wo);
    for (size_t i = 0; i < out.size(); ++i) {
        float v = out[i] + base[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

bool Flux2Vae::decodeTaef2(const float* z_chw, int lat_h, int lat_w, std::vector<uint8_t>& out_rgb) {
    // TAEF2 Decoder: Clamp(tanh(x/3)*3) -> conv(32->64) -> ReLU ->
    //   layers 2,3,4 (Block+pool) -> up2x -> layer 6 conv ->
    //   layers 7,8,9 (Block)      -> up2x -> layer 11 conv ->
    //   layers 12,13,14 (Block)   -> up2x -> layer 16 conv ->
    //   layer 17 (Block) -> layer 18 conv(64->3) -> [0, 1] RGB
    int H = lat_h, W = lat_w, ho = 0, wo = 0;
    std::vector<float> cur((size_t)32 * H * W), nxt;
    for (size_t i = 0; i < cur.size(); ++i) cur[i] = std::tanh(z_chw[i] / 3.0f) * 3.0f;

    runConv2d(cur, 32, H, W, "decoder.layers.0", 1, 1, nxt, ho, wo);
    for (float& v : nxt) if (v < 0.0f) v = 0.0f;
    cur.swap(nxt);

    auto upsample2x = [&]() {
        int H2 = H * 2, W2 = W * 2;
        std::vector<float> up((size_t)64 * H2 * W2);
        for (int c = 0; c < 64; ++c) {
            const float* sp = cur.data() + (size_t)c * H * W;
            float* dp = up.data() + (size_t)c * H2 * W2;
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float v = sp[y * W + x];
                    dp[(2 * y + 0) * W2 + (2 * x + 0)] = v;
                    dp[(2 * y + 0) * W2 + (2 * x + 1)] = v;
                    dp[(2 * y + 1) * W2 + (2 * x + 0)] = v;
                    dp[(2 * y + 1) * W2 + (2 * x + 1)] = v;
                }
            }
        }
        cur.swap(up); H = H2; W = W2;
    };

    for (int idx : {2, 3, 4}) { runTaef2Block(cur, H, W, "decoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }
    upsample2x();
    runConv2d(cur, 64, H, W, "decoder.layers.6", 1, 1, nxt, ho, wo); cur.swap(nxt);

    for (int idx : {7, 8, 9}) { runTaef2Block(cur, H, W, "decoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }
    upsample2x();
    runConv2d(cur, 64, H, W, "decoder.layers.11", 1, 1, nxt, ho, wo); cur.swap(nxt);

    for (int idx : {12, 13, 14}) { runTaef2Block(cur, H, W, "decoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }
    upsample2x();
    runConv2d(cur, 64, H, W, "decoder.layers.16", 1, 1, nxt, ho, wo); cur.swap(nxt);

    runTaef2Block(cur, H, W, "decoder.layers.17", nxt); cur.swap(nxt);
    runConv2d(cur, 64, H, W, "decoder.layers.18", 1, 1, nxt, ho, wo); cur.swap(nxt);

    // Output is [0, 1] RGB
    out_rgb.resize((size_t)H * W * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = cur[((size_t)c * H + y) * W + x] * 255.0f;
                out_rgb[((size_t)y * W + x) * 3 + c] = (uint8_t)std::clamp((int)std::lround(v), 0, 255);
            }
        }
    }
    return true;
}

bool Flux2Vae::encodeTaef2(const uint8_t* rgb_u8, int H, int W, std::vector<float>& out_z_chw) {
    // TAEF2 Encoder: RGB [0, 1] -> layer 0 conv(3->64) -> layer 1 Block ->
    //   layer 2 conv(s2) -> layers 3,4,5 Block ->
    //   layer 6 conv(s2) -> layers 7,8,9 Block ->
    //   layer 10 conv(s2) -> layers 11,12,13 Block(pool) ->
    //   layer 14 conv(64->32)
    std::vector<float> cur((size_t)3 * H * W), nxt;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                cur[((size_t)c * H + y) * W + x] = (float)rgb_u8[((size_t)y * W + x) * 3 + c] / 255.0f;

    int ho = 0, wo = 0;
    runConv2d(cur, 3, H, W, "encoder.layers.0", 1, 1, nxt, ho, wo); cur.swap(nxt);
    runTaef2Block(cur, H, W, "encoder.layers.1", nxt); cur.swap(nxt);

    runConv2d(cur, 64, H, W, "encoder.layers.2", 2, 1, nxt, H, W); cur.swap(nxt);
    for (int idx : {3, 4, 5}) { runTaef2Block(cur, H, W, "encoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }

    runConv2d(cur, 64, H, W, "encoder.layers.6", 2, 1, nxt, H, W); cur.swap(nxt);
    for (int idx : {7, 8, 9}) { runTaef2Block(cur, H, W, "encoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }

    runConv2d(cur, 64, H, W, "encoder.layers.10", 2, 1, nxt, H, W); cur.swap(nxt);
    for (int idx : {11, 12, 13}) { runTaef2Block(cur, H, W, "encoder.layers." + std::to_string(idx), nxt); cur.swap(nxt); }

    runConv2d(cur, 64, H, W, "encoder.layers.14", 1, 1, out_z_chw, ho, wo);
    return true;
}

bool Flux2Vae::decode(const float* z_chw, int lat_h, int lat_w, std::vector<uint8_t>& out_rgb) {
    if (!isLoaded()) return false;
    if (is_taef2_) return decodeTaef2(z_chw, lat_h, lat_w, out_rgb);
    const int ZC = (int)hdr_.z_channels;  // 32
    std::vector<float> cur(z_chw, z_chw + (size_t)ZC * lat_h * lat_w);
    std::vector<float> nxt;
    int H = lat_h, W = lat_w, ho = 0, wo = 0;

    if (hasTensor("post_quant_conv.weight")) {
        runConv2d(cur, ZC, H, W, "post_quant_conv", 1, 0, nxt, ho, wo);
        cur.swap(nxt);
    }

    int chs[4] = {512, 512, 256, 128};
    runConv2d(cur, ZC, H, W, "decoder.conv_in", 1, 1, nxt, ho, wo);
    cur.swap(nxt);
    int C = chs[0];

    // Mid block
    runResnetBlock(cur, C, C, H, W, "decoder.mid_block.resnets.0", nxt); cur.swap(nxt);
    runMidAttn(cur, C, H, W, "decoder.mid_block.attentions.0", nxt); cur.swap(nxt);
    runResnetBlock(cur, C, C, H, W, "decoder.mid_block.resnets.1", nxt); cur.swap(nxt);

    // 4 Up blocks
    for (int bi = 0; bi < 4; ++bi) {
        int Cout = chs[bi];
        std::string up = "decoder.up_blocks." + std::to_string(bi);
        for (int ri = 0; ri < 3; ++ri) {
            runResnetBlock(cur, C, Cout, H, W, up + ".resnets." + std::to_string(ri), nxt);
            cur.swap(nxt);
            C = Cout;
        }
        if (bi < 3) {
            // 2x nearest upsample + conv3x3
            int H2 = H * 2, W2 = W * 2;
            std::vector<float> upx((size_t)C * H2 * W2);
            for (int c = 0; c < C; ++c) {
                const float* sp = cur.data() + (size_t)c * H * W;
                float* dp = upx.data() + (size_t)c * H2 * W2;
                for (int y = 0; y < H; ++y) {
                    for (int x = 0; x < W; ++x) {
                        float v = sp[y * W + x];
                        dp[(2 * y + 0) * W2 + (2 * x + 0)] = v;
                        dp[(2 * y + 0) * W2 + (2 * x + 1)] = v;
                        dp[(2 * y + 1) * W2 + (2 * x + 0)] = v;
                        dp[(2 * y + 1) * W2 + (2 * x + 1)] = v;
                    }
                }
            }
            H = H2; W = W2;
            runConv2d(upx, C, H, W, up + ".upsamplers.0.conv", 1, 1, cur, ho, wo);
        }
    }

    runGroupNormSilu(cur, C, H, W, "decoder.conv_norm_out", true, nxt);
    runConv2d(nxt, C, H, W, "decoder.conv_out", 1, 1, cur, ho, wo);

    // Convert CHW [-1, 1] -> HWC RGB uint8
    out_rgb.resize((size_t)H * W * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = (cur[((size_t)c * H + y) * W + x] * 0.5f + 0.5f) * 255.0f;
                out_rgb[((size_t)y * W + x) * 3 + c] = (uint8_t)std::clamp((int)std::lround(v), 0, 255);
            }
        }
    }
    return true;
}

bool Flux2Vae::encode(const uint8_t* rgb_u8, int H, int W, std::vector<float>& out_z_chw) {
    if (!isLoaded()) return false;
    if (is_taef2_) return encodeTaef2(rgb_u8, H, W, out_z_chw);
    std::vector<float> cur((size_t)3 * H * W), nxt;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c)
                cur[((size_t)c * H + y) * W + x] = (float)rgb_u8[((size_t)y * W + x) * 3 + c] / 127.5f - 1.0f;

    int ho = 0, wo = 0;
    int chs[4] = {128, 256, 512, 512};
    runConv2d(cur, 3, H, W, "encoder.conv_in", 1, 1, nxt, ho, wo);
    cur.swap(nxt);
    int C = chs[0];

    for (int bi = 0; bi < 4; ++bi) {
        int Cout = chs[bi];
        std::string dn = "encoder.down_blocks." + std::to_string(bi);
        for (int ri = 0; ri < 2; ++ri) {
            runResnetBlock(cur, C, Cout, H, W, dn + ".resnets." + std::to_string(ri), nxt);
            cur.swap(nxt);
            C = Cout;
        }
        if (bi < 3) {
            // Asymmetric right/bottom zero-pad by 1, then stride-2 conv3x3
            int Hp = H + 1, Wp = W + 1;
            std::vector<float> padded((size_t)C * Hp * Wp, 0.0f);
            for (int c = 0; c < C; ++c)
                for (int y = 0; y < H; ++y)
                    std::memcpy(padded.data() + ((size_t)c * Hp + y) * Wp,
                                cur.data() + ((size_t)c * H + y) * W, (size_t)W * 4);
            runConv2d(padded, C, Hp, Wp, dn + ".downsamplers.0.conv", 2, 0, cur, H, W);
        }
    }

    runResnetBlock(cur, C, C, H, W, "encoder.mid_block.resnets.0", nxt); cur.swap(nxt);
    runMidAttn(cur, C, H, W, "encoder.mid_block.attentions.0", nxt); cur.swap(nxt);
    runResnetBlock(cur, C, C, H, W, "encoder.mid_block.resnets.1", nxt); cur.swap(nxt);
    runGroupNormSilu(cur, C, H, W, "encoder.conv_norm_out", true, nxt);
    runConv2d(nxt, C, H, W, "encoder.conv_out", 1, 1, cur, ho, wo);

    const int ZC = (int)hdr_.z_channels;
    if (hasTensor("quant_conv.weight")) {
        runConv2d(cur, 2 * ZC, H, W, "quant_conv", 1, 0, nxt, ho, wo);
        cur.swap(nxt);
    }
    // Posterior mean = first ZC channels
    out_z_chw.assign(cur.begin(), cur.begin() + (size_t)ZC * H * W);
    return true;
}

}  // namespace id46
