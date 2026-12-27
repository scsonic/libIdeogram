#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace id46 {

inline constexpr double kDefaultMu = 1.25;
inline constexpr double kDefaultStd = 2.25;
inline constexpr double kDefaultAlpha = 0.25;
inline constexpr double kLogSnrMin = -15.0;
inline constexpr double kLogSnrMax = 18.0;
inline constexpr double kKnownPixels = 512.0 * 512.0;

inline constexpr int kPatchSize = 2;
inline constexpr int kRefPatchSize = 4;
inline constexpr int kAeScaleFactor = 8;
inline constexpr int kSpatialMultiple = kPatchSize * kAeScaleFactor;        // 16
inline constexpr int kRefSpatialMultiple = kRefPatchSize * kAeScaleFactor;  // 32
inline constexpr int kImagePositionOffset = 65536;

inline constexpr float kBlockRmsEps = 1e-5f;
inline constexpr float kCondFinalEps = 1e-6f;
inline constexpr double kRopeTheta = 5000000.0;
inline constexpr std::array<int, 3> kMropeSection = {24, 20, 20};
inline constexpr std::array<int, 13> kQwen3VlTapLayers = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35};

inline constexpr std::array<float, 128> kLatentShift = {
    0.01984364f,  0.10149707f,  0.29689495f,  0.27188619f,  -0.21445648f, -0.15979549f, 0.05021099f,  -0.15083604f,
    -0.15360136f, -0.20131799f, 0.01922352f,  0.0622626f,   0.10140969f,  -0.06739428f, 0.3758261f,   -0.233712f,
    0.35164491f,  -0.02590912f, -0.0271935f,  -0.10833897f, -0.1476848f,  -0.01130957f, -0.2298372f,  0.23526423f,
    -0.10893522f, 0.11957631f,  0.04047799f,  0.3134589f,   -0.17225064f, -0.18646109f, -0.34691978f, -0.03571246f,
    0.02583857f,  0.10190072f,  0.28402294f,  0.26952152f,  -0.21634675f, -0.17938656f, 0.04358909f,  -0.15007621f,
    -0.1548502f,  -0.18971131f, 0.02710861f,  0.05609494f,  0.10697846f,  -0.06854968f, 0.38167698f,  -0.24269937f,
    0.35705471f,  -0.03063305f, -0.02946109f, -0.11244286f, -0.14336038f, -0.01362137f, -0.21863696f, 0.23228983f,
    -0.11739769f, 0.11693044f,  0.02563311f,  0.31356594f,  -0.17420591f, -0.19006285f, -0.34905377f, -0.04025005f,
    0.01924137f,  0.07652984f,  0.2995608f,   0.2628057f,   -0.22011674f, -0.12715361f, 0.04879879f,  -0.14075719f,
    -0.15935895f, -0.2123584f,  0.01974813f,  0.05523547f,  0.10011992f,  -0.06428964f, 0.37781868f,  -0.21491644f,
    0.34254215f,  -0.03153528f, -0.0310082f,  -0.10761415f, -0.14730405f, -0.02475182f, -0.2285588f,  0.2515081f,
    -0.10445128f, 0.12446f,     0.07062869f,  0.30880162f,  -0.18016875f, -0.18869164f, -0.34533499f, -0.0129177f,
    0.02578168f,  0.07993659f,  0.28642181f,  0.26038408f,  -0.22459419f, -0.14820155f, 0.04059549f,  -0.14043529f,
    -0.16111187f, -0.2020305f,  0.02602069f,  0.04852717f,  0.10432153f,  -0.06309942f, 0.38402443f,  -0.22397003f,
    0.34814481f,  -0.03774432f, -0.03381438f, -0.11245691f, -0.14128767f, -0.02853208f, -0.21752016f, 0.24872463f,
    -0.11399775f, 0.1222687f,   0.05620835f,  0.309178f,    -0.18065738f, -0.19401479f, -0.34495114f, -0.01760592f,
};

inline constexpr std::array<float, 128> kLatentScale = {
    1.63933691f, 1.70204478f, 1.73642566f, 1.90004803f, 1.6675316f,  1.69059584f, 1.56853198f, 1.62314944f,
    1.89106626f, 1.58086668f, 1.60822129f, 1.60962993f, 1.63322129f, 1.56074359f, 1.73419528f, 1.7919265f,
    1.64040632f, 1.66802808f, 1.60390303f, 1.75480492f, 1.63187587f, 1.64334594f, 1.61722884f, 1.60146046f,
    1.63459219f, 1.55291476f, 1.68771497f, 1.68415657f, 1.78966054f, 1.66631641f, 1.65626686f, 1.65976433f,
    1.63487607f, 1.69513249f, 1.72933756f, 1.91310663f, 1.67035057f, 1.72286863f, 1.56719251f, 1.61934825f,
    1.88628859f, 1.56911539f, 1.59455129f, 1.60829869f, 1.62470611f, 1.56052853f, 1.73677003f, 1.77563606f,
    1.63732541f, 1.66370527f, 1.59508952f, 1.75153949f, 1.63029275f, 1.64517667f, 1.61659342f, 1.59722044f,
    1.64103121f, 1.5408531f,  1.68610394f, 1.67772755f, 1.78998563f, 1.66621713f, 1.65458955f, 1.66041308f,
    1.64710857f, 1.68163503f, 1.74000294f, 1.92784786f, 1.67411194f, 1.67395548f, 1.57406532f, 1.62199356f,
    1.87618195f, 1.5584375f,  1.57438785f, 1.61711053f, 1.63094305f, 1.55644029f, 1.73124302f, 1.80666627f,
    1.6463621f,  1.65932006f, 1.60816188f, 1.75682671f, 1.64695873f, 1.63121722f, 1.61380832f, 1.60478651f,
    1.63396035f, 1.53505068f, 1.65534289f, 1.67132281f, 1.80317197f, 1.6767314f,  1.65700938f, 1.68426259f,
    1.65339716f, 1.67540638f, 1.73298504f, 1.94067348f, 1.67893609f, 1.70635117f, 1.5730906f,  1.61928553f,
    1.87148809f, 1.56244866f, 1.56697152f, 1.61584394f, 1.62759496f, 1.55480378f, 1.73484107f, 1.79055143f,
    1.64688773f, 1.66121492f, 1.60135887f, 1.75254572f, 1.64798332f, 1.62989921f, 1.61381592f, 1.60792883f,
    1.63939668f, 1.53075757f, 1.65371318f, 1.66801185f, 1.80029087f, 1.67591476f, 1.65655173f, 1.68533454f,
};

inline float fp16ToF32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            f = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000 | (m << 13);
    } else {
        f = s | ((e + 112) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t f32ToFp16(float x) {
    uint32_t f;
    std::memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000;
    int32_t e = (int32_t)((f >> 23) & 0xFF) - 127 + 15;
    uint32_t m = f & 0x7FFFFF;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000) >> 13));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7C00);
    }
    return (uint16_t)(s | (e << 10) | ((m + 0x1000) >> 13));
}

inline float bf16RoundF32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

inline double ndtri(double p) {
    constexpr double a1 = -3.969683028665376e+01, a2 = 2.209460984245205e+02, a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02, a5 = -3.066479806614716e+01, a6 = 2.506628277459239e+00;
    constexpr double b1 = -5.447609879822406e+01, b2 = 1.615858368580409e+02, b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01, b5 = -1.328068155288572e+01;
    constexpr double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01, c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00, c5 = 4.374664141464968e+00, c6 = 2.938163982698783e+00;
    constexpr double d1 = 7.784695709041462e-03, d2 = 3.224671290700398e-01, d3 = 2.445134137142996e+00;
    constexpr double d4 = 3.754408661907416e+00;
    constexpr double p_low = 0.02425, p_high = 1.0 - p_low;
    double x = 0.0;
    if (p < p_low) {
        double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } else if (p <= p_high) {
        double q = p - 0.5, r = q * q;
        x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
             ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    double e = 0.5 * std::erfc(-x * 0.7071067811865475244) - p;
    double u = e * 2.5066282746310005024 * std::exp(0.5 * x * x);
    x -= u / (1.0 + 0.5 * x * u);
    return x;
}

inline std::vector<float> logitNormalSchedule(int height, int width, int steps,
                                              double mu = kDefaultMu,
                                              double std_v = kDefaultStd,
                                              double alpha = kDefaultAlpha) {
    // DMD2 2-step LoRA was distilled at up to 1 MP (1024x1024 / 768x1344).
    // At >1 MP (e.g. 1088x1920 = 2.09 MP), unclamped area pushes t_mid down to 0.145
    // (out-of-distribution for 2-step DMD2). Clamp effective pixels to 1024^2 for steps <= 2
    // so Step 1 -> Step 2 stays inside DMD2's trained [0.168, 0.223] sweet spot.
    double eff_pixels = double(height) * double(width);
    if (steps <= 2 && eff_pixels > 1024.0 * 1024.0) {
        eff_pixels = 1024.0 * 1024.0;
    }
    const double mean = mu + alpha * std::log(eff_pixels / kKnownPixels);
    const double t_min = 1.0 / (1.0 + std::exp(0.5 * kLogSnrMax));
    const double t_max = 1.0 / (1.0 + std::exp(0.5 * kLogSnrMin));
    std::vector<float> ts(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        float u = static_cast<float>(double(i) / double(steps));
        if (u <= 0.0f) ts[i] = static_cast<float>(t_max);
        else if (u >= 1.0f) ts[i] = static_cast<float>(t_min);
        else {
            double y = mean + std_v * ndtri(static_cast<double>(u));
            double t = (y > 700.0) ? 0.0 : ((y < -700.0) ? 1.0 : (1.0 / (1.0 + std::exp(y))));
            ts[i] = static_cast<float>(std::clamp(t, t_min, t_max));
        }
    }
    return ts;
}

inline std::vector<float> buildSinusoidalEmbeddings(float t_val, int emb_dim) {
    const int half = emb_dim / 2;
    const float log_scale = std::log(1e4f) / static_cast<float>(half - 1);
    const float scaled = 1e4f * bf16RoundF32(t_val);
    std::vector<float> out(emb_dim);
    for (int j = 0; j < half; ++j) {
        float arg = scaled * std::exp(-log_scale * static_cast<float>(j));
        out[j] = std::sin(arg);
        out[half + j] = std::cos(arg);
    }
    return out;
}

inline std::string formatPrompt(const std::string& prompt, bool has_refs) {
    std::string out = "<|im_start|>user\n" + prompt + "<|im_end|>\n";
    if (!has_refs) out += "<|im_start|>assistant\n";
    return out;
}

inline void buildMropeTables(int head_dim, int l_text, int l_ref,
                             const std::vector<std::pair<int, int>>& ref_grids,
                             int grid_h, int grid_w,
                             std::vector<float>& cos_out, std::vector<float>& sin_out) {
    const int half = head_dim / 2;
    const int l_img = grid_h * grid_w;
    const int l_total = l_text + l_ref + l_img;

    std::vector<double> inv_freq(half);
    for (int k = 0; k < half; ++k) {
        inv_freq[k] = 1.0 / std::pow(kRopeTheta, double(2 * k) / double(head_dim));
    }

    std::vector<std::array<int, 3>> pos(l_total);
    int cursor = 0;
    for (int i = 0; i < l_text; ++i) pos[cursor++] = {i, i, i};
    if (l_ref > 0) {
        std::vector<std::array<int, 3>> ref_raw;
        ref_raw.reserve(l_ref);
        int next_start = 0;
        int min_pos = std::numeric_limits<int>::max();
        for (const auto& [gh, gw] : ref_grids) {
            int offset = next_start + 1;
            for (int r = 0; r < gh; ++r) {
                for (int c = 0; c < gw; ++c) {
                    int pt = offset, ph = offset + r, pw = offset + c;
                    min_pos = std::min(min_pos, std::min(pt, std::min(ph, pw)));
                    ref_raw.push_back({pt, ph, pw});
                }
            }
            next_start = offset + std::max(gh, gw);
        }
        int shift = l_text - min_pos;
        for (const auto& p : ref_raw) pos[cursor++] = {p[0] + shift, p[1] + shift, p[2] + shift};
    }
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            pos[cursor++] = {kImagePositionOffset, kImagePositionOffset + r, kImagePositionOffset + c};
        }
    }

    const int h_end = std::min(half, kMropeSection[1] * 3);
    const int w_end = std::min(half, kMropeSection[2] * 3);
    cos_out.resize((size_t)l_total * half);
    sin_out.resize((size_t)l_total * half);
    for (int tok = 0; tok < l_total; ++tok) {
        double ft = (double)pos[tok][0], fh = (double)pos[tok][1], fw = (double)pos[tok][2];
        float* cr = cos_out.data() + (size_t)tok * half;
        float* sr = sin_out.data() + (size_t)tok * half;
        for (int k = 0; k < half; ++k) {
            double pa = ft;
            if (k < h_end && (k % 3) == 1) pa = fh;
            else if (k < w_end && (k % 3) == 2) pa = fw;
            double ang = pa * inv_freq[k];
            cr[k] = (float)std::cos(ang);
            sr[k] = (float)std::sin(ang);
        }
    }
}

inline std::vector<float> denormUnpatchify2x2(const float* z_tok, int grid_h, int grid_w, int ae_ch = 32, bool apply_bn = true) {
    const int token_dim = 4 * ae_ch;  // 128
    const int lh = grid_h * 2;
    const int lw = grid_w * 2;
    std::vector<float> z_chw((size_t)ae_ch * lh * lw);
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            const float* src = z_tok + ((size_t)r * grid_w + c) * token_dim;
            for (int pi = 0; pi < 2; ++pi) {
                for (int pj = 0; pj < 2; ++pj) {
                    int sub = (pi << 1) + pj;
                    int y = r * 2 + pi, x = c * 2 + pj;
                    for (int ch = 0; ch < ae_ch; ++ch) {
                        int feat = sub * ae_ch + ch;
                        float v = apply_bn ? (src[feat] * kLatentScale[feat] + kLatentShift[feat]) : src[feat];
                        z_chw[((size_t)ch * lh + y) * lw + x] = v;
                    }
                }
            }
        }
    }
    return z_chw;
}

inline std::vector<float> refLatentNormPatchify4x4(const float* z_chw, int lat_h, int lat_w, int ae_ch = 32, bool apply_bn = true) {
    // Reference images use 4x4 spatial patches over 32-ch VAE latents -> 512 dims per token.
    // Full Flux.2 VAE requires kLatentShift/kLatentScale normalization; TAEF2 operates directly in normalized space.
    const int gh = lat_h / 4;
    const int gw = lat_w / 4;
    const int out_dim = 16 * ae_ch;  // 512
    std::vector<float> out((size_t)gh * gw * out_dim);
    for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
            float* dst = out.data() + ((size_t)r * gw + c) * out_dim;
            for (int pi = 0; pi < 4; ++pi) {
                for (int pj = 0; pj < 4; ++pj) {
                    int sub4 = pi * 4 + pj;
                    int sub2 = (pi % 2) * 2 + (pj % 2);
                    int y = r * 4 + pi, x = c * 4 + pj;
                    for (int ch = 0; ch < ae_ch; ++ch) {
                        int feat2 = sub2 * ae_ch + ch;
                        float v = z_chw[((size_t)ch * lat_h + y) * lat_w + x];
                        dst[sub4 * ae_ch + ch] = apply_bn ? ((v - kLatentShift[feat2]) / kLatentScale[feat2]) : v;
                    }
                }
            }
        }
    }
    return out;
}

inline void readMemoryMB(double& cur_rss_mb, double& peak_rss_mb) {
    cur_rss_mb = peak_rss_mb = 0.0;
#if defined(__linux__) || defined(__ANDROID__)
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (std::sscanf(line, "VmRSS: %ld kB", &kb) == 1) cur_rss_mb = kb / 1024.0;
        else if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) peak_rss_mb = kb / 1024.0;
    }
    std::fclose(f);
#endif
}

}  // namespace id46
