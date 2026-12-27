#include "ideogram_pipeline.h"
#include "id46_math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <zlib.h>

namespace id46 {

namespace {

static double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void putBe32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back((v >> 24) & 0xFF);
    buf.push_back((v >> 16) & 0xFF);
    buf.push_back((v >> 8) & 0xFF);
    buf.push_back(v & 0xFF);
}

static void writePngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    putBe32(out, (uint32_t)len);
    size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0) out.insert(out.end(), data, data + len);
    uint32_t crc = (uint32_t)crc32(0L, out.data() + start, (uInt)(4 + len));
    putBe32(out, crc);
}

}  // namespace

bool IdeogramPipeline::writePngRgb(const std::string& path, const uint8_t* rgb, int width, int height) {
    std::vector<uint8_t> raw((size_t)height * (1 + (size_t)width * 3));
    for (int y = 0; y < height; ++y) {
        uint8_t* row = raw.data() + (size_t)y * (1 + (size_t)width * 3);
        row[0] = 0;  // filter None
        std::memcpy(row + 1, rgb + (size_t)y * width * 3, (size_t)width * 3);
    }
    uLongf zlen = compressBound((uLong)raw.size());
    std::vector<uint8_t> zbuf(zlen);
    if (compress2(zbuf.data(), &zlen, raw.data(), (uLong)raw.size(), 6) != Z_OK) return false;
    zbuf.resize(zlen);

    std::vector<uint8_t> png;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    putBe32(ihdr, (uint32_t)width);
    putBe32(ihdr, (uint32_t)height);
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    writePngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    writePngChunk(png, "IDAT", zbuf.data(), zbuf.size());
    writePngChunk(png, "IEND", nullptr, 0);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(png.data(), 1, png.size(), f) == png.size();
    std::fclose(f);
    return ok;
}

bool IdeogramPipeline::load(const std::string& model_dir, ComputeBackend backend, bool verbose, TextEncoderMode te_mode) {
    unload();
    model_dir_ = model_dir;

    const std::string tok_p   = model_dir + "/tokenizer.json";
    const std::string te4_p   = model_dir + "/qwen3-vl-4b-text-q4.asft";
    const std::string proj_p  = model_dir + "/proj_4b_to_8b_13tap.bin";
    const std::string te8_p   = model_dir + "/qwen3-vl-8b-text-q4.asft";
    const std::string dit_p   = model_dir + "/ideogram-4.6-dmd2-2step-q4.asft";
    const std::string tae_p   = model_dir + "/taef2-fp16.asft";
    const std::string vae_p   = model_dir + "/flux2-vae-fp16.asft";

    if (!tokenizer_.load(tok_p)) return false;

    auto tryLoad4B = [&]() -> bool {
        if (text_enc_.load(te4_p, verbose) && text_enc_.loadProjector4bTo8b(proj_p, verbose)) {
            active_te_name_ = "Qwen3-VL-4B + 13-Tap Projector";
            return true;
        }
        text_enc_.unload();
        return false;
    };
    auto tryLoad8B = [&]() -> bool {
        if (text_enc_.load(te8_p, verbose)) {
            active_te_name_ = "Qwen3-VL-8B Native";
            return true;
        }
        text_enc_.unload();
        return false;
    };

    bool te_ok = false;
    if (te_mode == TextEncoderMode::TE_4B) te_ok = tryLoad4B();
    else if (te_mode == TextEncoderMode::TE_8B) te_ok = tryLoad8B();
    else te_ok = tryLoad4B() || tryLoad8B();
    if (!te_ok) return false;

    if (!vae_.load(tae_p, verbose) && !vae_.load(vae_p, verbose)) return false;

    ComputeBackend chosen = backend;
    if (chosen == ComputeBackend::AUTO) {
        auto env = detectDeviceEnvironment(qnn_lib_dir_);
        chosen = env.recommended;
    }

    auto tryLoad = [&](ComputeBackend b) -> bool {
        switch (b) {
            case ComputeBackend::HYBRID:
                hybrid_dit_.setQnnLibDir(qnn_lib_dir_);
                if (hybrid_dit_.load(dit_p, verbose)) {
                    active_backend_ = ComputeBackend::HYBRID;
                    active_backend_name_ = hybrid_dit_.activeBackendName();
                    return true;
                }
                return false;
            case ComputeBackend::QNN_NPU:
                qnn_dit_.setQnnLibDir(qnn_lib_dir_);
                if (qnn_dit_.load(dit_p, verbose)) {
                    active_backend_ = ComputeBackend::QNN_NPU;
                    active_backend_name_ = qnn_dit_.activeBackendName();
                    return true;
                }
                return false;
            case ComputeBackend::OPENCL:
                if (cl_dit_.load(dit_p, verbose)) {
                    active_backend_ = ComputeBackend::OPENCL;
                    active_backend_name_ = "OpenCL (" + cl_dit_.deviceName() + ")";
                    return true;
                }
                return false;
            case ComputeBackend::VULKAN:
                if (vk_dit_.load(dit_p, verbose)) {
                    active_backend_ = ComputeBackend::VULKAN;
                    active_backend_name_ = std::string("Vulkan ") + (vk_dit_.usingW4A8() ? "W4A8 dp4a" : "W4A16") +
                                           " (" + vk_dit_.deviceName() + ")";
                    return true;
                }
                return false;
            case ComputeBackend::CPU:
            default:
                if (cpu_dit_.load(dit_p, verbose)) {
                    active_backend_ = ComputeBackend::CPU;
                    active_backend_name_ = "CPU (ARM64 NEON FP16)";
                    return true;
                }
                return false;
        }
    };

    if (!tryLoad(chosen)) {
        // Fallback chain: OpenCL -> Vulkan -> CPU
        if (!tryLoad(ComputeBackend::OPENCL) &&
            !tryLoad(ComputeBackend::VULKAN) &&
            !tryLoad(ComputeBackend::CPU)) {
            unload();
            return false;
        }
    }

    loaded_ = true;
    if (verbose) {
        printf("[IdeogramPipeline] Loaded! Active DiT backend: %s\n", active_backend_name_.c_str());
    }
    return true;
}

void IdeogramPipeline::unload() {
    cpu_dit_.unload();
    cl_dit_.unload();
    vk_dit_.unload();
    qnn_dit_.unload();
    hybrid_dit_.unload();
    vae_.unload();
    text_enc_.unload();
    loaded_ = false;
    active_backend_name_ = "none";
}

GenerateResult IdeogramPipeline::generate(const GenerateParams& params,
                                          std::function<void(int pct, const std::string& stage)> progress_cb) {
    GenerateResult res;
    if (!loaded_) {
        res.error = "Pipeline not loaded";
        return res;
    }
    if ((params.width % kSpatialMultiple) != 0 || (params.height % kSpatialMultiple) != 0) {
        res.error = "Width and height must be multiples of 16";
        return res;
    }
    if (active_backend_ == ComputeBackend::VULKAN) {
        vk_dit_.setUseW4A8(params.vulkan_w4a8);
    }

    double t_all0 = nowMs();
    res.width = params.width;
    res.height = params.height;
    res.backend_used = active_backend_name_;

    auto emit = [&](int pct, const std::string& st) {
        if (progress_cb) progress_cb(pct, st);
    };

    // 1. Text Encode (Qwen3-VL-8B 13-layer taps)
    emit(2, "Encoding prompt (Qwen3-VL 13-layer taps)...");
    double t_te0 = nowMs();
    bool has_ref = (params.ref_rgb != nullptr && params.ref_width > 0 && params.ref_height > 0);
    std::string formatted = formatPrompt(params.prompt, has_ref);
    auto token_ids = tokenizer_.encode(formatted);
    if (token_ids.empty()) {
        res.error = "Prompt tokenized to 0 tokens";
        return res;
    }
    const int l_text = (int)token_ids.size();

    std::vector<float> llm_feats;
    if (!text_enc_.encodeTaps(token_ids, llm_feats, [&](int li, int total) {
            emit(2 + (li * 18) / total, "Text Encoder layer " + std::to_string(li + 1) + "/" + std::to_string(total));
        })) {
        res.error = "Qwen3-VL text encoding failed";
        return res;
    }

    std::vector<uint16_t> cond_h;
    auto projText = [&](const float* f, int lt, std::vector<uint16_t>& out) -> bool {
        switch (active_backend_) {
            case ComputeBackend::HYBRID:  return hybrid_dit_.projectTextCond(f, lt, out);
            case ComputeBackend::OPENCL:  return cl_dit_.projectTextCond(f, lt, out);
            case ComputeBackend::VULKAN:  return vk_dit_.projectTextCond(f, lt, out);
            case ComputeBackend::QNN_NPU: return qnn_dit_.projectTextCond(f, lt, out);
            default:                      return cpu_dit_.projectTextCond(f, lt, out);
        }
    };
    if (!projText(llm_feats.data(), l_text, cond_h)) {
        res.error = "llm_cond_proj failed";
        return res;
    }
    {
        float mn = 1e30f, mx = -1e30f; int nans = 0;
        for (auto v : cond_h) { float f = fp16ToF32(v); if (!std::isfinite(f)) ++nans; else { mn = std::min(mn, f); mx = std::max(mx, f); } }
        printf("[Diag] cond_h (%d tok): min=%.3f max=%.3f non_finite=%d\n", l_text, mn, mx, nans);
    }
    llm_feats.clear();
    llm_feats.shrink_to_fit();

    // 1b. Optional Reference Image Encode (I2I Edit)
    int l_ref = 0;
    std::vector<std::pair<int, int>> ref_grids;
    if (has_ref) {
        emit(20, "Encoding reference image (Flux.2 VAE)...");
        std::vector<float> ref_z;
        if (!vae_.encode(params.ref_rgb, params.ref_height, params.ref_width, ref_z)) {
            res.error = "Reference image VAE encode failed";
            return res;
        }
        int lat_h = params.ref_height / kAeScaleFactor;
        int lat_w = params.ref_width / kAeScaleFactor;
        int gh = lat_h / kRefPatchSize;
        int gw = lat_w / kRefPatchSize;
        l_ref = gh * gw;
        ref_grids.push_back({gh, gw});
        auto ref_tok = refLatentNormPatchify4x4(ref_z.data(), lat_h, lat_w, 32, !vae_.isTaef2());
        std::vector<uint16_t> ref_h;
        bool ok = false;
        switch (active_backend_) {
            case ComputeBackend::HYBRID:  ok = hybrid_dit_.projectRefCond(ref_tok.data(), l_ref, ref_h); break;
            case ComputeBackend::OPENCL:  ok = cl_dit_.projectRefCond(ref_tok.data(), l_ref, ref_h); break;
            case ComputeBackend::VULKAN:  ok = vk_dit_.projectRefCond(ref_tok.data(), l_ref, ref_h); break;
            case ComputeBackend::QNN_NPU: ok = qnn_dit_.projectRefCond(ref_tok.data(), l_ref, ref_h); break;
            default:                      ok = cpu_dit_.projectRefCond(ref_tok.data(), l_ref, ref_h); break;
        }
        if (!ok) { res.error = "ref_latent_proj failed"; return res; }
        cond_h.insert(cond_h.end(), ref_h.begin(), ref_h.end());
    }
    res.te_ms = nowMs() - t_te0;

    // 2. DiT Denoising Loop (logit-normal schedule, Euler flow matching)
    double t_dit0 = nowMs();
    const int grid_h = params.height / kSpatialMultiple;
    const int grid_w = params.width / kSpatialMultiple;
    const int l_img = grid_h * grid_w;
    const int l_cond = l_text + l_ref;
    const int in_ch = 128;

    std::vector<float> rope_cos, rope_sin;
    buildMropeTables(256, l_text, l_ref, ref_grids, grid_h, grid_w, rope_cos, rope_sin);

    // Initial Gaussian noise N(0, 1)
    std::mt19937_64 rng((uint64_t)params.seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> z((size_t)l_img * in_ch);
    for (auto& v : z) v = norm(rng);

    const int steps = std::max(1, params.steps);
    auto schedule = logitNormalSchedule(params.height, params.width, steps);

    std::vector<float> vel;
    for (int s = 0; s < steps; ++s) {
        float t_val = schedule[steps - s];
        float s_val = schedule[steps - 1 - s];
        float delta = s_val - t_val;

        auto lcb = [&](int li, int total) {
            int base_pct = 22 + (s * 68) / steps;
            int step_span = 68 / steps;
            emit(base_pct + (li * step_span) / total,
                 "DiT step " + std::to_string(s + 1) + "/" + std::to_string(steps) +
                 " · layer " + std::to_string(li + 1) + "/" + std::to_string(total));
        };

        StepTimings st{};
        bool ok = false;
        switch (active_backend_) {
            case ComputeBackend::HYBRID:
                ok = hybrid_dit_.runStep(cond_h.data(), l_cond, z.data(), l_img, t_val,
                                         rope_cos.data(), rope_sin.data(), vel, &st, lcb);
                break;
            case ComputeBackend::OPENCL:
                ok = cl_dit_.runStep(cond_h.data(), l_cond, z.data(), l_img, t_val,
                                     rope_cos.data(), rope_sin.data(), vel, &st, lcb);
                break;
            case ComputeBackend::VULKAN:
                ok = vk_dit_.runStep(cond_h.data(), l_cond, z.data(), l_img, t_val,
                                     rope_cos.data(), rope_sin.data(), vel, &st, lcb);
                break;
            case ComputeBackend::QNN_NPU:
                ok = qnn_dit_.runStep(cond_h.data(), l_cond, z.data(), l_img, t_val,
                                      rope_cos.data(), rope_sin.data(), vel, &st, lcb);
                break;
            default:
                ok = cpu_dit_.runStep(cond_h.data(), l_cond, z.data(), l_img, t_val,
                                      rope_cos.data(), rope_sin.data(), vel, &st, lcb);
                break;
        }
        if (!ok) {
            res.error = "DiT step " + std::to_string(s + 1) + " failed";
            return res;
        }
        {
            float mn = 1e30f, mx = -1e30f; int nans = 0;
            for (float f : vel) { if (!std::isfinite(f)) ++nans; else { mn = std::min(mn, f); mx = std::max(mx, f); } }
            printf("[Diag] step %d vel: min=%.3f max=%.3f non_finite=%d (t=%.5f -> %.5f)\n", s + 1, mn, mx, nans, t_val, s_val);
        }
        for (size_t i = 0; i < z.size(); ++i) z[i] += delta * vel[i];
    }
    res.dit_ms = nowMs() - t_dit0;

    // 3. Unpatchify + Flux.2 VAE Decode (TAEF2 operates in normalized unit-variance latent space; skip BN scale/shift)
    emit(92, vae_.isTaef2() ? "Decoding image (TAEF2 Tiny VAE)..." : "Decoding image (Flux.2 VAE)...");
    double t_vae0 = nowMs();
    auto z_chw = denormUnpatchify2x2(z.data(), grid_h, grid_w, 32, !vae_.isTaef2());
    if (!vae_.decode(z_chw.data(), grid_h * 2, grid_w * 2, res.rgb)) {
        res.error = "Flux.2 VAE decode failed";
        return res;
    }
    res.vae_ms = nowMs() - t_vae0;
    res.total_ms = nowMs() - t_all0;
    double cur_rss = 0.0;
    readMemoryMB(cur_rss, res.peak_rss_mb);
    res.ok = true;
    emit(100, "Done!");
    return res;
}

}  // namespace id46
