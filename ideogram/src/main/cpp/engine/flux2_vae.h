#pragma once

#include "flux2_vae_format.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace id46 {

// Native C++17 Flux.2 AutoencoderKL (32-ch latents, 8x spatial scale) from ASFTFVAE container.
// Supports both decode (32-ch latent -> RGB u8) and encode (RGB u8 -> 32-ch latent for I2I).
class Flux2Vae {
public:
    Flux2Vae() = default;
    ~Flux2Vae() { unload(); }
    Flux2Vae(const Flux2Vae&) = delete;
    Flux2Vae& operator=(const Flux2Vae&) = delete;

    bool load(const std::string& asft_path, bool verbose = true);
    void unload();
    bool isLoaded() const { return fd_ >= 0; }
    bool isTaef2() const { return is_taef2_; }
    bool isTinyTaef2() const { return is_taef2_; }

    // Decode z_chw [32, lat_h, lat_w] fp32 -> rgb_u8 [lat_h*8, lat_w*8, 3]
    bool decode(const float* z_chw, int lat_h, int lat_w, std::vector<uint8_t>& out_rgb);

    // Encode rgb_u8 [H, W, 3] (H, W multiples of 8) -> z_chw [32, H/8, W/8] fp32 (posterior mean)
    bool encode(const uint8_t* rgb_u8, int H, int W, std::vector<float>& out_z_chw);

private:
    struct TensorInfo {
        uint32_t dtype;
        uint32_t ndim;
        uint32_t shape[4];
        uint64_t offset;
        uint64_t nbytes;
    };

    bool loadTensorF32(const std::string& name, std::vector<float>& out) const;
    bool hasTensor(const std::string& name) const { return toc_.count(name) > 0; }

    void runGroupNormSilu(const std::vector<float>& x, int C, int H, int W,
                          const std::string& prefix, bool silu, std::vector<float>& out) const;
    void runConv2d(const std::vector<float>& x, int Cin, int H, int W,
                   const std::string& prefix, int stride, int pad,
                   std::vector<float>& out, int& Hout, int& Wout) const;
    void runResnetBlock(const std::vector<float>& x, int Cin, int Cout, int H, int W,
                        const std::string& prefix, std::vector<float>& out) const;
    void runMidAttn(const std::vector<float>& x, int C, int H, int W,
                    const std::string& prefix, std::vector<float>& out) const;
    void runTaef2Block(const std::vector<float>& x, int H, int W,
                       const std::string& prefix, std::vector<float>& out) const;
    bool decodeTaef2(const float* z_chw, int lat_h, int lat_w, std::vector<uint8_t>& out_rgb);
    bool encodeTaef2(const uint8_t* rgb_u8, int H, int W, std::vector<float>& out_z_chw);

    int fd_ = -1;
    bool is_taef2_ = false;
    VaeFileHeader hdr_{};
    std::unordered_map<std::string, TensorInfo> toc_;
};

}  // namespace id46
