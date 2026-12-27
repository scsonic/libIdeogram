#pragma once

#include <cstdint>

namespace id46 {

// ASFT format for Flux.2 VAE (AutoencoderKLFlux2, 32-ch latents, FP16 weights)
// Magic: "ASFTFVAE", version 1
constexpr uint32_t kVaeMaxTensors = 512;

#pragma pack(push, 1)
struct VaeTensorEntry {
    char     name[96];
    uint32_t dtype;    // 0 = fp32, 1 = fp16
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t offset;   // relative to file start, 64-byte aligned
    uint64_t nbytes;
};

struct VaeFileHeader {
    char     magic[8];     // "ASFTFVAE"
    uint32_t version;      // 1
    uint32_t num_tensors;
    uint32_t ch;           // 128
    uint32_t z_channels;   // 32
    uint32_t norm_groups;  // 32
    float    eps;          // 1e-6
    uint64_t toc_offset;   // 4096
    uint64_t data_offset;  // 4KB aligned
};
#pragma pack(pop)

static_assert(sizeof(VaeFileHeader) <= 4096, "VaeFileHeader must fit in 4096 bytes");

}  // namespace id46
