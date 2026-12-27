#pragma once

#include <cstdint>

namespace id46 {

// ASFT format for Qwen3-VL-8B Text-Only Encoder (13-layer taps for Ideogram 4.6)
// Magic: "ASFTQ3VL", version 1 = Q4 SoA (block 32)
enum TeLayerIdx : int {
    TE_INPUT_NORM = 0,   // [4096] fp32
    TE_POST_NORM  = 1,   // [4096] fp32
    TE_Q_NORM     = 2,   // [128] fp32
    TE_K_NORM     = 3,   // [128] fp32
    TE_Q_Q        = 4,   // [4096/32, 4096, 16] u8
    TE_Q_SM       = 5,   // [4096/32, 4096, 2] fp16
    TE_K_Q        = 6,   // [4096/32, 1024, 16] u8
    TE_K_SM       = 7,   // [4096/32, 1024, 2] fp16
    TE_V_Q        = 8,   // [4096/32, 1024, 16] u8
    TE_V_SM       = 9,   // [4096/32, 1024, 2] fp16
    TE_O_Q        = 10,  // [4096/32, 4096, 16] u8
    TE_O_SM       = 11,  // [4096/32, 4096, 2] fp16
    TE_GATE_Q     = 12,  // [4096/32, 12288, 16] u8
    TE_GATE_SM    = 13,  // [4096/32, 12288, 2] fp16
    TE_UP_Q       = 14,  // [4096/32, 12288, 16] u8
    TE_UP_SM      = 15,  // [4096/32, 12288, 2] fp16
    TE_DOWN_Q     = 16,  // [12288/32, 4096, 16] u8
    TE_DOWN_SM    = 17,  // [12288/32, 4096, 2] fp16
    TE_L_COUNT    = 18
};

#pragma pack(push, 1)
struct TeFileHeader {
    char     magic[8];          // "ASFTQ3VL"
    uint32_t version;           // 1 = Q4
    uint32_t vocab_size;        // 151936
    uint32_t num_layers;        // 36
    uint32_t dim;               // 4096
    uint32_t heads;             // 32
    uint32_t kv_heads;          // 8
    uint32_t head_dim;          // 128
    uint32_t mlp_dim;           // 12288
    float    rms_eps;           // 1e-6
    float    rope_theta;        // 5000000.0
    uint64_t embed_offset;      // row-wise Q4: each row = [dim/32 * 16] u8 + [dim/32 * 4] fp16 = 2560 bytes/token
    uint64_t embed_row_bytes;   // 2560
    uint64_t final_norm_offset; // [dim] fp32
    uint64_t layers_offset;     // 4KB aligned
    uint64_t layer_stride;      // 4KB aligned
    uint64_t layer_offsets[TE_L_COUNT];
};
#pragma pack(pop)

static_assert(sizeof(TeFileHeader) <= 4096, "TeFileHeader must fit in 4096 bytes");

#pragma pack(push, 1)
struct Proj4bHeader {
    char     magic[8];      // "ASFTPRJ1"
    uint32_t version;       // 1 = Q4 SoA
    uint32_t num_taps;      // 13
    uint32_t d_in;          // 2560
    uint32_t d_out;         // 4096
    uint64_t data_offset;   // 4096
    uint64_t tap_stride;    // 4KB aligned per tap
    uint64_t off_sm;        // relative to tap start
    uint64_t off_b;         // relative to tap start
};
#pragma pack(pop)

static_assert(sizeof(Proj4bHeader) <= 4096, "Proj4bHeader must fit in 4096 bytes");

}  // namespace id46
