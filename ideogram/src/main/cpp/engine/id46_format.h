#pragma once

#include <cstdint>

namespace id46 {

constexpr uint32_t kPageSize = 4096;
constexpr uint32_t kFormatVersionQ4 = 1;  // Q4 -> GPU-coalesced uint4 [K/32, N, 16] + half2 [K/32, N, 2]
constexpr uint32_t kFormatVersionQ8 = 2;  // Q8 -> GPU-coalesced 2x uint4 [K/32, N, 32] + half2 [K/32, N, 2]

enum GlobalIdx : int {
    G_EMBED_IMG_IND    = 0,   // [2, 4608] fp32
    G_REF_LAT_IND      = 1,   // [2, 4608] fp32
    G_LLM_COND_NORM    = 2,   // [53248] fp32
    G_LLM_COND_PROJ_Q  = 3,   // [53248/32, 4608, 16] u8 (Q4 SoA)
    G_LLM_COND_PROJ_SM = 4,   // [53248/32, 4608, 2] fp16
    G_LLM_COND_PROJ_B  = 5,   // [4608] fp32
    G_INPUT_PROJ_W     = 6,   // [4608, 128] fp16
    G_INPUT_PROJ_B     = 7,   // [4608] fp32
    G_REF_PROJ_W       = 8,   // [4608, 512] fp16
    G_REF_PROJ_B       = 9,   // [4608] fp32
    G_T_MLP_IN_W       = 10,  // [4608, 4608] fp16
    G_T_MLP_IN_B       = 11,  // [4608] fp32
    G_T_MLP_OUT_W      = 12,  // [4608, 4608] fp16
    G_T_MLP_OUT_B      = 13,  // [4608] fp32
    G_ADALN_PROJ_W     = 14,  // [512, 4608] fp16
    G_ADALN_PROJ_B     = 15,  // [512] fp32
    G_FINAL_ADALN_W    = 16,  // [4608, 512] fp16
    G_FINAL_ADALN_B    = 17,  // [4608] fp32
    G_FINAL_LIN_W      = 18,  // [128, 4608] fp16
    G_FINAL_LIN_B      = 19,  // [128] fp32
    G_COUNT            = 20
};

enum LayerIdx : int {
    L_ATTN_NORM1 = 0,   // [4608] fp32
    L_ATTN_NORM2 = 1,   // [4608] fp32
    L_FFN_NORM1  = 2,   // [4608] fp32
    L_FFN_NORM2  = 3,   // [4608] fp32
    L_NORM_Q     = 4,   // [256] fp32
    L_NORM_K     = 5,   // [256] fp32
    L_ADALN_Q    = 6,   // [512/32, 18432, 16] u8
    L_ADALN_SM   = 7,   // [512/32, 18432, 2] fp16
    L_ADALN_B    = 8,   // [18432] fp32
    L_QKV_Q      = 9,   // [4608/32, 13824, 16] u8
    L_QKV_SM     = 10,  // [4608/32, 13824, 2] fp16
    L_O_Q        = 11,  // [4608/32, 4608, 16] u8
    L_O_SM       = 12,  // [4608/32, 4608, 2] fp16
    L_W13_Q      = 13,  // [4608/32, 24576, 16] u8
    L_W13_SM     = 14,  // [4608/32, 24576, 2] fp16
    L_W2_Q       = 15,  // [12288/32, 4608, 16] u8
    L_W2_SM      = 16,  // [12288/32, 4608, 2] fp16
    L_Q_LA       = 17,  // [R, 4608] fp16
    L_Q_LB       = 18,  // [4608, R] fp16
    L_K_LA       = 19,  // [R, 4608] fp16
    L_K_LB       = 20,  // [4608, R] fp16
    L_V_LA       = 21,  // [R, 4608] fp16
    L_V_LB       = 22,  // [4608, R] fp16
    L_O_LA       = 23,  // [R, 4608] fp16
    L_O_LB       = 24,  // [4608, R] fp16
    L_COUNT      = 25
};

#pragma pack(push, 1)
struct FileHeader {
    char     magic[8];          // "ASFTID46"
    uint32_t version;           // 1 = Q4, 2 = Q8
    uint32_t num_layers;        // 34
    uint32_t dim;               // 4608
    uint32_t heads;             // 18
    uint32_t head_dim;          // 256
    uint32_t mlp_dim;           // 12288
    uint32_t adaln_dim;         // 512
    uint32_t in_ch;             // 128
    uint32_t ref_in_ch;         // 512
    uint32_t llm_feat_dim;      // 53248
    uint32_t lora_rank;         // 32 (0 if no LoRA)
    uint32_t flags;             // bit 0: has_ref_proj
    uint64_t global_offset;
    uint64_t global_bytes;
    uint64_t layers_offset;
    uint64_t layer_stride;
    uint64_t global_offsets[G_COUNT];
    uint64_t layer_offsets[L_COUNT];
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) <= kPageSize, "FileHeader must fit in 4096 bytes");

}  // namespace id46
