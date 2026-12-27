#!/usr/bin/env python3
"""Compile Ideogram 4.6 Vulkan Compute GLSL shaders to SPIR-V and embed in vk_shaders_spv.h."""
import os
import re
import subprocess
import tempfile

SHADER_TOOLS = os.path.expanduser("~/Library/Android/sdk/ndk/28.2.13676358/shader-tools/darwin-x86_64")
GLSLC = os.path.join(SHADER_TOOLS, "glslc")
SPIRV_DIS = os.path.join(SHADER_TOOLS, "spirv-dis")
SPIRV_AS = os.path.join(SHADER_TOOLS, "spirv-as")
SPIRV_VAL = os.path.join(SHADER_TOOLS, "spirv-val")
OUT_H = "/Users/scsonic/Documents/libIdeogram/ideogram/src/main/cpp/engine/vk_shaders_spv.h"

SHADERS = {
    "gemm_q4_w4a16": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 32, local_size_y = 2) in;
layout(binding = 0) readonly buffer BufX { float16_t X[]; };
layout(binding = 1) readonly buffer BufW { uvec4 Wq[]; };
layout(binding = 2) readonly buffer BufS { f16vec2 Wsm[]; };
layout(binding = 3) writeonly buffer BufY { float16_t Y[]; };
layout(push_constant) uniform PC {
    uint q_off_u4;
    uint sm_off_h2;
    int M;
    int N;
    int K;
} pc;
shared float sX[2][32];
void main() {
    int n = int(gl_GlobalInvocationID.x);
    int m = int(gl_GlobalInvocationID.y);
    int lx = int(gl_LocalInvocationID.x);
    int ly = int(gl_LocalInvocationID.y);
    int nblocks = pc.K >> 5;
    float acc = 0.0;
    for (int kb = 0; kb < nblocks; ++kb) {
        sX[ly][lx] = (m < pc.M) ? float(X[m * pc.K + kb * 32 + lx]) : 0.0;
        barrier();
        if (m < pc.M && n < pc.N) {
            uint widx = uint(kb) * uint(pc.N) + uint(n);
            uvec4 q = Wq[pc.q_off_u4 + widx];
            vec2 sm = vec2(Wsm[pc.sm_off_h2 + widx]);
            float dotv = 0.0;
            float xsum = 0.0;
            uint words[4] = uint[4](q.x, q.y, q.z, q.w);
            for (int wi = 0; wi < 4; ++wi) {
                uint u = words[wi];
                int base = wi * 8;
                for (int b = 0; b < 8; ++b) {
                    float xv = sX[ly][base + b];
                    xsum += xv;
                    dotv += xv * float((u >> (b * 4)) & 15u);
                }
            }
            acc += sm.x * dotv - sm.y * xsum;
        }
        barrier();
    }
    if (m < pc.M && n < pc.N) {
        Y[m * pc.N + n] = float16_t(acc);
    }
}
""",
    "quant_x_i8_blk32": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 32, local_size_y = 1) in;
layout(binding = 0) readonly buffer BufX { float16_t X[]; };
layout(binding = 1) writeonly buffer BufXq { uint Xq[]; };
layout(binding = 2) writeonly buffer BufXs { vec2 Xmeta[]; }; // (scale, xsum)
layout(push_constant) uniform PC { int M; int K; } pc;
shared float vals[32];
void main() {
    int kb = int(gl_WorkGroupID.x);
    int m  = int(gl_WorkGroupID.y);
    int t  = int(gl_LocalInvocationID.x);
    if (m >= pc.M) return;
    int nblocks = pc.K >> 5;
    float v = float(X[m * pc.K + kb * 32 + t]);
    vals[t] = v;
    barrier();
    if (t == 0) {
        float amax = 0.0;
        float xsum = 0.0;
        for (int i = 0; i < 32; ++i) {
            amax = max(amax, abs(vals[i]));
            xsum += vals[i];
        }
        float sc = max(amax / 127.0, 1e-8);
        float inv = 1.0 / sc;
        int out_base = (m * nblocks + kb) * 8;
        for (int w = 0; w < 8; ++w) {
            uint packed = 0u;
            for (int b = 0; b < 4; ++b) {
                int q = clamp(int(round(vals[w * 4 + b] * inv)), -127, 127);
                packed |= (uint(q & 0xFF) << (b * 8));
            }
            Xq[out_base + w] = packed;
        }
        Xmeta[m * nblocks + kb] = vec2(sc, xsum);
    }
}
""",
    "gemm_q4_w4a8_sdot": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 32, local_size_y = 2) in;
layout(binding = 0) readonly buffer BufXq { uint Xq[]; };
layout(binding = 1) readonly buffer BufXm { vec2 Xmeta[]; };
layout(binding = 2) readonly buffer BufW  { uvec4 Wq[]; };
layout(binding = 3) readonly buffer BufS  { f16vec2 Wsm[]; };
layout(binding = 4) writeonly buffer BufY { float16_t Y[]; };
layout(push_constant) uniform PC {
    uint q_off_u4;
    uint sm_off_h2;
    int M;
    int N;
    int K;
} pc;
shared uint sXq[2][8];
shared vec2 sXm[2];
int sdot4_stub(uint a, uint b) { return int(a ^ b); }
void main() {
    int n = int(gl_GlobalInvocationID.x);
    int m = int(gl_GlobalInvocationID.y);
    int lx = int(gl_LocalInvocationID.x);
    int ly = int(gl_LocalInvocationID.y);
    int nblocks = pc.K >> 5;
    float acc = 0.0;
    for (int kb = 0; kb < nblocks; ++kb) {
        if (m < pc.M && lx < 8) {
            sXq[ly][lx] = Xq[(m * nblocks + kb) * 8 + lx];
            if (lx == 0) sXm[ly] = Xmeta[m * nblocks + kb];
        }
        barrier();
        if (m < pc.M && n < pc.N) {
            uint widx = uint(kb) * uint(pc.N) + uint(n);
            uvec4 q = Wq[pc.q_off_u4 + widx];
            vec2 sm = vec2(Wsm[pc.sm_off_h2 + widx]);
            int idot = 0;
            uint u;
            u = q.x;
            idot += sdot4_stub(sXq[ly][0], ((u >> 0) & 15u) | (((u >> 4) & 15u) << 8) | (((u >> 8) & 15u) << 16) | (((u >> 12) & 15u) << 24));
            idot += sdot4_stub(sXq[ly][1], ((u >> 16) & 15u) | (((u >> 20) & 15u) << 8) | (((u >> 24) & 15u) << 16) | (((u >> 28) & 15u) << 24));
            u = q.y;
            idot += sdot4_stub(sXq[ly][2], ((u >> 0) & 15u) | (((u >> 4) & 15u) << 8) | (((u >> 8) & 15u) << 16) | (((u >> 12) & 15u) << 24));
            idot += sdot4_stub(sXq[ly][3], ((u >> 16) & 15u) | (((u >> 20) & 15u) << 8) | (((u >> 24) & 15u) << 16) | (((u >> 28) & 15u) << 24));
            u = q.z;
            idot += sdot4_stub(sXq[ly][4], ((u >> 0) & 15u) | (((u >> 4) & 15u) << 8) | (((u >> 8) & 15u) << 16) | (((u >> 12) & 15u) << 24));
            idot += sdot4_stub(sXq[ly][5], ((u >> 16) & 15u) | (((u >> 20) & 15u) << 8) | (((u >> 24) & 15u) << 16) | (((u >> 28) & 15u) << 24));
            u = q.w;
            idot += sdot4_stub(sXq[ly][6], ((u >> 0) & 15u) | (((u >> 4) & 15u) << 8) | (((u >> 8) & 15u) << 16) | (((u >> 12) & 15u) << 24));
            idot += sdot4_stub(sXq[ly][7], ((u >> 16) & 15u) | (((u >> 20) & 15u) << 8) | (((u >> 24) & 15u) << 16) | (((u >> 28) & 15u) << 24));
            acc += sm.x * (sXm[ly].x * float(idot)) - sm.y * sXm[ly].y;
        }
        barrier();
    }
    if (m < pc.M && n < pc.N) {
        Y[m * pc.N + n] = float16_t(acc);
    }
}
""",
    "gemm_fp16": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 16, local_size_y = 4) in;
layout(binding = 0) readonly buffer BufX { float16_t X[]; };
layout(binding = 1) readonly buffer BufW { float16_t W[]; };
layout(binding = 2) buffer BufY { float16_t Y[]; };
layout(push_constant) uniform PC {
    uint w_off_h;
    int M; int N; int K;
    int y_stride; int y_col_off; int add_to_y;
} pc;
void main() {
    int n = int(gl_GlobalInvocationID.x);
    int m = int(gl_GlobalInvocationID.y);
    if (n >= pc.N || m >= pc.M) return;
    float acc = 0.0;
    uint xbase = uint(m) * uint(pc.K);
    uint wbase = pc.w_off_h + uint(n) * uint(pc.K);
    for (int k = 0; k < pc.K; ++k) {
        acc += float(X[xbase + k]) * float(W[wbase + k]);
    }
    uint yidx = uint(m) * uint(pc.y_stride) + uint(pc.y_col_off + n);
    if (pc.add_to_y != 0) acc += float(Y[yidx]);
    Y[yidx] = float16_t(acc);
}
""",
    "rms_ada_norm": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 256, local_size_y = 1) in;
layout(binding = 0) readonly buffer BufH { float16_t H[]; };
layout(binding = 1) readonly buffer BufNW { float NW[]; };
layout(binding = 2) readonly buffer BufMod { float Mod[]; };
layout(binding = 3) writeonly buffer BufOut { float16_t Out[]; };
layout(push_constant) uniform PC {
    uint nw_off_f;
    uint sc_off_f;
    int M; int D; float eps;
} pc;
shared float smem[256];
void main() {
    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= pc.M) return;
    float ss = 0.0;
    uint base = uint(row) * uint(pc.D);
    for (int c = tid; c < pc.D; c += 256) {
        float v = float(H[base + c]);
        ss += v * v;
    }
    smem[tid] = ss;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier();
    }
    float inv = inversesqrt(smem[0] / float(pc.D) + pc.eps);
    for (int c = tid; c < pc.D; c += 256) {
        float v = float(H[base + c]) * inv * NW[pc.nw_off_f + c] * (1.0 + Mod[pc.sc_off_f + c]);
        Out[base + c] = float16_t(v);
    }
}
""",
    "rms_norm_gate_add": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 256, local_size_y = 1) in;
layout(binding = 0) buffer BufH { float16_t H[]; };
layout(binding = 1) readonly buffer BufY { float16_t Y[]; };
layout(binding = 2) readonly buffer BufNW { float NW[]; };
layout(binding = 3) readonly buffer BufMod { float Mod[]; };
layout(push_constant) uniform PC {
    uint nw_off_f;
    uint tg_off_f;
    int M; int D; float eps;
} pc;
shared float smem[256];
void main() {
    int row = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (row >= pc.M) return;
    float ss = 0.0;
    uint base = uint(row) * uint(pc.D);
    for (int c = tid; c < pc.D; c += 256) {
        float v = float(Y[base + c]);
        ss += v * v;
    }
    smem[tid] = ss;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier();
    }
    float inv = inversesqrt(smem[0] / float(pc.D) + pc.eps);
    for (int c = tid; c < pc.D; c += 256) {
        float normed = float(Y[base + c]) * inv * NW[pc.nw_off_f + c];
        H[base + c] = float16_t(float(H[base + c]) + normed * Mod[pc.tg_off_f + c]);
    }
}
""",
    "qk_norm_rope_d256": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 128, local_size_y = 1) in;
layout(binding = 0) buffer BufQKV { float16_t QKV[]; };
layout(binding = 1) readonly buffer BufNW { float NW[]; };
layout(binding = 2) readonly buffer BufCos { float Cos[]; };
layout(binding = 3) readonly buffer BufSin { float Sin[]; };
layout(push_constant) uniform PC {
    uint nq_off_f;
    uint nk_off_f;
    int L; int H; float eps;
} pc;
shared float smem[128];
void main() {
    int wg = int(gl_WorkGroupID.x);
    int qk = wg & 1;
    int head = (wg >> 1) % pc.H;
    int tok = (wg >> 1) / pc.H;
    if (tok >= pc.L) return;
    int tid = int(gl_LocalInvocationID.x);
    int D = pc.H * 256;
    uint base = uint(tok) * uint(3 * D) + uint(qk * D + head * 256);
    float x0 = float(QKV[base + tid]);
    float x1 = float(QKV[base + tid + 128]);
    smem[tid] = x0 * x0 + x1 * x1;
    barrier();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier();
    }
    float inv = inversesqrt(smem[0] * (1.0 / 256.0) + pc.eps);
    uint nw_off = (qk == 0) ? pc.nq_off_f : pc.nk_off_f;
    float nx0 = x0 * inv * NW[nw_off + tid];
    float nx1 = x1 * inv * NW[nw_off + tid + 128];
    float cs = Cos[uint(tok) * 128u + uint(tid)];
    float sn = Sin[uint(tok) * 128u + uint(tid)];
    QKV[base + tid]       = float16_t(nx0 * cs - nx1 * sn);
    QKV[base + tid + 128] = float16_t(nx1 * cs + nx0 * sn);
}
""",
    "flash_attn_d256": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 64, local_size_y = 1) in;
layout(binding = 0) readonly buffer BufQKV { float16_t QKV[]; };
layout(binding = 1) writeonly buffer BufOut { float16_t Out[]; };
layout(push_constant) uniform PC { int L; int H; } pc;
shared float red[64];
void main() {
    int head = int(gl_WorkGroupID.x);
    int q_tok = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (head >= pc.H || q_tok >= pc.L) return;
    int D = pc.H * 256;
    int s3 = 3 * D;
    uint qb = uint(q_tok) * uint(s3) + uint(head * 256 + tid * 4);
    vec4 qv = vec4(float(QKV[qb]), float(QKV[qb+1]), float(QKV[qb+2]), float(QKV[qb+3])) * 0.0625;
    vec4 acc = vec4(0.0);
    float m_i = -1e30;
    float l_i = 0.0;
    for (int kt = 0; kt < pc.L; ++kt) {
        uint kb = uint(kt) * uint(s3) + uint(D + head * 256 + tid * 4);
        vec4 kv = vec4(float(QKV[kb]), float(QKV[kb+1]), float(QKV[kb+2]), float(QKV[kb+3]));
        red[tid] = dot(qv, kv);
        barrier();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier();
        }
        float score = red[0];
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        uint vb = uint(kt) * uint(s3) + uint(2 * D + head * 256 + tid * 4);
        vec4 vv = vec4(float(QKV[vb]), float(QKV[vb+1]), float(QKV[vb+2]), float(QKV[vb+3]));
        acc = acc * alpha + vv * p;
        m_i = m_new;
        barrier();
    }
    vec4 res = acc / l_i;
    uint ob = uint(q_tok) * uint(D) + uint(head * 256 + tid * 4);
    Out[ob+0] = float16_t(res.x);
    Out[ob+1] = float16_t(res.y);
    Out[ob+2] = float16_t(res.z);
    Out[ob+3] = float16_t(res.w);
}
""",
    "swiglu_f16": r"""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
layout(local_size_x = 16, local_size_y = 4) in;
layout(binding = 0) readonly buffer BufW13 { float16_t W13[]; };
layout(binding = 1) writeonly buffer BufOut { float16_t Out[]; };
layout(push_constant) uniform PC { int M; int MLP; } pc;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    int m = int(gl_GlobalInvocationID.y);
    if (c >= pc.MLP || m >= pc.M) return;
    uint base = uint(m) * uint(2 * pc.MLP);
    float g = float(W13[base + c]);
    float u = float(W13[base + pc.MLP + c]);
    Out[uint(m) * uint(pc.MLP) + uint(c)] = float16_t((g / (1.0 + exp(-g))) * u);
}
""",
}

with tempfile.TemporaryDirectory() as td:
    lines = ["#pragma once", "#include <cstdint>", "namespace id46 {"]
    for name, src in SHADERS.items():
        comp_path = os.path.join(td, f"{name}.comp")
        spv_path = os.path.join(td, f"{name}.spv")
        with open(comp_path, "w") as f:
            f.write(src)
        env_flag = "--target-env=vulkan1.3" if "sdot" in name else "--target-env=vulkan1.1"
        subprocess.check_call([GLSLC, "-O", env_flag, comp_path, "-o", spv_path])
        if "sdot" in name:
            asm_path = os.path.join(td, f"{name}.spvasm")
            subprocess.check_call([SPIRV_DIS, spv_path, "-o", asm_path])
            s = open(asm_path).read().replace(
                "OpCapability Shader\n",
                "OpCapability Shader\n               OpCapability DotProduct\n               OpCapability DotProductInput4x8BitPacked\n",
            )
            asm_lines = s.splitlines()
            out_asm, idx, patched = [], 0, 0
            while idx < len(asm_lines):
                m = re.match(r"(\s*)(%\d+) = OpBitwiseXor %uint (%\d+) (%\d+)$", asm_lines[idx])
                if m and idx + 1 < len(asm_lines):
                    m2 = re.match(r"(\s*)(%\d+) = OpBitcast %int " + re.escape(m.group(2)) + r"$", asm_lines[idx + 1])
                    if m2:
                        out_asm.append(f"{m2.group(1)}{m2.group(2)} = OpSDot %int {m.group(3)} {m.group(4)} PackedVectorFormat4x8Bit")
                        idx += 2
                        patched += 1
                        continue
                out_asm.append(asm_lines[idx])
                idx += 1
            assert patched == 8, f"Expected 8 OpSDot patches, got {patched}"
            open(asm_path, "w").write("\n".join(out_asm) + "\n")
            subprocess.check_call([SPIRV_AS, "--target-env", "vulkan1.3", asm_path, "-o", spv_path])
            subprocess.check_call([SPIRV_VAL, "--target-env", "vulkan1.3", spv_path])
        raw = open(spv_path, "rb").read()
        words = [int.from_bytes(raw[i:i+4], "little") for i in range(0, len(raw), 4)]
        lines.append(f"static const uint32_t kSpv_{name}[{len(words)}] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i:i+8])
            lines.append(f"    {chunk},")
        lines.append("};")
        print(f"Compiled {name}: {len(words)*4} bytes")
    lines.append("}  // namespace id46")
    with open(OUT_H, "w") as f:
        f.write("\n".join(lines) + "\n")
print(f"Wrote {OUT_H}")
