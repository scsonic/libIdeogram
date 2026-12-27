#pragma once
namespace id46 {
static const char* kOpenCLSource = R"ID46CL(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef cl_khr_subgroups
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

// -----------------------------------------------------------------------------
// 1. Adreno Zero-Spill 4x4 Register-Tiled W4A16 GEMM (hardware mad() f16)
//    Y[M, N] = X[M, K] @ W_q4^T  (+ optional bias[N] fp32)
//    Wq  : uint4 [K/32, N]  (32 x 4-bit unsigned ints in [0..15])
//    Wsm : half2 [K/32, N]  (scale, minv) where w = scale * q - minv
// -----------------------------------------------------------------------------
#define ID46_STEP_WORD(u0, u1, u2, u3, c_base) \
    { \
        const half4 x0a = X4[r0 * K4 + (c_base)] * (half4)(0.0625h); \
        const half4 x1a = X4[r1 * K4 + (c_base)] * (half4)(0.0625h); \
        const half4 x2a = X4[r2 * K4 + (c_base)] * (half4)(0.0625h); \
        const half4 x3a = X4[r3 * K4 + (c_base)] * (half4)(0.0625h); \
        s0 += (x0a.x + x0a.y) + (x0a.z + x0a.w); \
        s1 += (x1a.x + x1a.y) + (x1a.z + x1a.w); \
        s2 += (x2a.x + x2a.y) + (x2a.z + x2a.w); \
        s3 += (x3a.x + x3a.y) + (x3a.z + x3a.w); \
        half4 w; \
        w = (half4)((half)((u0) & 15u), (half)((u1) & 15u), (half)((u2) & 15u), (half)((u3) & 15u)); \
        d0 = mad((half4)(x0a.x), w, d0); d1 = mad((half4)(x1a.x), w, d1); d2 = mad((half4)(x2a.x), w, d2); d3 = mad((half4)(x3a.x), w, d3); \
        w = (half4)((half)(((u0) >> 4) & 15u), (half)(((u1) >> 4) & 15u), (half)(((u2) >> 4) & 15u), (half)(((u3) >> 4) & 15u)); \
        d0 = mad((half4)(x0a.y), w, d0); d1 = mad((half4)(x1a.y), w, d1); d2 = mad((half4)(x2a.y), w, d2); d3 = mad((half4)(x3a.y), w, d3); \
        w = (half4)((half)(((u0) >> 8) & 15u), (half)(((u1) >> 8) & 15u), (half)(((u2) >> 8) & 15u), (half)(((u3) >> 8) & 15u)); \
        d0 = mad((half4)(x0a.z), w, d0); d1 = mad((half4)(x1a.z), w, d1); d2 = mad((half4)(x2a.z), w, d2); d3 = mad((half4)(x3a.z), w, d3); \
        w = (half4)((half)(((u0) >> 12) & 15u), (half)(((u1) >> 12) & 15u), (half)(((u2) >> 12) & 15u), (half)(((u3) >> 12) & 15u)); \
        d0 = mad((half4)(x0a.w), w, d0); d1 = mad((half4)(x1a.w), w, d1); d2 = mad((half4)(x2a.w), w, d2); d3 = mad((half4)(x3a.w), w, d3); \
        const half4 x0b = X4[r0 * K4 + (c_base) + 1] * (half4)(0.0625h); \
        const half4 x1b = X4[r1 * K4 + (c_base) + 1] * (half4)(0.0625h); \
        const half4 x2b = X4[r2 * K4 + (c_base) + 1] * (half4)(0.0625h); \
        const half4 x3b = X4[r3 * K4 + (c_base) + 1] * (half4)(0.0625h); \
        s0 += (x0b.x + x0b.y) + (x0b.z + x0b.w); \
        s1 += (x1b.x + x1b.y) + (x1b.z + x1b.w); \
        s2 += (x2b.x + x2b.y) + (x2b.z + x2b.w); \
        s3 += (x3b.x + x3b.y) + (x3b.z + x3b.w); \
        w = (half4)((half)(((u0) >> 16) & 15u), (half)(((u1) >> 16) & 15u), (half)(((u2) >> 16) & 15u), (half)(((u3) >> 16) & 15u)); \
        d0 = mad((half4)(x0b.x), w, d0); d1 = mad((half4)(x1b.x), w, d1); d2 = mad((half4)(x2b.x), w, d2); d3 = mad((half4)(x3b.x), w, d3); \
        w = (half4)((half)(((u0) >> 20) & 15u), (half)(((u1) >> 20) & 15u), (half)(((u2) >> 20) & 15u), (half)(((u3) >> 20) & 15u)); \
        d0 = mad((half4)(x0b.y), w, d0); d1 = mad((half4)(x1b.y), w, d1); d2 = mad((half4)(x2b.y), w, d2); d3 = mad((half4)(x3b.y), w, d3); \
        w = (half4)((half)(((u0) >> 24) & 15u), (half)(((u1) >> 24) & 15u), (half)(((u2) >> 24) & 15u), (half)(((u3) >> 24) & 15u)); \
        d0 = mad((half4)(x0b.z), w, d0); d1 = mad((half4)(x1b.z), w, d1); d2 = mad((half4)(x2b.z), w, d2); d3 = mad((half4)(x3b.z), w, d3); \
        w = (half4)((half)(((u0) >> 28) & 15u), (half)(((u1) >> 28) & 15u), (half)(((u2) >> 28) & 15u), (half)(((u3) >> 28) & 15u)); \
        d0 = mad((half4)(x0b.w), w, d0); d1 = mad((half4)(x1b.w), w, d1); d2 = mad((half4)(x2b.w), w, d2); d3 = mad((half4)(x3b.w), w, d3); \
    }

__kernel void gemm_q4_w4a16(
    __global const half4* restrict X4,
    __global const uint4* restrict Wq,
    const uint q_off_u4,
    __global const half2* restrict Wsm,
    const uint sm_off_h2,
    __global half* restrict Y,
    const int M,
    const int N,
    const int K)
{
    const int n0 = get_global_id(0) << 2;
    const int m0 = get_global_id(1) << 2;
    if (n0 >= N || m0 >= M) return;

    const int K4 = K >> 2;
    const int nblocks = K >> 5;
    const int r0 = m0;
    const int r1 = min(m0 + 1, M - 1);
    const int r2 = min(m0 + 2, M - 1);
    const int r3 = min(m0 + 3, M - 1);

    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int kb = 0; kb < nblocks; ++kb) {
        const uint wbase = (uint)kb * (uint)N + (uint)n0;
        const half2 sm0 = Wsm[sm_off_h2 + wbase + 0];
        const half2 sm1 = Wsm[sm_off_h2 + wbase + 1];
        const half2 sm2 = Wsm[sm_off_h2 + wbase + 2];
        const half2 sm3 = Wsm[sm_off_h2 + wbase + 3];
        const float4 sc = (float4)((float)sm0.x, (float)sm1.x, (float)sm2.x, (float)sm3.x) * 16.0f;
        const float4 mn = (float4)((float)sm0.y, (float)sm1.y, (float)sm2.y, (float)sm3.y) * 16.0f;

        const uint4 q0 = Wq[q_off_u4 + wbase + 0];
        const uint4 q1 = Wq[q_off_u4 + wbase + 1];
        const uint4 q2 = Wq[q_off_u4 + wbase + 2];
        const uint4 q3 = Wq[q_off_u4 + wbase + 3];

        half4 d0 = (half4)(0.0h), d1 = (half4)(0.0h), d2 = (half4)(0.0h), d3 = (half4)(0.0h);
        half s0 = 0.0h, s1 = 0.0h, s2 = 0.0h, s3 = 0.0h;

        const int bx = kb << 3;
        ID46_STEP_WORD(q0.x, q1.x, q2.x, q3.x, bx + 0);
        ID46_STEP_WORD(q0.y, q1.y, q2.y, q3.y, bx + 2);
        ID46_STEP_WORD(q0.z, q1.z, q2.z, q3.z, bx + 4);
        ID46_STEP_WORD(q0.w, q1.w, q2.w, q3.w, bx + 6);

        acc0 = mad(sc, convert_float4(d0), mad(-mn, (float4)((float)s0), acc0));
        acc1 = mad(sc, convert_float4(d1), mad(-mn, (float4)((float)s1), acc1));
        acc2 = mad(sc, convert_float4(d2), mad(-mn, (float4)((float)s2), acc2));
        acc3 = mad(sc, convert_float4(d3), mad(-mn, (float4)((float)s3), acc3));
    }

    if (m0 + 0 < M) vstore4(convert_half4(clamp(acc0, -65000.0f, 65000.0f)), 0, Y + (ulong)(m0 + 0) * N + n0);
    if (m0 + 1 < M) vstore4(convert_half4(clamp(acc1, -65000.0f, 65000.0f)), 0, Y + (ulong)(m0 + 1) * N + n0);
    if (m0 + 2 < M) vstore4(convert_half4(clamp(acc2, -65000.0f, 65000.0f)), 0, Y + (ulong)(m0 + 2) * N + n0);
    if (m0 + 3 < M) vstore4(convert_half4(clamp(acc3, -65000.0f, 65000.0f)), 0, Y + (ulong)(m0 + 3) * N + n0);
}

// -----------------------------------------------------------------------------
// 2. FP16 GEMM for LoRA branch & small projections:
//    Y[m, n + y_col_off] = (add_to_y ? Y[...] : 0) + sum_k X[m, k] * W[n, k]
// -----------------------------------------------------------------------------
__kernel void gemm_fp16(
    __global const half* restrict X,
    __global const half* restrict W,
    const uint w_off_h,
    __global half* restrict Y,
    const int M,
    const int N,
    const int K,
    const int y_stride,
    const int y_col_off,
    const int add_to_y)
{
    const int n = get_global_id(0);
    const int m = get_global_id(1);
    if (n >= N || m >= M) return;

    const __global half* xr = X + (ulong)m * K;
    const __global half* wr = W + w_off_h + (ulong)n * K;
    float acc = 0.0f;
    int k = 0;
    for (; k + 3 < K; k += 4) {
        float4 xv = convert_float4(vload4(0, xr + k));
        float4 wv = convert_float4(vload4(0, wr + k));
        acc += dot(xv, wv);
    }
    for (; k < K; ++k) acc += (float)xr[k] * (float)wr[k];

    const ulong idx = (ulong)m * y_stride + y_col_off + n;
    if (add_to_y) acc += (float)Y[idx];
    Y[idx] = (half)acc;
}

// -----------------------------------------------------------------------------
// 3. Fused RMSNorm + AdaLN scale (1 + scale):
//    out[m, c] = (h[m, c] * rsqrt(mean(h^2) + eps) * norm_w[c]) * (1 + scale[c])
// -----------------------------------------------------------------------------
__kernel void rms_ada_norm(
    __global const half* restrict H,
    __global const float* restrict norm_w,
    const uint nw_off_f,
    __global const float* restrict scale_vec,
    const uint sc_off_f,
    __global half* restrict Out,
    const int M,
    const int D,
    const float eps)
{
    const int row = get_group_id(0);
    const int tid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= M) return;

    __local float smem[256];
    const __global half* hr = H + (ulong)row * D;
    __global half* orow = Out + (ulong)row * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += lsz) {
        float v = (float)hr[c];
        ss += v * v;
    }
    smem[tid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(smem[0] / (float)D + eps);
    for (int c = tid; c < D; c += lsz) {
        float v = (float)hr[c] * inv * norm_w[nw_off_f + c] * (1.0f + scale_vec[sc_off_f + c]);
        orow[c] = (half)clamp(v, -65000.0f, 65000.0f);
    }
}

// -----------------------------------------------------------------------------
// 4. Fused RMSNorm + tanh(gate) + Residual Add:
//    H[m, c] += (Y[m, c] * rsqrt(mean(Y^2) + eps) * norm_w[c]) * tgate[c]
// -----------------------------------------------------------------------------
__kernel void rms_norm_gate_add(
    __global half* restrict H,
    __global const half* restrict Y,
    __global const float* restrict norm_w,
    const uint nw_off_f,
    __global const float* restrict tgate,
    const uint tg_off_f,
    const int M,
    const int D,
    const float eps)
{
    const int row = get_group_id(0);
    const int tid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= M) return;

    __local float smem[256];
    __global half* hr = H + (ulong)row * D;
    const __global half* yr = Y + (ulong)row * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += lsz) {
        float v = (float)yr[c];
        ss += v * v;
    }
    smem[tid] = ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(smem[0] / (float)D + eps);
    for (int c = tid; c < D; c += lsz) {
        float normed = (float)yr[c] * inv * norm_w[nw_off_f + c];
        hr[c] = (half)clamp((float)hr[c] + normed * tgate[tg_off_f + c], -65000.0f, 65000.0f);
    }
}

// -----------------------------------------------------------------------------
// 5. QK RMSNorm + Split-Half mRoPE in-place on QKV[L, 3*D] (head_dim = 256)
//    Layout per token: [Q(18*256) | K(18*256) | V(18*256)]
// -----------------------------------------------------------------------------
__kernel void qk_norm_rope_d256(
    __global half* restrict QKV,
    __global const float* restrict norm_q,
    const uint nq_off_f,
    __global const float* restrict norm_k,
    const uint nk_off_f,
    __global const float* restrict rope_cos,
    __global const float* restrict rope_sin,
    const int L,
    const int H,
    const float eps)
{
    const int qk = get_group_id(0) & 1;         // 0=Q, 1=K
    const int head = (get_group_id(0) >> 1) % H;
    const int tok = (get_group_id(0) >> 1) / H;
    if (tok >= L) return;

    const int tid = get_local_id(0);  // 0..127 (half = 128)
    __local float smem[128];

    const int D = H * 256;
    __global half* p = QKV + (ulong)tok * (3 * D) + (ulong)(qk * D + head * 256);
    const float x0 = (float)p[tid];
    const float x1 = (float)p[tid + 128];

    smem[tid] = x0 * x0 + x1 * x1;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = rsqrt(smem[0] * (1.0f / 256.0f) + eps);
    const __global float* nw = (qk == 0) ? (norm_q + nq_off_f) : (norm_k + nk_off_f);
    const float nx0 = x0 * inv * nw[tid];
    const float nx1 = x1 * inv * nw[tid + 128];

    const float cs = rope_cos[(ulong)tok * 128 + tid];
    const float sn = rope_sin[(ulong)tok * 128 + tid];
    p[tid]       = (half)(nx0 * cs - nx1 * sn);
    p[tid + 128] = (half)(nx1 * cs + nx0 * sn);
}

// -----------------------------------------------------------------------------
// 6. Full Bidirectional FlashAttention-2 for head_dim = 256 (4-Query Register-Tiled)
//    Workgroup: 64 threads per (4 query tokens, head), each thread handles 4 dims
//    (tid*4 .. tid*4+3) across K/V sequence of length L.
//    - 4x fewer K/V global memory loads (1 K/V load serves 4 Q tokens)
//    - Zero barriers on wave64 Adreno via cl_khr_subgroups sub_group_reduce_add
//    - Supports Q-chunking (q_start, q_count) to avoid GPU TDR at 1088x1920 (L>10k)
// -----------------------------------------------------------------------------
__kernel void flash_attn_d256(
    __global const half* restrict QKV,
    __global half* restrict Out,
    const int L,
    const int H,
    const int q_start,
    const int q_count)
{
    const int head = get_group_id(0);
    const int q_rel = get_group_id(1) * 4;
    const int tid = get_local_id(0);  // 0..63
    if (head >= H || q_rel >= q_count) return;

    const int q0_idx = q_start + q_rel;
    const int q1_idx = min(q0_idx + 1, L - 1);
    const int q2_idx = min(q0_idx + 2, L - 1);
    const int q3_idx = min(q0_idx + 3, L - 1);
    if (q0_idx >= L) return;

    const int D = H * 256;
    const int stride3 = 3 * D;
    const ulong h_off = (ulong)head * 256 + (ulong)(tid * 4);

    const float4 q0 = convert_float4(vload4(0, QKV + (ulong)q0_idx * stride3 + h_off)) * 0.0625f;
    const float4 q1 = convert_float4(vload4(0, QKV + (ulong)q1_idx * stride3 + h_off)) * 0.0625f;
    const float4 q2 = convert_float4(vload4(0, QKV + (ulong)q2_idx * stride3 + h_off)) * 0.0625f;
    const float4 q3 = convert_float4(vload4(0, QKV + (ulong)q3_idx * stride3 + h_off)) * 0.0625f;

#ifndef cl_khr_subgroups
    __local float4 red[64];
#else
    __local float4 red[8];
#endif

    float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f), acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

    const ulong k_base = (ulong)D + h_off;
    const ulong v_base = (ulong)(2 * D) + h_off;

    for (int k_tok = 0; k_tok < L; ++k_tok) {
        const ulong row = (ulong)k_tok * stride3;
        const float4 kv = convert_float4(vload4(0, QKV + row + k_base));
        float s0 = dot(q0, kv);
        float s1 = dot(q1, kv);
        float s2 = dot(q2, kv);
        float s3 = dot(q3, kv);

#ifdef cl_khr_subgroups
        s0 = sub_group_reduce_add(s0);
        s1 = sub_group_reduce_add(s1);
        s2 = sub_group_reduce_add(s2);
        s3 = sub_group_reduce_add(s3);
        const uint nsg = get_num_sub_groups();
        if (nsg > 1u) {
            if (get_sub_group_local_id() == 0u) {
                red[get_sub_group_id()] = (float4)(s0, s1, s2, s3);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float4 tot = (float4)(0.0f);
            for (uint g = 0u; g < nsg; ++g) tot += red[g];
            s0 = tot.x; s1 = tot.y; s2 = tot.z; s3 = tot.w;
            barrier(CLK_LOCAL_MEM_FENCE);
        }
#else
        red[tid] = (float4)(s0, s1, s2, s3);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        s0 = red[0].x; s1 = red[0].y; s2 = red[0].z; s3 = red[0].w;
#endif

        const float4 vv = convert_float4(vload4(0, QKV + row + v_base));

        const float mn0 = fmax(m0, s0); const float a0 = exp(m0 - mn0); const float p0 = exp(s0 - mn0);
        l0 = l0 * a0 + p0; acc0 = acc0 * a0 + vv * p0; m0 = mn0;

        const float mn1 = fmax(m1, s1); const float a1 = exp(m1 - mn1); const float p1 = exp(s1 - mn1);
        l1 = l1 * a1 + p1; acc1 = acc1 * a1 + vv * p1; m1 = mn1;

        const float mn2 = fmax(m2, s2); const float a2 = exp(m2 - mn2); const float p2 = exp(s2 - mn2);
        l2 = l2 * a2 + p2; acc2 = acc2 * a2 + vv * p2; m2 = mn2;

        const float mn3 = fmax(m3, s3); const float a3 = exp(m3 - mn3); const float p3 = exp(s3 - mn3);
        l3 = l3 * a3 + p3; acc3 = acc3 * a3 + vv * p3; m3 = mn3;
    }

    const int q_end = min(q_start + q_count, L);
    vstore4(convert_half4(acc0 * (1.0f / l0)), 0, Out + (ulong)q0_idx * D + h_off);
    if (q0_idx + 1 < q_end) vstore4(convert_half4(acc1 * (1.0f / l1)), 0, Out + (ulong)(q0_idx + 1) * D + h_off);
    if (q0_idx + 2 < q_end) vstore4(convert_half4(acc2 * (1.0f / l2)), 0, Out + (ulong)(q0_idx + 2) * D + h_off);
    if (q0_idx + 3 < q_end) vstore4(convert_half4(acc3 * (1.0f / l3)), 0, Out + (ulong)(q0_idx + 3) * D + h_off);
}

// -----------------------------------------------------------------------------
// 7. SwiGLU: Out[m, c] = silu(W13[m, c]) * W13[m, c + MLP]
// -----------------------------------------------------------------------------
__kernel void swiglu_f16(
    __global const half* restrict W13,
    __global half* restrict Out,
    const int M,
    const int MLP)
{
    const int c = get_global_id(0);
    const int m = get_global_id(1);
    if (c >= MLP || m >= M) return;
    const ulong base = (ulong)m * (2 * MLP);
    const float g = (float)W13[base + c];
    const float u = (float)W13[base + MLP + c];
    const float sg = g / (1.0f + exp(-g));
    Out[(ulong)m * MLP + c] = (half)clamp(sg * u, -65000.0f, 65000.0f);
}

)ID46CL";
}  // namespace id46
