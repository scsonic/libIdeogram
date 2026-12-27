#!/usr/bin/env python3
"""
ASFT (Android-Optimized Streaming Format for Tensors) — Ideogram 4.6 Converter
------------------------------------------------------------------------------
1. DiT: Packs Ideogram-4.6-dev GGUF (Q4_K_M) + DMD2 2-step LoRA into a 4KB-aligned
   `.asft` layer-streaming container (magic "ASFTID46", version 1 = Q4 W4A16).
2. Text Encoder: Packs Qwen3-VL-8B text-only (36 layers, 13-layer tap support) into
   a 4KB-aligned `.asft` container (magic "ASFTQ3VL", version 1 = Q4 W4A16).
3. VAE: Packs Flux.2 AutoencoderKL (32-ch latents) into `.asft` (magic "ASFTFVAE").
"""
import argparse
import os
import struct
import time
import numpy as np
import gguf
from safetensors import safe_open

PAGE = 4096
ALIGN64 = 64

ASFT_ID46_MAGIC = b"ASFTID46"
ASFT_Q3VL_MAGIC = b"ASFTQ3VL"
ASFT_FVAE_MAGIC = b"ASFTFVAE"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def load_gguf_f32(tensor) -> np.ndarray:
    data = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    shape = [int(x) for x in reversed(tensor.shape.tolist())]
    return np.ascontiguousarray(data, dtype=np.float32).reshape(shape)


def quantize_f32_to_q4_soa(w_f32: np.ndarray):
    """Quantize [oc, ic] float32 weight to per-32 unsigned 4-bit SoA:
       w ≈ scale * q - minv  (q in [0..15])
       q_packed  : uint8  [ic//32, oc, 16]
       scale_min : float16[ic//32, oc, 2]
    """
    oc, ic = w_f32.shape
    kb = ic // 32
    wb = w_f32.reshape(oc, kb, 32)
    wmin = np.min(wb, axis=-1)
    wmax = np.max(wb, axis=-1)
    # Ensure minv >= 0 and scale >= 0 so w = scale*q - minv covers [wmin, wmax]
    minv = -wmin
    rng = np.maximum(wmax - wmin, 1e-8)
    scale = (rng / 15.0).astype(np.float32)
    inv_s = 1.0 / scale
    q = np.clip(np.round((wb + minv[..., None]) * inv_s[..., None]), 0, 15).astype(np.uint8)
    q_packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).transpose(1, 0, 2)
    q_packed = np.ascontiguousarray(q_packed, dtype=np.uint8)
    sm = np.ascontiguousarray(np.stack([scale.T, minv.T], axis=-1).astype(np.float16))
    return q_packed, sm


def q4k_to_gpu_soa(raw_bytes, oc: int, ic: int):
    """Lossless GGUF Q4_K -> GPU-coalesced SoA:
       q_packed  : uint8  [ic//32, oc, 16]
       scale_min : float16[ic//32, oc, 2]  where w = scale * q - minv
    """
    nb = ic // 256
    b = np.ascontiguousarray(raw_bytes).reshape(oc, nb, 144)
    d = b[:, :, 0:2].copy().view(np.float16)[..., 0].astype(np.float32)
    dmin = b[:, :, 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    s = b[:, :, 4:16].astype(np.uint16)
    qs = b[:, :, 16:144]

    sc = np.empty((oc, nb, 8), np.float32)
    mn = np.empty((oc, nb, 8), np.float32)
    for j in range(4):
        sc[..., j] = s[..., j] & 63
        mn[..., j] = s[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (s[..., j + 4] & 0xF) | ((s[..., j - 4] >> 6) << 4)
        mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)

    scale = (d[..., None] * sc).reshape(oc, ic // 32)
    minv = (dmin[..., None] * mn).reshape(oc, ic // 32)

    q = np.empty((oc, nb, 8, 32), np.uint8)
    for c in range(4):
        ql = qs[:, :, 32 * c:32 * c + 32]
        q[:, :, 2 * c] = ql & 0xF
        q[:, :, 2 * c + 1] = ql >> 4
    q = q.reshape(oc, ic // 32, 32)

    q_packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).transpose(1, 0, 2)
    q_packed = np.ascontiguousarray(q_packed, dtype=np.uint8)
    sm = np.ascontiguousarray(np.stack([scale.T, minv.T], axis=-1).astype(np.float16))
    return q_packed, sm


def gguf_tensor_to_q4_soa(tensor, oc: int, ic: int):
    if tensor.tensor_type == gguf.GGMLQuantizationType.Q4_K:
        return q4k_to_gpu_soa(tensor.data, oc, ic)
    return quantize_f32_to_q4_soa(load_gguf_f32(tensor))


def convert_dit(gguf_path: str, lora_path: str, out_path: str, lora_scale: float = 1.0):
    t0 = time.time()
    reader = gguf.GGUFReader(gguf_path)
    gt = {t.name.removeprefix("model.diffusion_model."): t for t in reader.tensors}

    lora_t = {}
    rank = 0
    if lora_path:
        with safe_open(lora_path, framework="pt") as f:
            for k in f.keys():
                lora_t[k] = f.get_tensor(k).float().numpy()
        sample_a = lora_t["transformer.layers.0.attention.to_q.lora_A.weight"]
        rank = int(sample_a.shape[0])

    NUM_LAYERS = 34
    DIM = 4608
    HEADS = 18
    HEAD_DIM = 256
    MLP = 12288
    ADALN_DIM = 512
    IN_CH = 128
    REF_IN_CH = 512
    LLM_FEAT_DIM = 53248

    print(f"[ASFT-ID46] Packing {NUM_LAYERS} layers (Q4 W4A16 + DMD2 LoRA r={rank}) -> {out_path}", flush=True)

    # Quantize llm_cond_proj [4608, 53248] -> Q4 SoA (122.9 MiB instead of 491.5 MiB)
    llm_q, llm_sm = gguf_tensor_to_q4_soa(gt["llm_cond_proj.weight"], DIM, LLM_FEAT_DIM)

    has_ref = "ref_latent_proj.weight" in gt
    ref_w = load_gguf_f32(gt["ref_latent_proj.weight"]).astype(np.float16) if has_ref else np.zeros((DIM, REF_IN_CH), np.float16)
    ref_b = load_gguf_f32(gt["ref_latent_proj.bias"]).astype(np.float32) if has_ref else np.zeros((DIM,), np.float32)

    global_items = [
        ("embed_img_ind", load_gguf_f32(gt["embed_image_indicator.weight"]).astype(np.float32)),
        ("ref_lat_ind", load_gguf_f32(gt["reference_latent_indicator.weight"]).astype(np.float32)),
        ("llm_cond_norm", load_gguf_f32(gt["llm_cond_norm.weight"]).astype(np.float32)),
        ("llm_cond_proj_q", llm_q),
        ("llm_cond_proj_sm", llm_sm),
        ("llm_cond_proj_b", load_gguf_f32(gt["llm_cond_proj.bias"]).astype(np.float32)),
        ("input_proj_w", load_gguf_f32(gt["input_proj.weight"]).astype(np.float16)),
        ("input_proj_b", load_gguf_f32(gt["input_proj.bias"]).astype(np.float32)),
        ("ref_proj_w", ref_w),
        ("ref_proj_b", ref_b),
        ("t_mlp_in_w", load_gguf_f32(gt["t_embedding.mlp_in.weight"]).astype(np.float16)),
        ("t_mlp_in_b", load_gguf_f32(gt["t_embedding.mlp_in.bias"]).astype(np.float32)),
        ("t_mlp_out_w", load_gguf_f32(gt["t_embedding.mlp_out.weight"]).astype(np.float16)),
        ("t_mlp_out_b", load_gguf_f32(gt["t_embedding.mlp_out.bias"]).astype(np.float32)),
        ("adaln_proj_w", load_gguf_f32(gt["adaln_proj.weight"]).astype(np.float16)),
        ("adaln_proj_b", load_gguf_f32(gt["adaln_proj.bias"]).astype(np.float32)),
        ("final_adaln_w", load_gguf_f32(gt["final_layer.adaln_modulation.weight"]).astype(np.float16)),
        ("final_adaln_b", load_gguf_f32(gt["final_layer.adaln_modulation.bias"]).astype(np.float32)),
        ("final_lin_w", load_gguf_f32(gt["final_layer.linear.weight"]).astype(np.float16)),
        ("final_lin_b", load_gguf_f32(gt["final_layer.linear.bias"]).astype(np.float32)),
    ]
    assert len(global_items) == 20

    global_offsets = []
    cur = 0
    for _, arr in global_items:
        cur = align_up(cur, ALIGN64)
        global_offsets.append(cur)
        cur += arr.nbytes
    global_bytes = align_up(cur, PAGE)

    layer_shapes = [
        ("attn_norm1", DIM * 4),
        ("attn_norm2", DIM * 4),
        ("ffn_norm1", DIM * 4),
        ("ffn_norm2", DIM * 4),
        ("norm_q", HEAD_DIM * 4),
        ("norm_k", HEAD_DIM * 4),
        ("adaln_q", (ADALN_DIM // 32) * (4 * DIM) * 16),
        ("adaln_sm", (ADALN_DIM // 32) * (4 * DIM) * 4),
        ("adaln_b", (4 * DIM) * 4),
        ("qkv_q", (DIM // 32) * (3 * DIM) * 16),
        ("qkv_sm", (DIM // 32) * (3 * DIM) * 4),
        ("o_q", (DIM // 32) * DIM * 16),
        ("o_sm", (DIM // 32) * DIM * 4),
        ("w13_q", (DIM // 32) * (2 * MLP) * 16),
        ("w13_sm", (DIM // 32) * (2 * MLP) * 4),
        ("w2_q", (MLP // 32) * DIM * 16),
        ("w2_sm", (MLP // 32) * DIM * 4),
        ("q_la", rank * DIM * 2),
        ("q_lb", DIM * rank * 2),
        ("k_la", rank * DIM * 2),
        ("k_lb", DIM * rank * 2),
        ("v_la", rank * DIM * 2),
        ("v_lb", DIM * rank * 2),
        ("o_la", rank * DIM * 2),
        ("o_lb", DIM * rank * 2),
    ]
    assert len(layer_shapes) == 25

    layer_offsets = []
    lcur = 0
    for _, nbytes in layer_shapes:
        lcur = align_up(lcur, ALIGN64)
        layer_offsets.append(lcur)
        lcur += nbytes
    layer_stride = align_up(lcur, PAGE)

    global_offset = PAGE
    layers_offset = global_offset + global_bytes
    flags = 1 if has_ref else 0
    total_bytes = layers_offset + NUM_LAYERS * layer_stride
    print(f"[ASFT-ID46] global={global_bytes/1048576:.1f} MiB, layer_stride={layer_stride/1048576:.2f} MiB, "
          f"total={total_bytes/1073741824:.2f} GiB", flush=True)

    hdr = struct.pack(
        "<8s12I4Q20Q25Q",
        ASFT_ID46_MAGIC,
        1, NUM_LAYERS, DIM, HEADS, HEAD_DIM, MLP, ADALN_DIM, IN_CH, REF_IN_CH, LLM_FEAT_DIM, rank, flags,
        global_offset, global_bytes, layers_offset, layer_stride,
        *global_offsets,
        *layer_offsets,
    )
    assert len(hdr) <= PAGE
    hdr = hdr + b"\x00" * (PAGE - len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        gbuf = bytearray(global_bytes)
        for off, (_, arr) in zip(global_offsets, global_items):
            b = arr.tobytes()
            gbuf[off:off + len(b)] = b
        f.write(gbuf)
        del gbuf

        lbuf = bytearray(layer_stride)
        for i in range(NUM_LAYERS):
            p = f"layers.{i}."
            def put(idx, arr):
                b = np.ascontiguousarray(arr).tobytes()
                lbuf[layer_offsets[idx]:layer_offsets[idx] + len(b)] = b

            put(0, load_gguf_f32(gt[p + "attention_norm1.weight"]).astype(np.float32))
            put(1, load_gguf_f32(gt[p + "attention_norm2.weight"]).astype(np.float32))
            put(2, load_gguf_f32(gt[p + "ffn_norm1.weight"]).astype(np.float32))
            put(3, load_gguf_f32(gt[p + "ffn_norm2.weight"]).astype(np.float32))
            put(4, load_gguf_f32(gt[p + "attention.norm_q.weight"]).astype(np.float32))
            put(5, load_gguf_f32(gt[p + "attention.norm_k.weight"]).astype(np.float32))

            aq, asm = gguf_tensor_to_q4_soa(gt[p + "adaln_modulation.weight"], 4 * DIM, ADALN_DIM)
            put(6, aq); put(7, asm)
            put(8, load_gguf_f32(gt[p + "adaln_modulation.bias"]).astype(np.float32))

            qq, qsm = gguf_tensor_to_q4_soa(gt[p + "attention.qkv.weight"], 3 * DIM, DIM)
            put(9, qq); put(10, qsm)

            oq, osm = gguf_tensor_to_q4_soa(gt[p + "attention.o.weight"], DIM, DIM)
            put(11, oq); put(12, osm)

            # Fuse w1 [12288, 4608] and w3 [12288, 4608] along N axis (axis 1 in [K/32, N, ...])
            w1q, w1sm = gguf_tensor_to_q4_soa(gt[p + "feed_forward.w1.weight"], MLP, DIM)
            w3q, w3sm = gguf_tensor_to_q4_soa(gt[p + "feed_forward.w3.weight"], MLP, DIM)
            w13q = np.ascontiguousarray(np.concatenate([w1q, w3q], axis=1))
            w13sm = np.ascontiguousarray(np.concatenate([w1sm, w3sm], axis=1))
            put(13, w13q); put(14, w13sm)

            w2q, w2sm = gguf_tensor_to_q4_soa(gt[p + "feed_forward.w2.weight"], DIM, MLP)
            put(15, w2q); put(16, w2sm)

            if rank > 0:
                lp = f"transformer.layers.{i}.attention."
                for proj, idx_a in (("to_q", 17), ("to_k", 19), ("to_v", 21), ("to_out.0", 23)):
                    la = lora_t[lp + proj + ".lora_A.weight"].astype(np.float16)
                    lb = (lora_t[lp + proj + ".lora_B.weight"] * lora_scale).astype(np.float16)
                    put(idx_a, la)
                    put(idx_a + 1, lb)

            f.write(lbuf)
            if (i + 1) % 6 == 0 or i == NUM_LAYERS - 1:
                print(f"  [DiT] packed layer {i+1}/{NUM_LAYERS} ({time.time()-t0:.1f}s)", flush=True)

    print(f"[ASFT-ID46] Done! {out_path} ({os.path.getsize(out_path)/1073741824:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)


def convert_vae(vae_safetensors: str, out_path: str):
    t0 = time.time()
    entries = []
    blobs = []
    with safe_open(vae_safetensors, framework="pt") as f:
        keys = sorted(f.keys())
        for k in keys:
            t = f.get_tensor(k).float().numpy()
            # Keep 1D norms/biases in fp32, 4D conv weights in fp16
            if t.ndim >= 2:
                arr = np.ascontiguousarray(t, dtype=np.float16)
                dtype = 1
            else:
                arr = np.ascontiguousarray(t, dtype=np.float32)
                dtype = 0
            shape = list(arr.shape) + [0] * (4 - arr.ndim)
            entries.append((k, dtype, arr.ndim, shape[:4], arr.nbytes))
            blobs.append(arr.tobytes())

    toc_offset = PAGE
    toc_entry_size = struct.calcsize("<96s2I4I2Q")
    data_offset = align_up(toc_offset + len(entries) * toc_entry_size, PAGE)

    offsets = []
    cur = data_offset
    for _, _, _, _, nbytes in entries:
        cur = align_up(cur, ALIGN64)
        offsets.append(cur)
        cur += nbytes

    hdr = struct.pack(
        "<8s5If2Q",
        ASFT_FVAE_MAGIC, 1, len(entries), 128, 32, 32, 1e-6, toc_offset, data_offset
    )
    hdr += b"\x00" * (PAGE - len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for (name, dtype, ndim, shape, nbytes), off in zip(entries, offsets):
            nb = name.encode("utf-8")[:95]
            f.write(struct.pack("<96s2I4I2Q", nb, dtype, ndim, *shape, off, nbytes))
        pad = data_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        for off, blob in zip(offsets, blobs):
            cur_pos = f.tell()
            if off > cur_pos:
                f.write(b"\x00" * (off - cur_pos))
            f.write(blob)

    print(f"[ASFT-FVAE] Done! {len(entries)} tensors -> {out_path} ({os.path.getsize(out_path)/1048576:.1f} MiB) in {time.time()-t0:.1f}s", flush=True)


def convert_qwen3vl_text(te_safetensors: str, out_path: str):
    t0 = time.time()
    VOCAB = 151936
    NUM_LAYERS = 36
    DIM = 4096
    HEADS = 32
    KV_HEADS = 8
    HEAD_DIM = 128
    MLP = 12288

    with safe_open(te_safetensors, framework="pt") as f:
        keys = set(f.keys())
        # Detect prefix
        prefix = ""
        for cand in ("model.language_model.", "language_model.", "model.", ""):
            if cand + "layers.0.self_attn.q_proj.weight" in keys:
                prefix = cand
                break
        print(f"[ASFT-Q3VL] Detected prefix='{prefix}', total keys={len(keys)}", flush=True)

        def get_f32(name):
            return f.get_tensor(prefix + name).float().numpy()

        # Row-wise Q4 embed_tokens: each row = [4096/32 * 16] u8 + [4096/32 * 4] fp16 = 2560 bytes
        embed_row_bytes = (DIM // 32) * 16 + (DIM // 32) * 4  # 2560
        embed_offset = PAGE
        embed_total = align_up(VOCAB * embed_row_bytes, PAGE)
        final_norm_offset = embed_offset + embed_total
        layers_offset = align_up(final_norm_offset + DIM * 4, PAGE)

        layer_shapes = [
            ("input_norm", DIM * 4),
            ("post_norm", DIM * 4),
            ("q_norm", HEAD_DIM * 4),
            ("k_norm", HEAD_DIM * 4),
            ("q_q", (DIM // 32) * DIM * 16),
            ("q_sm", (DIM // 32) * DIM * 4),
            ("k_q", (DIM // 32) * (KV_HEADS * HEAD_DIM) * 16),
            ("k_sm", (DIM // 32) * (KV_HEADS * HEAD_DIM) * 4),
            ("v_q", (DIM // 32) * (KV_HEADS * HEAD_DIM) * 16),
            ("v_sm", (DIM // 32) * (KV_HEADS * HEAD_DIM) * 4),
            ("o_q", (DIM // 32) * DIM * 16),
            ("o_sm", (DIM // 32) * DIM * 4),
            ("gate_q", (DIM // 32) * MLP * 16),
            ("gate_sm", (DIM // 32) * MLP * 4),
            ("up_q", (DIM // 32) * MLP * 16),
            ("up_sm", (DIM // 32) * MLP * 4),
            ("down_q", (MLP // 32) * DIM * 16),
            ("down_sm", (MLP // 32) * DIM * 4),
        ]
        layer_offsets = []
        lcur = 0
        for _, nb in layer_shapes:
            lcur = align_up(lcur, ALIGN64)
            layer_offsets.append(lcur)
            lcur += nb
        layer_stride = align_up(lcur, PAGE)

        hdr = struct.pack(
            "<8s8I2f5Q18Q",
            ASFT_Q3VL_MAGIC, 1, VOCAB, NUM_LAYERS, DIM, HEADS, KV_HEADS, HEAD_DIM, MLP,
            1e-6, 5000000.0,
            embed_offset, embed_row_bytes, final_norm_offset, layers_offset, layer_stride,
            *layer_offsets
        )
        hdr += b"\x00" * (PAGE - len(hdr))

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as out:
            out.write(hdr)

            # Quantize embed_tokens in chunks of 4096 rows to keep RAM low
            print("[ASFT-Q3VL] Quantizing embed_tokens (151936 x 4096) row-wise Q4...", flush=True)
            emb_w = get_f32("embed_tokens.weight")
            kb = DIM // 32
            for start in range(0, VOCAB, 4096):
                end = min(VOCAB, start + 4096)
                chunk = emb_w[start:end].reshape(end - start, kb, 32)
                wmin = np.min(chunk, axis=-1)
                wmax = np.max(chunk, axis=-1)
                minv = -wmin
                scale = (np.maximum(wmax - wmin, 1e-8) / 15.0).astype(np.float32)
                q = np.clip(np.round((chunk + minv[..., None]) / scale[..., None]), 0, 15).astype(np.uint8)
                qp = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).reshape(end - start, kb * 16)
                sm = np.stack([scale, minv], axis=-1).astype(np.float16).view(np.uint8).reshape(end - start, kb * 4)
                rows = np.concatenate([qp, sm], axis=1)
                out.write(np.ascontiguousarray(rows).tobytes())
            del emb_w

            pad1 = final_norm_offset - out.tell()
            if pad1 > 0:
                out.write(b"\x00" * pad1)
            out.write(get_f32("norm.weight").astype(np.float32).tobytes())

            pad2 = layers_offset - out.tell()
            if pad2 > 0:
                out.write(b"\x00" * pad2)

            lbuf = bytearray(layer_stride)
            for i in range(NUM_LAYERS):
                lp = f"layers.{i}."
                def put(idx, arr):
                    b = np.ascontiguousarray(arr).tobytes()
                    lbuf[layer_offsets[idx]:layer_offsets[idx] + len(b)] = b

                put(0, get_f32(lp + "input_layernorm.weight").astype(np.float32))
                put(1, get_f32(lp + "post_attention_layernorm.weight").astype(np.float32))
                put(2, get_f32(lp + "self_attn.q_norm.weight").astype(np.float32))
                put(3, get_f32(lp + "self_attn.k_norm.weight").astype(np.float32))

                for name, idx_q in (
                    ("self_attn.q_proj.weight", 4),
                    ("self_attn.k_proj.weight", 6),
                    ("self_attn.v_proj.weight", 8),
                    ("self_attn.o_proj.weight", 10),
                    ("mlp.gate_proj.weight", 12),
                    ("mlp.up_proj.weight", 14),
                    ("mlp.down_proj.weight", 16),
                ):
                    qp, sm = quantize_f32_to_q4_soa(get_f32(lp + name))
                    put(idx_q, qp); put(idx_q + 1, sm)

                out.write(lbuf)
                if (i + 1) % 6 == 0 or i == NUM_LAYERS - 1:
                    print(f"  [TE] packed layer {i+1}/{NUM_LAYERS} ({time.time()-t0:.1f}s)", flush=True)

    print(f"[ASFT-Q3VL] Done! {out_path} ({os.path.getsize(out_path)/1073741824:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert Ideogram-4.6-dev + DMD2 2-step LoRA to ASFT")
    ap.add_argument("--gguf", help="Path to ideogram_4.6-Q4_K_M.gguf")
    ap.add_argument("--lora", help="Path to DMD2 2-step pytorch_lora_weights.safetensors")
    ap.add_argument("--dit-out", help="Output path for ideogram-4.6-dmd2-2step-q4.asft")
    ap.add_argument("--vae", help="Path to Flux.2 VAE diffusion_pytorch_model.safetensors")
    ap.add_argument("--vae-out", help="Output path for flux2-vae-fp16.asft")
    ap.add_argument("--te", help="Path to Qwen3-VL-8B text_encoder/model.safetensors")
    ap.add_argument("--te-out", help="Output path for qwen3-vl-8b-text-q4.asft")
    args = ap.parse_args()

    if args.gguf and args.dit_out:
        convert_dit(args.gguf, args.lora, args.dit_out)
    if args.vae and args.vae_out:
        convert_vae(args.vae, args.vae_out)
    if args.te and args.te_out:
        convert_qwen3vl_text(args.te, args.te_out)


if __name__ == "__main__":
    main()
