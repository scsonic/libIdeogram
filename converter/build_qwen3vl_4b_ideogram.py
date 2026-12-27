#!/usr/bin/env python3
"""
Build Qwen3-VL-4B text-only ASFT (qwen3-vl-4b-text-q4.asft) and fit the 13-tap
4B (2560) -> 8B (4096) Ridge Regression projector (proj_4b_to_8b_13tap.bin)
for Ideogram 4.6 on Android, then upload both to evankuo/ASFT/Ideogram/.
"""
import gc
import os
import struct
import subprocess
import sys
import time
import numpy as np

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.57.0", "safetensors", "huggingface_hub", "accelerate"])

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

PAGE = 4096
ALIGN64 = 64
TAP_LAYERS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35]

PROMPTS = [
    "a friendly high school girl wearing a navy sailor school uniform standing by a sunlit classroom window, soft natural light, photorealistic",
    "portrait of a smiling elderly craftsman carving wood in a warm workshop, shallow depth of field, 85mm lens",
    "a young chef decorating a strawberry shortcake in a cozy bakery, warm golden lighting, crisp details",
    "a cheerful boy riding a bicycle along a tree-lined riverside path in spring, cherry blossoms falling",
    "a classical violinist playing on a wooden stage under a soft spotlight, realistic photography",
    "a hiker wearing a red jacket standing on a misty mountain ridge at sunrise, wide angle landscape",
    "two friends drinking iced coffee at a sunny outdoor cafe in Paris, candid street photography",
    "a young woman in a pastel yellow summer dress holding a bouquet of sunflowers in a green park",
    "a librarian organizing vintage books on tall wooden shelves, dust motes in sunbeams",
    "a portrait of a smiling astronaut in a white spacesuit inside a bright modern laboratory",
    "a fluffy orange tabby cat sleeping on a stack of books near a rainy window, cozy atmosphere",
    "a golden retriever puppy running across a green meadow with dandelions, sunny afternoon",
    "a red fox sitting calmly in a snowy pine forest during golden hour, wildlife photography",
    "a colorful kingfisher perched on a mossy branch above a crystal clear stream, macro detail",
    "a giant panda eating fresh green bamboo shoots in a misty mountain valley",
    "a sea turtle gliding gracefully over a vibrant coral reef in clear turquoise ocean water",
    "a majestic snowy owl in flight over a winter tundra, crisp feather detail",
    "a close-up macro photograph of a monarch butterfly resting on a purple lavender flower",
    "a herd of deer drinking from a calm mirror-like alpine lake at dawn",
    "a tiny green tree frog sitting on a wet tropical leaf after rain",
    "a peaceful Japanese wooden temple surrounded by red autumn maple leaves, soft morning mist",
    "a futuristic eco-friendly city skyline with lush vertical gardens and glass bridges at sunset",
    "a dramatic coastal lighthouse standing on rocky cliffs against crashing ocean waves at twilight",
    "a winding cobblestone street in a medieval Italian hill town bathed in warm afternoon sunlight",
    "the northern lights glowing bright green and violet over a snow-covered cabin in Iceland",
    "a serene lavender field stretching to the horizon in Provence under a pastel pink sunrise sky",
    "a traditional wooden sailboat anchored in a quiet Mediterranean cove with turquoise water",
    "a grand glass botanical conservatory filled with exotic palms and orchids, sunlit interior",
    "a cozy wooden cabin with glowing warm windows nestled in a snowy mountain forest at night",
    "an ancient stone bridge arching over a clear mountain river surrounded by emerald hills",
    "a steaming ceramic cup of matcha latte with delicate leaf foam art on a rustic oak table",
    "a freshly baked artisan sourdough loaf sliced on a wooden cutting board with butter and herbs",
    "a vintage brass mechanical pocket watch resting on an antique nautical map, studio lighting",
    "a shiny red apple with fresh water droplets on a clean white marble countertop",
    "a minimalist Scandinavian desk setup with a laptop, ceramic mug, and small succulent plant",
    "a colorful bowl of Japanese ramen with soft-boiled egg, nori, and green onions, food photography",
    "a crystal glass vase holding white tulips on a sunlit linen tablecloth, soft shadows",
    "a classic leather-bound notebook and fountain pen beside a warm desk lamp at dusk",
    "a hand-painted ceramic teapot and two matching cups on a bamboo tea tray",
    "a basket of fresh strawberries, blueberries, and peaches on a picnic blanket in the grass",
    "a sleek neon sign reading 'IDEOGRAM 4.6' glowing in a rainy Tokyo alley at night, cinematic photography",
    "a vintage travel poster of Mount Fuji with cherry blossoms and a bullet train, bold flat colors",
    "Keep the exact same girl, her face, hairstyle, pose, and background unchanged, and change only her outfit to a tailored charcoal grey business suit with a white shirt and dark necktie.",
    "Keep the exact same girl, her face, hairstyle, pose, and background unchanged, and change only her outfit to a classic modest white lace wedding dress with short sleeves.",
    "Keep the exact same girl, her face, hairstyle, pose, and background unchanged, and change only her outfit to a modest athletic navy blue one-piece school swimsuit with white stripes.",
    "change her hair to a neat high ponytail and keep her face and uniform unchanged",
    "replace the background with a sunny beach at golden hour while keeping the subject identical",
    "change the jacket color from navy blue to warm beige linen and add a small woven handbag",
    "turn the daytime street scene into a cozy evening with warm glowing streetlamps",
    "add soft falling cherry blossom petals in the air and warm spring sunlight",
    "一位穿著白色連衣裙的年輕女孩站在海邊木棧道上，夕陽餘暉灑在海面上，電影感寫實攝影",
    "清晨的台北街頭，剛下過雨的柏油路倒映著溫暖的早餐店燈光，寫實紀實攝影",
    "一隻可愛的柴犬戴著紅色領巾坐在櫻花樹下微笑，自然柔光，淺景深",
    "傳統中式茶室，木窗透進溫暖陽光，桌上擺放著青瓷茶壺與熱氣騰騰的烏龍茶",
    "水墨畫風格的壯麗山水，雲霧繚繞的奇峰與一條靜靜流淌的碧綠江水",
    "二次元動漫風格，陽光明媚的夏日午後，高中女生在圖書館窗邊安靜看書",
    "高解析度美食攝影，一碗熱騰騰的台灣牛肉麵，蔥花與青江菜點綴，木質餐桌",
    "把女孩的頭髮改成俐落的短髮，換上白色針織毛衣，保持原本的臉部特徵與表情",
    "overhead flat lay photograph of art supplies, watercolors, brushes, and a sketchbook on a white table",
    "bright airy modern living room with floor-to-ceiling windows, oak floors, and indoor olive tree",
]


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def quantize_f32_to_q4_soa(w_f32: np.ndarray):
    oc, ic = w_f32.shape
    kb = ic // 32
    wb = w_f32.reshape(oc, kb, 32)
    wmin = np.min(wb, axis=-1)
    wmax = np.max(wb, axis=-1)
    minv = -wmin
    scale = (np.maximum(wmax - wmin, 1e-8) / 15.0).astype(np.float32)
    q = np.clip(np.round((wb + minv[..., None]) / scale[..., None]), 0, 15).astype(np.uint8)
    q_packed = np.ascontiguousarray((q[:, :, 0::2] | (q[:, :, 1::2] << 4)).transpose(1, 0, 2), dtype=np.uint8)
    sm = np.ascontiguousarray(np.stack([scale.T, minv.T], axis=-1).astype(np.float16))
    return q_packed, sm


def export_qwen3vl_4b_asft(model_dir: str, out_path: str):
    t0 = time.time()
    # Collect tensor -> shard mapping
    index_p = os.path.join(model_dir, "model.safetensors.index.json")
    import json
    if os.path.exists(index_p):
        wmap = json.load(open(index_p))["weight_map"]
        shards = {fn: safe_open(os.path.join(model_dir, fn), framework="pt") for fn in set(wmap.values())}
        def get_f32(name):
            for pref in ("model.language_model.", "language_model.", "model.", ""):
                k = pref + name
                if k in wmap:
                    return shards[wmap[k]].get_tensor(k).float().numpy()
            raise KeyError(name)
    else:
        sf = safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt")
        keys = set(sf.keys())
        def get_f32(name):
            for pref in ("model.language_model.", "language_model.", "model.", ""):
                k = pref + name
                if k in keys:
                    return sf.get_tensor(k).float().numpy()
            raise KeyError(name)

    VOCAB, NUM_LAYERS, DIM, HEADS, KV_HEADS, HEAD_DIM, MLP = 151936, 36, 2560, 32, 8, 128, 9728
    Q_DIM = HEADS * HEAD_DIM       # 4096
    KV_DIM = KV_HEADS * HEAD_DIM   # 1024

    embed_row_bytes = (DIM // 32) * 16 + (DIM // 32) * 4  # 1600
    embed_offset = PAGE
    embed_total = align_up(VOCAB * embed_row_bytes, PAGE)
    final_norm_offset = embed_offset + embed_total
    layers_offset = align_up(final_norm_offset + DIM * 4, PAGE)

    layer_shapes = [
        ("input_norm", DIM * 4),
        ("post_norm", DIM * 4),
        ("q_norm", HEAD_DIM * 4),
        ("k_norm", HEAD_DIM * 4),
        ("q_q", (DIM // 32) * Q_DIM * 16),
        ("q_sm", (DIM // 32) * Q_DIM * 4),
        ("k_q", (DIM // 32) * KV_DIM * 16),
        ("k_sm", (DIM // 32) * KV_DIM * 4),
        ("v_q", (DIM // 32) * KV_DIM * 16),
        ("v_sm", (DIM // 32) * KV_DIM * 4),
        ("o_q", (Q_DIM // 32) * DIM * 16),
        ("o_sm", (Q_DIM // 32) * DIM * 4),
        ("gate_q", (DIM // 32) * MLP * 16),
        ("gate_sm", (DIM // 32) * MLP * 4),
        ("up_q", (DIM // 32) * MLP * 16),
        ("up_sm", (DIM // 32) * MLP * 4),
        ("down_q", (MLP // 32) * DIM * 16),
        ("down_sm", (MLP // 32) * DIM * 4),
    ]
    layer_offsets, lcur = [], 0
    for _, nb in layer_shapes:
        lcur = align_up(lcur, ALIGN64)
        layer_offsets.append(lcur)
        lcur += nb
    layer_stride = align_up(lcur, PAGE)

    hdr = struct.pack(
        "<8s8I2f5Q18Q",
        b"ASFTQ3VL", 1, VOCAB, NUM_LAYERS, DIM, HEADS, KV_HEADS, HEAD_DIM, MLP,
        1e-6, 5000000.0,
        embed_offset, embed_row_bytes, final_norm_offset, layers_offset, layer_stride,
        *layer_offsets,
    )
    hdr += b"\x00" * (PAGE - len(hdr))

    with open(out_path, "wb") as out:
        out.write(hdr)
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
            out.write(np.ascontiguousarray(np.concatenate([qp, sm], axis=1)).tobytes())
        del emb_w

        pad1 = final_norm_offset - out.tell()
        if pad1 > 0: out.write(b"\x00" * pad1)
        out.write(get_f32("norm.weight").astype(np.float32).tobytes())
        pad2 = layers_offset - out.tell()
        if pad2 > 0: out.write(b"\x00" * pad2)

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
                ("self_attn.q_proj.weight", 4), ("self_attn.k_proj.weight", 6),
                ("self_attn.v_proj.weight", 8), ("self_attn.o_proj.weight", 10),
                ("mlp.gate_proj.weight", 12), ("mlp.up_proj.weight", 14), ("mlp.down_proj.weight", 16),
            ):
                qp, sm = quantize_f32_to_q4_soa(get_f32(lp + name))
                put(idx_q, qp); put(idx_q + 1, sm)
            out.write(lbuf)
            if (i + 1) % 12 == 0:
                print(f"  [4B-ASFT] layer {i+1}/{NUM_LAYERS} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[4B-ASFT] Done: {out_path} ({os.path.getsize(out_path)/1073741824:.2f} GiB)", flush=True)


def extract_taps(model_id: str, prompts: list, token: str | None = None, subfolder: str | None = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[Extract] Loading {model_id} (subfolder={subfolder}) on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")
    if subfolder:
        from transformers import Qwen3VLModel
        model = Qwen3VLModel.from_pretrained(model_id, subfolder=subfolder, torch_dtype=dtype, token=token, device_map="auto")
        lm = model.language_model
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, token=token, device_map="auto")
        lm = model.model.language_model
    model.eval()

    per_tap = [[] for _ in TAP_LAYERS]
    with torch.no_grad():
        for pi, p in enumerate(prompts):
            formatted = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
            ids = tok(formatted, return_tensors="pt", add_special_tokens=False)["input_ids"].to(lm.embed_tokens.weight.device)
            out = lm(input_ids=ids, output_hidden_states=True, use_cache=False)
            # hidden_states[0] is embed, hidden_states[l+1] is output of layer l
            for ti, lidx in enumerate(TAP_LAYERS):
                h = out.hidden_states[lidx + 1][0].float().cpu().numpy()  # [L, D]
                per_tap[ti].append(h)
    stacked = [np.concatenate(lst, axis=0) for lst in per_tap]  # 13 x [N_tok, D]
    del model, lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Extract] {model_id}: {len(stacked)} taps, shape[0]={stacked[0].shape}", flush=True)
    return stacked


def fit_and_pack_13tap_projector(taps_4b, taps_8b, out_path: str):
    """Fit 13 independent Ridge projectors W_t: [4096, 2560] + b_t: [4096], pack as Q4 SoA ASFTPRJ1."""
    N, D_in = taps_4b[0].shape
    D_out = taps_8b[0].shape[1]
    assert D_in == 2560 and D_out == 4096
    split = int(N * 0.9)

    # Header: magic "ASFTPRJ1" (8B), ver=1, num_taps=13, d_in=2560, d_out=4096, tap_stride (Q4 q + sm + bias)
    q_bytes = (D_in // 32) * D_out * 16
    sm_bytes = (D_in // 32) * D_out * 4
    b_bytes = D_out * 4
    off_q = 0
    off_sm = align_up(q_bytes, ALIGN64)
    off_b = align_up(off_sm + sm_bytes, ALIGN64)
    tap_stride = align_up(off_b + b_bytes, PAGE)

    hdr = struct.pack("<8s4I4Q", b"ASFTPRJ1", 1, len(TAP_LAYERS), D_in, D_out, PAGE, tap_stride, off_sm, off_b)
    hdr += b"\x00" * (PAGE - len(hdr))

    with open(out_path, "wb") as f:
        f.write(hdr)
        tbuf = bytearray(tap_stride)
        cos_list = []
        for ti, lidx in enumerate(TAP_LAYERS):
            X = taps_4b[ti].astype(np.float64)
            Y = taps_8b[ti].astype(np.float64)
            X_tr, Y_tr = X[:split], Y[:split]
            X_va, Y_va = X[split:], Y[split:]
            xm, ym = X_tr.mean(0, keepdims=True), Y_tr.mean(0, keepdims=True)
            Xc, Yc = X_tr - xm, Y_tr - ym
            XtX = Xc.T @ Xc
            XtY = Xc.T @ Yc

            best_cos, best_W, best_b, best_a = -1.0, None, None, 100.0
            for alpha in (10.0, 100.0, 1000.0, 10000.0, 1e5):
                W = np.linalg.solve(XtX + alpha * np.eye(D_in), XtY)  # [2560, 4096]
                b = (ym - xm @ W)[0]
                pred = X_va @ W + b
                num = np.sum(pred * Y_va, axis=1)
                den = np.linalg.norm(pred, axis=1) * np.linalg.norm(Y_va, axis=1) + 1e-8
                c = float(np.mean(num / den))
                if c > best_cos:
                    best_cos, best_W, best_b, best_a = c, W, b, alpha
            cos_list.append(best_cos)
            print(f"  [Proj] tap {ti:2d} (layer {lidx:2d}): alpha={best_a:8.1f} val_cos={best_cos:.5f}", flush=True)

            # Pack W^T [4096, 2560] as Q4 SoA + bias fp32
            qp, sm = quantize_f32_to_q4_soa(best_W.T.astype(np.float32))
            tbuf[off_q:off_q + qp.nbytes] = qp.tobytes()
            tbuf[off_sm:off_sm + sm.nbytes] = sm.tobytes()
            bf = np.ascontiguousarray(best_b, dtype=np.float32).tobytes()
            tbuf[off_b:off_b + len(bf)] = bf
            f.write(tbuf)
    print(f"[Proj] Done: {out_path} ({os.path.getsize(out_path)/1048576:.1f} MiB), mean val_cos={np.mean(cos_list):.5f}", flush=True)


def main():
    TOKEN = os.environ["HF_TOKEN"]
    api = HfApi(token=TOKEN)
    out_dir = "/content/asft_4b"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Download Qwen3-VL-4B-Instruct and export qwen3-vl-4b-text-q4.asft
    dir_4b = snapshot_download("Qwen/Qwen3-VL-4B-Instruct", allow_patterns=["*.safetensors", "*.json"])
    asft_4b = os.path.join(out_dir, "qwen3-vl-4b-text-q4.asft")
    export_qwen3vl_4b_asft(dir_4b, asft_4b)
    api.upload_file(
        path_or_fileobj=asft_4b,
        path_in_repo="Ideogram/qwen3-vl-4b-text-q4.asft",
        repo_id="evankuo/ASFT",
        repo_type="model",
        commit_message="Add Qwen3-VL-4B text-only Q4 ASFT for low-RAM Ideogram 4.6",
    )
    os.remove(asft_4b)

    # 2. Extract 13-layer taps from 4B and 8B, fit 13-tap Ridge projector, and upload!
    taps_4b = extract_taps("Qwen/Qwen3-VL-4B-Instruct", PROMPTS)
    taps_8b = extract_taps("ideogram-ai/Ideogram-4.6-dev", PROMPTS, token=TOKEN, subfolder="text_encoder")
    proj_out = os.path.join(out_dir, "proj_4b_to_8b_13tap.bin")
    fit_and_pack_13tap_projector(taps_4b, taps_8b, proj_out)
    api.upload_file(
        path_or_fileobj=proj_out,
        path_in_repo="Ideogram/proj_4b_to_8b_13tap.bin",
        repo_id="evankuo/ASFT",
        repo_type="model",
        commit_message="Add Qwen3-VL 4B->8B 13-tap Q4 Ridge projector for Ideogram 4.6",
    )
    print("ALL 4B + 13-TAP PROJECTOR UPLOADED TO evankuo/ASFT/Ideogram/ !!", flush=True)


if __name__ == "__main__":
    main()
