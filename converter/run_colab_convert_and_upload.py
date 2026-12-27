import os, sys, shutil, time
from huggingface_hub import hf_hub_download, HfApi

sys.path.insert(0, "/content")
import convert_ideogram_46_to_asft as conv

TOKEN = os.environ["HF_TOKEN"]
api = HfApi(token=TOKEN)
out_dir = "/content/asft_ideogram"
os.makedirs(out_dir, exist_ok=True)

# 1. DiT (already cached in HF hub cache on this Colab session!)
gguf_p = hf_hub_download("leejet/Ideogram-4.6-dev-GGUF", "ideogram_4.6-Q4_K_M.gguf")
lora_p = hf_hub_download("linoyts/Ideogram-4.6-dev-DMD2-2steps", "pytorch_lora_weights.safetensors")
dit_out = os.path.join(out_dir, "ideogram-4.6-dmd2-2step-q4.asft")
conv.convert_dit(gguf_p, lora_p, dit_out)

print("[Upload] Uploading ideogram-4.6-dmd2-2step-q4.asft to evankuo/ASFT/Ideogram/ ...", flush=True)
api.upload_file(
    path_or_fileobj=dit_out,
    path_in_repo="Ideogram/ideogram-4.6-dmd2-2step-q4.asft",
    repo_id="evankuo/ASFT",
    repo_type="model",
    commit_message="Add Ideogram-4.6-dev DMD2 2-step Q4 ASFT DiT",
)
os.remove(dit_out)  # free disk space for TE

# 2. Flux.2 VAE + Tokenizer
vae_p = hf_hub_download("ideogram-ai/Ideogram-4.6-dev", "vae/diffusion_pytorch_model.safetensors", token=TOKEN)
vae_out = os.path.join(out_dir, "flux2-vae-fp16.asft")
conv.convert_vae(vae_p, vae_out)
api.upload_file(
    path_or_fileobj=vae_out,
    path_in_repo="Ideogram/flux2-vae-fp16.asft",
    repo_id="evankuo/ASFT",
    repo_type="model",
    commit_message="Add Flux.2 VAE FP16 ASFT for Ideogram 4.6",
)

tok_p = hf_hub_download("ideogram-ai/Ideogram-4.6-dev", "tokenizer/tokenizer.json", token=TOKEN)
api.upload_file(
    path_or_fileobj=tok_p,
    path_in_repo="Ideogram/tokenizer.json",
    repo_id="evankuo/ASFT",
    repo_type="model",
    commit_message="Add Qwen3-VL tokenizer.json for Ideogram 4.6",
)

# 3. Qwen3-VL-8B Text-Only Encoder (13-layer tap Q4 ASFT)
te_p = hf_hub_download("ideogram-ai/Ideogram-4.6-dev", "text_encoder/model.safetensors", token=TOKEN)
te_out = os.path.join(out_dir, "qwen3-vl-8b-text-q4.asft")
conv.convert_qwen3vl_text(te_p, te_out)
api.upload_file(
    path_or_fileobj=te_out,
    path_in_repo="Ideogram/qwen3-vl-8b-text-q4.asft",
    repo_id="evankuo/ASFT",
    repo_type="model",
    commit_message="Add Qwen3-VL-8B text-only Q4 ASFT (13-layer taps) for Ideogram 4.6",
)

# 4. Upload converter script to converter/
api.upload_file(
    path_or_fileobj="/content/convert_ideogram_46_to_asft.py",
    path_in_repo="converter/convert_ideogram_46_to_asft.py",
    repo_id="evankuo/ASFT",
    repo_type="model",
    commit_message="Add Ideogram 4.6 to ASFT converter script",
)
print("ALL CONVERTED AND UPLOADED TO evankuo/ASFT/Ideogram/ !!", flush=True)
