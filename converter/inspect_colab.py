import os, subprocess, json
print("CPU:", os.cpu_count(), flush=True)
os.system("free -h; df -h /content")
subprocess.check_call(["pip", "install", "-q", "gguf", "safetensors", "huggingface_hub"])
from huggingface_hub import hf_hub_download, HfApi
import gguf
from safetensors import safe_open

lora_p = hf_hub_download("linoyts/Ideogram-4.6-dev-DMD2-2steps", "pytorch_lora_weights.safetensors")
print("=== LoRA ===", flush=True)
with safe_open(lora_p, framework="pt") as f:
    print("metadata:", f.metadata(), flush=True)
    ks = list(f.keys())
    print("total keys:", len(ks), flush=True)
    for k in ks[:20]:
        t = f.get_tensor(k)
        print(" ", k, tuple(t.shape), t.dtype, flush=True)

gguf_p = hf_hub_download("leejet/Ideogram-4.6-dev-GGUF", "ideogram_4.6-Q4_K_M.gguf")
print("=== GGUF ===", gguf_p, flush=True)
r = gguf.GGUFReader(gguf_p)
print("total tensors:", len(r.tensors), flush=True)
types_summary = {}
for t in r.tensors:
    tn = t.tensor_type.name
    types_summary[tn] = types_summary.get(tn, 0) + 1
    if ".0." in t.name or ("layers." not in t.name and "transformer_blocks." not in t.name):
        print(f"  {t.name:55s} shape={list(reversed(t.shape.tolist()))} type={tn}", flush=True)
print("type counts:", types_summary, flush=True)

# Also inspect Flux2 VAE and Qwen3-VL-8B files in ideogram-ai/Ideogram-4.6-dev
api = HfApi(token=os.environ.get("HF_TOKEN"))
for sub in ("vae", "text_encoder", "tokenizer"):
    files = api.list_repo_tree("ideogram-ai/Ideogram-4.6-dev", path_in_repo=sub)
    print(f"=== ideogram-ai/Ideogram-4.6-dev/{sub} ===", flush=True)
    for f in files:
        print(" ", getattr(f, "path", f), getattr(f, "size", 0), flush=True)
