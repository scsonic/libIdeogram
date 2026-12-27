#!/usr/bin/env python3
"""Generate tiny 1-layer valid ASFTID46 + ASFTQ3VL + ASFTFVAE files for fast 4-backend e2e smoke testing."""
import os, struct

OUT = "/tmp/id46_smoke"
os.makedirs(OUT, exist_ok=True)
PAGE = 4096
ALIGN64 = 64
def align_up(x, a): return (x + a - 1) // a * a

# 1. 1-layer ASFTID46 (full real dimensions: D=4608, H=18, HD=256, MLP=12288, R=32)
NUM_LAYERS = 1
DIM, HEADS, HEAD_DIM, MLP, ADALN_DIM, IN_CH, REF_IN_CH, LLM_FEAT_DIM, R = 4608, 18, 256, 12288, 512, 128, 512, 53248, 32

g_shapes = [
    2*DIM*4, 2*DIM*4, LLM_FEAT_DIM*4,
    (LLM_FEAT_DIM//32)*DIM*16, (LLM_FEAT_DIM//32)*DIM*4, DIM*4,
    DIM*IN_CH*2, DIM*4, DIM*REF_IN_CH*2, DIM*4,
    DIM*DIM*2, DIM*4, DIM*DIM*2, DIM*4,
    ADALN_DIM*DIM*2, ADALN_DIM*4, DIM*ADALN_DIM*2, DIM*4,
    IN_CH*DIM*2, IN_CH*4,
]
goffs, cur = [], 0
for nb in g_shapes:
    cur = align_up(cur, ALIGN64); goffs.append(cur); cur += nb
gbytes = align_up(cur, PAGE)

l_shapes = [
    DIM*4, DIM*4, DIM*4, DIM*4, HEAD_DIM*4, HEAD_DIM*4,
    (ADALN_DIM//32)*(4*DIM)*16, (ADALN_DIM//32)*(4*DIM)*4, (4*DIM)*4,
    (DIM//32)*(3*DIM)*16, (DIM//32)*(3*DIM)*4,
    (DIM//32)*DIM*16, (DIM//32)*DIM*4,
    (DIM//32)*(2*MLP)*16, (DIM//32)*(2*MLP)*4,
    (MLP//32)*DIM*16, (MLP//32)*DIM*4,
    R*DIM*2, DIM*R*2, R*DIM*2, DIM*R*2, R*DIM*2, DIM*R*2, R*DIM*2, DIM*R*2,
]
loffs, lcur = [], 0
for nb in l_shapes:
    lcur = align_up(lcur, ALIGN64); loffs.append(lcur); lcur += nb
lstride = align_up(lcur, PAGE)

hdr = struct.pack("<8s12I4Q20Q25Q", b"ASFTID46", 1, NUM_LAYERS, DIM, HEADS, HEAD_DIM, MLP, ADALN_DIM,
                  IN_CH, REF_IN_CH, LLM_FEAT_DIM, R, 1, PAGE, gbytes, PAGE + gbytes, lstride, *goffs, *loffs)
hdr += b"\x00" * (PAGE - len(hdr))
with open(os.path.join(OUT, "ideogram-4.6-dmd2-2step-q4.asft"), "wb") as f:
    f.write(hdr)
    f.truncate(PAGE + gbytes + lstride)

# 2. 1-layer ASFTQ3VL
VOCAB, TDIM, TH, TKVH, THD, TMLP = 151936, 4096, 32, 8, 128, 12288
erow = (TDIM//32)*16 + (TDIM//32)*4
eoff = PAGE
etot = align_up(VOCAB * erow, PAGE)
fnoff = eoff + etot
tloff = align_up(fnoff + TDIM*4, PAGE)
tl_shapes = [
    TDIM*4, TDIM*4, THD*4, THD*4,
    (TDIM//32)*TDIM*16, (TDIM//32)*TDIM*4,
    (TDIM//32)*(TKVH*THD)*16, (TDIM//32)*(TKVH*THD)*4,
    (TDIM//32)*(TKVH*THD)*16, (TDIM//32)*(TKVH*THD)*4,
    (TDIM//32)*TDIM*16, (TDIM//32)*TDIM*4,
    (TDIM//32)*TMLP*16, (TDIM//32)*TMLP*4,
    (TDIM//32)*TMLP*16, (TDIM//32)*TMLP*4,
    (TMLP//32)*TDIM*16, (TMLP//32)*TDIM*4,
]
tloffs, tlcur = [], 0
for nb in tl_shapes:
    tlcur = align_up(tlcur, ALIGN64); tloffs.append(tlcur); tlcur += nb
tlstride = align_up(tlcur, PAGE)
thdr = struct.pack("<8s8I2f5Q18Q", b"ASFTQ3VL", 1, VOCAB, 1, TDIM, TH, TKVH, THD, TMLP, 1e-6, 5e6,
                   eoff, erow, fnoff, tloff, tlstride, *tloffs)
thdr += b"\x00" * (PAGE - len(thdr))
with open(os.path.join(OUT, "qwen3-vl-8b-text-q4.asft"), "wb") as f:
    f.write(thdr)
    f.truncate(tloff + tlstride)

# 3. Valid ASFTFVAE (all decoder tensors)
vae_tensors = []
def add_gn(p, c):
    vae_tensors.append((p + ".weight", 0, 1, [c,0,0,0], c*4))
    vae_tensors.append((p + ".bias",   0, 1, [c,0,0,0], c*4))
def add_conv(p, co, ci, k):
    vae_tensors.append((p + ".weight", 1, 4, [co,ci,k,k], co*ci*k*k*2))
    vae_tensors.append((p + ".bias",   0, 1, [co,0,0,0], co*4))
def add_lin(p, co, ci):
    vae_tensors.append((p + ".weight", 1, 2, [co,ci,0,0], co*ci*2))
    vae_tensors.append((p + ".bias",   0, 1, [co,0,0,0], co*4))
def add_res(p, ci, co):
    add_gn(p + ".norm1", ci); add_conv(p + ".conv1", co, ci, 3)
    add_gn(p + ".norm2", co); add_conv(p + ".conv2", co, co, 3)
    if ci != co: add_conv(p + ".conv_shortcut", co, ci, 1)

add_conv("post_quant_conv", 32, 32, 1)
add_conv("decoder.conv_in", 512, 32, 3)
add_res("decoder.mid_block.resnets.0", 512, 512)
add_gn("decoder.mid_block.attentions.0.group_norm", 512)
for k in ("to_q", "to_k", "to_v", "to_out.0"): add_lin("decoder.mid_block.attentions.0." + k, 512, 512)
add_res("decoder.mid_block.resnets.1", 512, 512)
chs = [512, 512, 256, 128]
c_in = 512
for bi, co in enumerate(chs):
    up = f"decoder.up_blocks.{bi}"
    for ri in range(3):
        add_res(f"{up}.resnets.{ri}", c_in, co); c_in = co
    if bi < 3: add_conv(f"{up}.upsamplers.0.conv", co, co, 3)
add_gn("decoder.conv_norm_out", 128)
add_conv("decoder.conv_out", 3, 128, 3)

toc_off = PAGE
toc_sz = struct.calcsize("<96s2I4I2Q")
data_off = align_up(toc_off + len(vae_tensors) * toc_sz, PAGE)
voffs, vc = [], data_off
for _, _, _, _, nb in vae_tensors:
    vc = align_up(vc, ALIGN64); voffs.append(vc); vc += nb
vhdr = struct.pack("<8s5If2Q", b"ASFTFVAE", 1, len(vae_tensors), 128, 32, 32, 1e-6, toc_off, data_off)
vhdr += b"\x00" * (PAGE - len(vhdr))
with open(os.path.join(OUT, "flux2-vae-fp16.asft"), "wb") as f:
    f.write(vhdr)
    for (name, dt, nd, sh, nb), off in zip(vae_tensors, voffs):
        f.write(struct.pack("<96s2I4I2Q", name.encode()[:95], dt, nd, *sh, off, nb))
    f.truncate(vc)

print("Created all 3 smoke ASFT files in", OUT)
