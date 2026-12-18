"""List the GEMM shapes (M, K, N) of every quantized linear in PixArt-alpha XL/2-1024
at batch 1 with CFG (2 rows), using meta tensors (no weights loaded)."""
import json, collections, torch
from accelerate import init_empty_weights
from diffusers import PixArtTransformer2DModel

cfg = PixArtTransformer2DModel.load_config("PixArt-alpha/PixArt-XL-2-1024-MS", subfolder="transformer")
with init_empty_weights():
    m = PixArtTransformer2DModel.from_config(cfg)
SKIP = ("proj_out", "adaln_single")                      # FP16 in Chameleon-DiT
img_tok = (1024 // 8 // cfg["patch_size"]) ** 2          # 4096 image tokens
txt_tok = 120                                            # T5 max length used by PixArt-alpha
rows = []
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear) and not any(s in name for s in SKIP):
        tok = txt_tok if (("attn2.to_k" in name) or ("attn2.to_v" in name) or "caption_projection" in name) else img_tok
        rows.append((name, 2 * tok, mod.in_features, mod.out_features))
print("quantized linears:", len(rows), "| image tokens", img_tok)
cnt = collections.Counter((M, K, N) for _, M, K, N in rows)
flops = sum(2 * M * K * N for _, M, K, N in rows)
print(f"GFLOP per denoising step: {flops / 1e9:.1f}")
for (M, K, N), c in cnt.most_common():
    print(f"  M={M:5d} K={K:5d} N={N:5d}  x{c:3d}  ({100 * c * 2 * M * K * N / flops:5.1f}% of FLOPs)")
json.dump(rows, open("pixart_shapes.json", "w"))
