"""
Exactness and speed of the fused W4A8 linear kernel (turbo_w4a8.py) on real SDXL-Turbo weights.

Checks, per layer: (1) packed weights dequantize bit-identically to Chameleon's group_format_quantize,
(2) the kernel's in-register weight and activation operands are bit-identical to the fake-quant path,
(3) GEMM error vs an FP32 reference, next to cuBLAS's on the same fp16 operands, and times
FP16 cuBLAS (unquantized), the fake-quant path (act fake-quant + cuBLAS) and the kernels, as GPU
time from CUDA-graph replays.

Usage: python test_turbo_w4a8.py --out results/w4a8_linear_<gpu>.json
"""
import argparse, glob, json, os, sys

import torch
import torch.nn.functional as F
import triton.testing


def bench(fn):
    """GPU time per call (us) from CUDA-graph replays, so Python launch overhead is excluded."""
    fn(); torch.cuda.synchronize()          # autotune / compile outside the graph
    return triton.testing.do_bench_cudagraph(fn, rep=100) * 1e3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../../chameleon-lcm/generation"))
from turbo_w4a8 import (pack_int4_asym, dequant_int4_asym, fake_quant_a8, w4a8_linear, w4a8_linear_i8,  # noqa
                        w4a8_linear_pre, w4a8_linear_decoded, decode_w4, act_fq, exact_reference, probe_act, probe_w_tile)
from chameleon_lcm_quant import group_format_quantize, WeightFormat  # noqa
from safetensors import safe_open  # noqa

# (layer, M at 512px batch 1) — the shapes that carry most of Turbo's linear FLOPs
LAYERS = [
    ("mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj", 256),        # 256 x 10240 x 1280
    ("mid_block.attentions.0.transformer_blocks.0.attn1.to_q", 256),           # 256 x 1280 x 1280
    ("mid_block.attentions.0.transformer_blocks.0.ff.net.2", 256),             # 256 x 1280 x 5120
    ("down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj", 1024),   # 1024 x 5120 x 640
    ("down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q", 1024),      # 1024 x 640 x 640
    ("mid_block.attentions.0.transformer_blocks.0.attn2.to_k", 77),            # 77 x 1280 x 2048
    ("mid_block.attentions.0.transformer_blocks.0.ff.net.0.proj", 1024),       # batch 4
    ("mid_block.attentions.0.transformer_blocks.0.attn1.to_q", 1024),          # batch 4
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None, help="safetensors with the test layers (default: the HF cache's Turbo UNet)")
    a = ap.parse_args()
    if a.weights:
        st_path = a.weights
    else:
        hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
        st_path = sorted(glob.glob(f"{hub}/models--stabilityai--sdxl-turbo/snapshots/*/unet/diffusion_pytorch_model.fp16.safetensors"))[0]
    torch.manual_seed(0)
    dev = "cuda"
    rows = []
    with safe_open(st_path, "pt") as st:
        for name, M in LAYERS:
            W = st.get_tensor(name + ".weight").to(dev)
            b = st.get_tensor(name + ".bias").to(dev) if (name + ".bias") in st.keys() else None
            N, K = W.shape
            p = pack_int4_asym(W)
            w_ref = group_format_quantize(W.float(), 32, WeightFormat.INT4_ASYM).to(torch.float16)
            ok_pack = torch.equal(dequant_int4_asym(p), w_ref)
            ok_wtile = torch.equal(probe_w_tile(p), w_ref)
            # activation with a few outlier channels; MixDQ-style per-tensor qint8 affine parameters
            x = (torch.randn(M, K, device=dev) * 0.5)
            x[:, torch.randint(0, K, (8,))] *= 12
            x = x.half()
            lo, hi = x.float().min().item(), x.float().max().item()
            s_a = (hi - lo) / 255.0
            z_a = float(-128 - round(lo / s_a))
            a_ref = fake_quant_a8(x, s_a, z_a)
            s_t = torch.tensor([s_a], device=dev, dtype=torch.float32)
            z_t = torch.tensor([z_a], device=dev, dtype=torch.float32)
            ok_aprobe = torch.equal(probe_act(x, s_a, z_a), a_ref) and torch.equal(act_fq(x, s_a, z_a), a_ref)
            y32 = a_ref.float() @ w_ref.float().t() + (b.float() if b is not None else 0)
            yex = exact_reference(x, p, s_a, z_a, b)
            buf = torch.empty((N, K), device=dev, dtype=torch.float16)
            outs = dict(cublas=F.linear(a_ref, w_ref, b), fused=w4a8_linear(x, p, s_a, z_a, b),
                        fused_pre=w4a8_linear_pre(x, p, s_a, z_a, b),
                        decoded=w4a8_linear_decoded(x, p, s_a, z_a, b, buf), i8=w4a8_linear_i8(x, p, s_a, z_a, b),
                        i8_pre=w4a8_linear_i8(x, p, s_a, z_a, b, pre_quant=True))
            scale = y32.abs().max().item()
            err = {k: (v.float() - y32).abs().max().item() / scale for k, v in outs.items()}
            err_i8_exact = max((outs[k].double() - yex).abs().max().item() for k in ("i8", "i8_pre")) / scale
            decoded_bitident = torch.equal(outs["decoded"], outs["cublas"])
            fns = dict(fp16=lambda: F.linear(x, W, b),
                       fakequant=lambda: F.linear(fake_quant_a8(x, s_t, z_t), w_ref, b),
                       fused=lambda: w4a8_linear(x, p, s_a, z_a, b),
                       fused_pre=lambda: w4a8_linear_pre(x, p, s_a, z_a, b),
                       decoded=lambda: w4a8_linear_decoded(x, p, s_a, z_a, b, buf),
                       i8=lambda: w4a8_linear_i8(x, p, s_a, z_a, b),
                       i8_pre=lambda: w4a8_linear_i8(x, p, s_a, z_a, b, pre_quant=True),
                       decode_only=lambda: decode_w4(p, buf),
                       actq_only=lambda: act_fq(x, s_a, z_a))
            us = {k: bench(f) for k, f in fns.items()}
            wbytes_fp16 = W.numel() * 2
            wbytes_q = p["qw"].numel() + p["zp"].numel() + p["sc"].numel() * 4
            best = min(("fused", "fused_pre", "decoded", "i8", "i8_pre"), key=lambda k: us[k])
            r = dict(layer=name, M=M, N=N, K=K, pack_bitexact=ok_pack, w_tile_bitexact=ok_wtile,
                     a_operand_bitexact=ok_aprobe, decoded_bitidentical_to_fakequant=decoded_bitident,
                     relerr=err, relerr_i8_vs_exact=err_i8_exact, us=us,
                     best=best, speedup_best_vs_fp16=us["fp16"] / us[best],
                     weight_compression=wbytes_fp16 / wbytes_q)
            rows.append(r)
            print(f"{M:5d}x{N:5d}x{K:5d} bitexact pack/w/a={ok_pack}/{ok_wtile}/{ok_aprobe} relerr "
                  + " ".join(f"{k} {v:.1e}" for k, v in err.items()) + f" i8-vs-exact {err_i8_exact:.1e} dec==fq {decoded_bitident} | us "
                  + " ".join(f"{k} {v:.1f}" for k, v in us.items())
                  + f" | best {best} {us['fp16']/us[best]:.2f}x fp16", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
