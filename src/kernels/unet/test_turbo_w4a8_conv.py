"""
Exactness and speed of the W4A8 convolution path (turbo_w4a8.w4a8_conv2d_decoded: 4-bit weights decoded
per call, fused activation fake-quant, cuDNN) on real SDXL-Turbo conv weights. FP16 baselines are cuDNN on
NCHW (what the UNet runs) and on channels_last; times are GPU time from CUDA-graph replays.

Usage: python test_turbo_w4a8_conv.py --out results/w4a8_conv_<gpu>.json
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
from turbo_w4a8 import (pack_int4_asym, dequant_int4_asym, fake_quant_a8, w4a8_conv2d_decoded,  # noqa
                        probe_act, probe_w_tile)
from chameleon_lcm_quant import group_format_quantize, WeightFormat  # noqa
from safetensors import safe_open  # noqa

# (layer, batch, H=W of the input at 512px, stride, padding)
LAYERS = [
    ("down_blocks.0.resnets.0.conv1", 1, 64, 1, 1),       # 320 -> 320, M 4096, K 2880
    ("down_blocks.0.downsamplers.0.conv", 1, 64, 2, 1),   # 320 -> 320, stride 2
    ("down_blocks.1.resnets.0.conv1", 1, 32, 1, 1),       # 320 -> 640, M 1024
    ("down_blocks.2.resnets.0.conv1", 1, 16, 1, 1),       # 640 -> 1280, M 256, K 5760
    ("mid_block.resnets.0.conv1", 1, 16, 1, 1),           # 1280 -> 1280, M 256, K 11520
    ("up_blocks.1.resnets.0.conv_shortcut", 1, 32, 1, 0), # 1x1
    ("mid_block.resnets.0.conv1", 4, 16, 1, 1),           # batch 4
    ("down_blocks.0.resnets.0.conv1", 4, 64, 1, 1),       # batch 4
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None, help="safetensors with the test layers (default: the HF cache's Turbo UNet)")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    st_path = a.weights or sorted(glob.glob(f"{hub}/models--stabilityai--sdxl-turbo/snapshots/*/unet/diffusion_pytorch_model.fp16.safetensors"))[0]
    torch.manual_seed(0)
    dev = "cuda"
    rows = []
    with safe_open(st_path, "pt") as st:
        for name, B, HW, stride, pad in LAYERS:
            W = st.get_tensor(name + ".weight").to(dev)
            b = st.get_tensor(name + ".bias").to(dev) if (name + ".bias") in st.keys() else None
            N, C, KH, KW = W.shape
            p = pack_int4_asym(W)
            w_ref = group_format_quantize(W.float(), 32, WeightFormat.INT4_ASYM).to(torch.float16)
            ok_pack = torch.equal(dequant_int4_asym(p).view(N, C, KH, KW), w_ref)
            ok_wprobe = torch.equal(probe_w_tile(p).view(N, C, KH, KW), w_ref)
            x = torch.randn(B, C, HW, HW, device=dev) * 0.5
            x[:, torch.randint(0, C, (4,))] *= 12
            x = x.half()
            lo, hi = x.float().min().item(), x.float().max().item()
            s_a = (hi - lo) / 255.0
            z_a = float(-128 - round(lo / s_a))
            a_ref = fake_quant_a8(x, s_a, z_a)
            s_t = torch.tensor([s_a], device=dev, dtype=torch.float32)
            z_t = torch.tensor([z_a], device=dev, dtype=torch.float32)
            ok_aprobe = torch.equal(probe_act(x, s_a, z_a), a_ref)
            y32 = F.conv2d(a_ref.float(), w_ref.float(), b.float() if b is not None else None, stride, pad)
            y_cudnn = F.conv2d(a_ref, w_ref, b, stride, pad)
            buf = torch.empty((N, C * KH * KW), device=dev, dtype=torch.float16)
            x_cl, W_cl = x.to(memory_format=torch.channels_last), W.to(memory_format=torch.channels_last)
            y_dec = w4a8_conv2d_decoded(x, p, s_a, z_a, b, (KH, KW), stride, pad, buf)
            y_dec_cl = w4a8_conv2d_decoded(x_cl, p, s_a, z_a, b, (KH, KW), stride, pad, buf)
            scale = y32.abs().max().item()
            err_cudnn = (y_cudnn.float() - y32).abs().max().item() / scale
            err_dec = max((y_dec.float() - y32).abs().max().item(), (y_dec_cl.float() - y32).abs().max().item()) / scale
            dec_bitident = torch.equal(y_dec, y_cudnn)
            t_fp16 = bench(lambda: F.conv2d(x, W, b, stride, pad)) / 1e3
            t_fp16_cl = bench(lambda: F.conv2d(x_cl, W_cl, b, stride, pad)) / 1e3
            t_fq = bench(lambda: F.conv2d(fake_quant_a8(x, s_t, z_t), w_ref, b, stride, pad)) / 1e3
            t_dec = bench(lambda: w4a8_conv2d_decoded(x, p, s_a, z_a, b, (KH, KW), stride, pad, buf)) / 1e3
            t_dec_cl = bench(lambda: w4a8_conv2d_decoded(x_cl, p, s_a, z_a, b, (KH, KW), stride, pad, buf)) / 1e3
            M = y32.shape[0] * y32.shape[2] * y32.shape[3]
            r = dict(layer=name, B=B, HW=HW, stride=stride, M=M, N=N, K=C * KH * KW, pack_bitexact=ok_pack,
                     w_operand_bitexact=ok_wprobe, a_operand_bitexact=ok_aprobe,
                     relerr_cudnn=err_cudnn, relerr_decoded=err_dec, decoded_bitidentical_to_fakequant=dec_bitident, us_fp16_nchw=t_fp16 * 1e3,
                     us_fp16_channels_last=t_fp16_cl * 1e3, us_fakequant=t_fq * 1e3,
                     us_decoded_nchw=t_dec * 1e3, us_decoded_channels_last=t_dec_cl * 1e3)
            rows.append(r)
            print(f"{name:38s} B{B} {M:6d}x{N:5d}x{C*KH*KW:6d} s{stride} bitexact pack/w/a={ok_pack}/{ok_wprobe}/{ok_aprobe} "
                  f"relerr dec {err_dec:.1e} cudnn {err_cudnn:.1e} dec==fq {dec_bitident} | us fp16 {t_fp16*1e3:6.1f} "
                  f"(cl {t_fp16_cl*1e3:6.1f}) fakeq {t_fq*1e3:6.1f} dec {t_dec*1e3:6.1f} "
                  f"(cl {t_dec_cl*1e3:6.1f})", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
