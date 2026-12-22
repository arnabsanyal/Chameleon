"""
Profile SDXL-Turbo's UNet in FP16 on one GPU, to size what real low-precision kernels can gain.

Reports: UNet latency (eager and CUDA graph), device time by kernel category (conv, GEMM, attention,
norm/elementwise), the conv/linear layer shapes as GEMMs (M x N x K), and UNet weight bytes.

Usage: python profile_turbo.py --out results/turbo_<gpu>.json [--res 512] [--batch 1] [--iters 20]
"""
import argparse, collections, json, os, re, time

import torch
import torch.nn as nn
from diffusers import StableDiffusionXLPipeline

CATS = [  # first match wins; patterns on lower-cased CUDA kernel names
    ("attention", r"flash|fmha|attention|sdpa|softmax"),
    ("conv", r"conv|fprop|implicit|wgrad|dgrad|nchw|nhwc"),
    ("gemm", r"gemm|nvjet|cutlass|xmma|matmul|_mm_|sgemm|hgemm|cublas"),
    ("norm", r"norm|welford|reduce"),
]


def category(name: str) -> str:
    n = name.lower()
    for cat, pat in CATS:
        if re.search(pat, n):
            return cat
    return "elementwise/other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16").to("cuda")
    unet = pipe.unet.eval()

    # capture the inputs of one real UNet call (1-step generation, no CFG: Turbo's setting)
    cap = {}
    def pre(mod, args, kwargs):
        cap.setdefault("args", args); cap.setdefault("kwargs", kwargs)
    h = unet.register_forward_pre_hook(pre, with_kwargs=True)
    with torch.no_grad():
        pipe(["a photo of a cat sitting on a sofa"] * a.batch, num_inference_steps=1,
             guidance_scale=0.0, height=a.res, width=a.res)
    h.remove()
    args, kwargs = cap["args"], cap["kwargs"]

    def run():
        with torch.no_grad():
            return unet(*args, **kwargs)

    # conv / linear shapes as GEMMs
    layers = []
    def mk(name):
        def hook(m, inp, out):
            x = inp[0]
            if isinstance(m, nn.Conv2d):
                kh, kw = m.kernel_size
                layers.append(dict(name=name, kind="conv", M=out.shape[0] * out.shape[2] * out.shape[3],
                                   N=m.out_channels, K=m.in_channels // m.groups * kh * kw,
                                   kernel=[kh, kw], stride=list(m.stride)))
            else:
                layers.append(dict(name=name, kind="linear", M=x.numel() // x.shape[-1],
                                   N=m.out_features, K=m.in_features))
        return hook
    hs = [m.register_forward_hook(mk(n)) for n, m in unet.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    run()
    for h in hs:
        h.remove()

    # latency: eager, then CUDA graph
    for _ in range(3):
        run()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(a.iters):
        run()
    torch.cuda.synchronize(); eager_ms = (time.perf_counter() - t) / a.iters * 1e3

    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(a.iters):
        g.replay()
    torch.cuda.synchronize(); graph_ms = (time.perf_counter() - t) / a.iters * 1e3

    # device time by kernel category (5 forwards)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            run()
        torch.cuda.synchronize()
    per_kernel = collections.Counter()
    for e in prof.key_averages():
        us = getattr(e, "device_time_total", None)
        if us is None:
            us = getattr(e, "cuda_time_total", 0)
        if us and not e.key.startswith(("aten::", "cuda", "Memcpy", "Memset", "ProfilerStep")):
            per_kernel[e.key] += us / 5
    cats = collections.Counter()
    for k, us in per_kernel.items():
        cats[category(k)] += us
    total_us = sum(cats.values())

    res = dict(
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, res=a.res, batch=a.batch,
        unet_eager_ms=eager_ms, unet_graph_ms=graph_ms, device_time_ms=total_us / 1e3,
        device_time_by_category_ms={k: v / 1e3 for k, v in cats.most_common()},
        top_kernels_ms=[(k[:120], v / 1e3, category(k)) for k, v in per_kernel.most_common(25)],
        unet_weight_mb=sum(p.numel() * p.element_size() for p in unet.parameters()) / 2**20,
        n_conv=sum(l["kind"] == "conv" for l in layers), n_linear=sum(l["kind"] == "linear" for l in layers),
        layers=layers,
    )
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{res['gpu']}: UNet {eager_ms:.1f} ms eager, {graph_ms:.1f} ms graph; device {total_us/1e3:.1f} ms")
    for k, v in cats.most_common():
        print(f"  {k:18s} {v/1e3:7.2f} ms  ({100*v/total_us:4.1f}%)")
    print(f"  layers: {res['n_conv']} conv, {res['n_linear']} linear; weights {res['unet_weight_mb']:.0f} MB")


if __name__ == "__main__":
    main()
