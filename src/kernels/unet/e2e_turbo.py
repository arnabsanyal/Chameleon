"""
End-to-end SDXL-Turbo with Chameleon W4A8 on real kernels.

Builds the Table 1 Chameleon-LCM W4A8 model (MixDQ's static INT8 activations + Chameleon's per-layer weight
palette, run as fake-quant), then swaps every fake-quant layer for a module that keeps its weights as 4-bit
codes (INT4-asym or NF4, groups of 32, as Chameleon's search chose) and runs turbo_w4a8's kernels:

  decoded : fused activation fake-quant + per-call weight decode + the fake-quant model's own F.linear /
            F.conv2d call -> output bit-identical to the fake-quant model
  fused   : activation fake-quant pre-pass + one Triton GEMM that decodes the 4-bit weights in registers
            (FP16 MMA, FP32 accumulation), linear only; same operands, different accumulation order
  i8      : (--allow-i8) exact-integer INT8-MMA kernel on the activation codes, INT4-asym linear only;
            exact product of the quantized operands, so it differs from fake-quant by fp16 operand rounding
  best    : per GEMM shape, the fastest allowed path (benchmarked once with CUDA graphs)

Reports at 512 px, one step (Turbo's setting):
  - per layer: the 4-bit codes decode bit for bit to the fake-quant model's weight, and on one UNet call every
    real layer's output is bit-identical to the fake-quant layer's (first mismatch reported otherwise)
  - images (batch 1): real kernels vs fake-quant (bit-identical? PSNR), fake-quant vs FP16 for context
  - UNet latency with CUDA graphs at batch 1 (and --batches): FP16, fake-quant, real kernels (decoded / best)
  - UNet weight memory at rest and peak memory of one UNet call

Usage: python e2e_turbo.py --out results/e2e_<gpu>.json [--custom-pipeline <Hub id or dir>] [--batches 1,4,8]
"""
import argparse, collections, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LCM_SRC = os.path.abspath(os.path.join(HERE, "../../chameleon-lcm/generation"))
os.environ.setdefault("MIXDQ_CHAMELEON_WEIGHTS", "1")      # read by the patched pipeline at import
os.environ.setdefault("MIXDQ_CHAMELEON_SRC", LCM_SRC)
sys.path.insert(0, HERE)

import numpy as np                                          # noqa: E402
import torch                                                # noqa: E402
import torch.nn as nn                                       # noqa: E402
import triton.testing                                       # noqa: E402
from diffusers import DiffusionPipeline                     # noqa: E402

import turbo_w4a8 as tk                                     # noqa: E402

PROMPTS = [
    "A man riding a wave on top of a surfboard.",
    "A kitchen with wooden cabinets and a white refrigerator.",
    "Two giraffes standing next to each other in a field.",
    "A plate of food with broccoli, rice and chicken.",
    "A red double decker bus driving down a city street.",
    "A cat sitting on a laptop keyboard on a desk.",
    "A bowl of fruit with bananas, apples and oranges on a table.",
    "A snowboarder jumping in the air over a snowy hill.",
]


# ── real-kernel modules ───────────────────────────────────────────────────────

_BUF = {}


def shared_buffer(numel, device):
    """One decode buffer per device, sized once to the largest decoded layer (layers run in stream order)."""
    d = torch.device(device)
    key = (d.type, d.index if d.index is not None else torch.cuda.current_device())
    b = _BUF.get(key)
    if b is None or b.numel() < numel:
        b = _BUF[key] = torch.empty(numel, device=d, dtype=torch.float16)
    return b


class _Real(nn.Module):
    def __init__(self, p, bias, s_a, z_a):
        super().__init__()
        self.register_buffer("qw", p["qw"])
        self.register_buffer("sc", p["sc"])
        self.register_buffer("zp", p["zp"] if p["zp"] is not None else None)
        self.register_buffer("lut", p["lut"] if p["lut"] is not None else None)
        self.register_buffer("bias", bias)
        self.meta = dict(fmt=p["fmt"], K=p["K"], N=p["N"], group_size=p["group_size"])
        self.s_a, self.z_a = s_a, z_a
        self.mode = {}                      # M -> "decoded" | "fused"
        self.default_mode = "decoded"

    def packed(self):
        return dict(qw=self.qw, sc=self.sc, zp=self.zp, lut=self.lut, **self.meta)

    def weight_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.qw, self.sc, self.zp, self.lut, self.bias) if t is not None)


class RealLinear(_Real):
    def __init__(self, p, bias, s_a, z_a):
        super().__init__(p, bias, s_a, z_a)
        self.in_features, self.out_features = p["K"], p["N"]      # read by the pipeline (add_embedding)

    def forward(self, x):
        p = self.packed()
        M = x.numel() // x.shape[-1]
        mode = self.mode.get(M, self.default_mode)
        if mode == "fused":
            return tk.w4a8_linear_pre(x, p, self.s_a, self.z_a, self.bias)
        if mode == "i8":
            return tk.w4a8_linear_i8(x, p, self.s_a, self.z_a, self.bias, pre_quant=True)
        return tk.w4a8_linear_decoded(x, p, self.s_a, self.z_a, self.bias, shared_buffer(p["N"] * p["K"], x.device))


class RealConv2d(_Real):
    def __init__(self, p, bias, s_a, z_a, conv):
        super().__init__(p, bias, s_a, z_a)
        self.kernel_size = tuple(conv.weight.shape[2:])
        self.stride, self.padding = conv.stride, conv.padding
        d = conv.dilation if isinstance(conv.dilation, (tuple, list)) else (conv.dilation,) * 2
        assert tuple(d) == (1, 1) and conv.groups == 1, (conv.dilation, conv.groups)
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels   # nn.Conv2d attributes
        self.dilation, self.groups = (1, 1), 1

    def forward(self, x):
        p = self.packed()
        return tk.w4a8_conv2d_decoded(x, p, self.s_a, self.z_a, self.bias, self.kernel_size, self.stride,
                                      self.padding, shared_buffer(p["N"] * p["K"], x.device))


def convert(unet, originals):
    """Swap each fake-quant layer for a real-kernel module; verify its codes decode to the fake weight."""
    report = collections.Counter()
    failures = []
    max_numel = 0
    named = dict(unet.named_modules())
    for name, mod in list(named.items()):
        if not getattr(mod, "use_fake_quant_w4", False):
            continue
        W = originals[name]
        fake = mod.weight
        p = None
        for packer in (tk.pack_int4_asym, tk.pack_nf4):
            cand = packer(W)
            if torch.equal(tk.dequant_int4_asym(cand).view_as(fake), fake) and \
               torch.equal(tk.decode_w4(cand).view_as(fake), fake):
                p = cand
                break
        if p is None:
            failures.append(name)               # keep the fake-quant layer (fp16 weight)
            continue
        assert mod.act_scales.numel() == 1 and mod.act_zero_points.numel() == 1
        s_a, z_a = float(mod.act_scales.reshape(-1)[0]), float(mod.act_zero_points.reshape(-1)[0])
        bias = mod.bias.detach() if mod.bias is not None else None
        new = RealConv2d(p, bias, s_a, z_a, mod) if fake.dim() == 4 else RealLinear(p, bias, s_a, z_a)
        parent_name, _, attr = name.rpartition(".")
        setattr(named[parent_name] if parent_name else unet, attr, new)
        report[("conv" if fake.dim() == 4 else "linear", p["fmt"])] += 1
        max_numel = max(max_numel, p["N"] * p["K"])
    shared_buffer(max_numel, "cuda")
    return {f"{k[0]}/{k[1]}": v for k, v in report.items()}, failures


# ── helpers ───────────────────────────────────────────────────────────────────

def gen_images(pipe, n):
    out = []
    for i, prompt in enumerate(PROMPTS[:n]):
        g = torch.Generator("cuda").manual_seed(i)
        with torch.no_grad():
            img = pipe(prompt, num_inference_steps=1, guidance_scale=0.0, height=512, width=512,
                       generator=g, output_type="np").images[0]
        out.append(img)
    return np.stack(out)                       # float in [0, 1]


def to_u8(a):
    return (np.clip(a, 0, 1) * 255).round().astype(np.uint8)


def psnr(a, b):
    mse = np.mean((to_u8(a).astype(np.float64) - to_u8(b).astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def capture_unet_call(pipe):
    cap = {}
    def pre(mod, args, kwargs):
        cap.setdefault("args", args); cap.setdefault("kwargs", kwargs)
    h = pipe.unet.register_forward_pre_hook(pre, with_kwargs=True)
    with torch.no_grad():
        pipe(PROMPTS[0], num_inference_steps=1, guidance_scale=0.0, height=512, width=512,
             generator=torch.Generator("cuda").manual_seed(0), output_type="latent")
    h.remove()
    return cap["args"], cap["kwargs"]


def batched(args, kwargs, b):
    """The captured UNet call repeated b times along the batch dimension (0-dim tensors such as the timestep stay)."""
    B0 = (args[0] if args else kwargs["sample"]).shape[0]
    def rep(v):
        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == B0:
            return torch.cat([v] * b)
        if isinstance(v, dict):
            return {k: rep(x) for k, x in v.items()}
        return v
    return tuple(rep(v) for v in args), {k: rep(v) for k, v in kwargs.items()}


def time_by_batch(res, mode, unet, args, kwargs, batches):
    for b in batches:
        if b != 1:
            res.setdefault("latency_by_batch", {}).setdefault(str(b), {})[mode] = time_unet(unet, *batched(args, kwargs, b))


def time_unet(unet, args, kwargs, iters=50):
    def run():
        with torch.no_grad():
            return unet(*args, **kwargs)
    torch.cuda.synchronize()
    for _ in range(3):
        run()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    run(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    t = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize(); eager = (time.perf_counter() - t) / iters * 1e3
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize(); graph = (time.perf_counter() - t) / iters * 1e3
    del g
    return dict(eager_ms=eager, graph_ms=graph, peak_activation_mb=peak / 2**20)


def module_bytes(unet):
    seen, total = set(), 0
    for t in list(unet.parameters()) + list(unet.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr()); total += t.numel() * t.element_size()
    return total


def capture_layers(unet, args, kwargs, pred):
    """One UNet call on the captured inputs: {name: (input, input strides, output)} for each module matching
    pred, in call order."""
    cap, hs = {}, []
    for name, m in unet.named_modules():
        if pred(m):
            def hook(mod, inp, out, name=name):
                if name not in cap:
                    cap[name] = (inp[0].detach().clone(), tuple(inp[0].stride()), out.detach().clone())
            hs.append(m.register_forward_hook(hook))
    with torch.no_grad():
        unet(*args, **kwargs)
    for h in hs:
        h.remove()
    return cap


def compare_layers(fq, real):
    """Per quantized layer: is the real layer's input and output bit-identical to the fake-quant layer's?
    A layer whose input matches but output does not is an implementation mismatch."""
    rows = []
    for name, (xf, sf, yf) in fq.items():
        if name not in real:
            continue
        xr, _, yr = real[name]
        rows.append(dict(name=name, shape=list(xf.shape), in_stride=list(sf), in_equal=bool(torch.equal(xf, xr)),
                         out_equal=bool(torch.equal(yf, yr)), max_abs=float((yf.float() - yr.float()).abs().max())))
    impl = [r for r in rows if r["in_equal"] and not r["out_equal"]]
    return dict(n_layers=len(rows), n_out_equal=sum(r["out_equal"] for r in rows),
                n_mismatch_with_equal_input=len(impl), mismatches_with_equal_input=impl[:20],
                first_mismatch=next((r for r in rows if not r["out_equal"]), None))


def choose_paths(unet, args, kwargs, allow_i8=False):
    """Record each linear's M, then per (M, N, K, fmt) pick the fastest allowed path (CUDA-graph timing)."""
    seen = {}
    def mk(m):
        def hook(mod, inp):
            x = inp[0]
            seen.setdefault(id(mod), (mod, x.numel() // x.shape[-1]))
        return hook
    hs = [m.register_forward_pre_hook(mk(m)) for m in unet.modules() if isinstance(m, RealLinear)]
    with torch.no_grad():
        unet(*args, **kwargs)
    for h in hs:
        h.remove()
    groups = collections.defaultdict(list)
    for mod, M in seen.values():
        groups[(M, mod.meta["N"], mod.meta["K"], mod.meta["fmt"])].append(mod)
    table = {}
    for (M, N, K, fmt), mods in groups.items():
        m0 = mods[0]
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        p = m0.packed()
        buf = shared_buffer(N * K, x.device)
        cands = [("decoded", lambda: tk.w4a8_linear_decoded(x, p, m0.s_a, m0.z_a, m0.bias, buf)),
                 ("fused", lambda: tk.w4a8_linear_pre(x, p, m0.s_a, m0.z_a, m0.bias))]
        if allow_i8 and fmt == "int4_asym":
            cands.append(("i8", lambda: tk.w4a8_linear_i8(x, p, m0.s_a, m0.z_a, m0.bias, pre_quant=True)))
        t = {}
        for k, f in cands:
            f(); torch.cuda.synchronize()
            t[k] = triton.testing.do_bench_cudagraph(f, rep=50) * 1e3
        best = min(t, key=t.get)
        for m in mods:
            m.mode[M] = best
        table[f"{M}x{N}x{K}/{fmt}"] = dict(n_layers=len(mods), us=t, best=best)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom-pipeline", default="nics-efc/MixDQ",
                    help="MixDQ's pipeline with the W4A8 fake-quant patch, as the few-step generator uses it: the "
                         "Hub id (patched copy in the HF modules cache) or a directory holding the patched pipeline.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=8)
    ap.add_argument("--allow-i8", action="store_true", help="let the per-shape choice use the INT8-MMA kernel")
    ap.add_argument("--batches", default="1,4,8", help="batch sizes to time (images are always generated at batch 1)")
    a = ap.parse_args()
    batches = [int(b) for b in a.batches.split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, triton=triton.__version__)

    pipe = DiffusionPipeline.from_pretrained("stabilityai/sdxl-turbo", custom_pipeline=a.custom_pipeline,
                                             torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.to(torch.float32)                 # as chameleon_lcm_generation.py: fp32 VAE outside autocast
    def fp32(fn):
        def w(*args, **kw):
            args = tuple(x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in args)
            kw = {k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v for k, v in kw.items()}
            with torch.autocast("cuda", enabled=False):
                return fn(*args, **kw)
        return w
    pipe.vae.decode = fp32(pipe.vae.decode)

    # FP16
    unet = pipe.unet.eval()
    args, kwargs = capture_unet_call(pipe)
    res["unet_weights_mb"] = {"fp16": module_bytes(unet) / 2**20}
    img_fp16 = gen_images(pipe, a.n_images)
    res["latency"] = {"fp16": time_unet(unet, args, kwargs)}
    time_by_batch(res, "fp16", unet, args, kwargs, batches)
    originals = {n: m.weight.detach().clone() for n, m in unet.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))}
    print("fp16", res["latency"]["fp16"], flush=True)

    # fake-quant (Table 1 Chameleon-LCM W4A8: bos=True like chameleon_lcm_generation.py's default)
    pipe.quantize_unet(w_bit=4, a_bit=8, bos=True, w_config_yaml=None, a_config_yaml=None)
    unet = pipe.unet
    img_fq = gen_images(pipe, a.n_images)
    res["latency"]["fakequant"] = time_unet(unet, args, kwargs)
    time_by_batch(res, "fakequant", unet, args, kwargs, batches)
    res["unet_weights_mb"]["fakequant"] = module_bytes(unet) / 2**20
    print("fakequant", res["latency"]["fakequant"], flush=True)

    # real kernels
    is_fq = lambda m: getattr(m, "use_fake_quant_w4", False)
    res["noncontiguous_fake_weights"] = [n for n, m in unet.named_modules() if is_fq(m) and not m.weight.is_contiguous()]
    fq_layers = capture_layers(unet, args, kwargs, is_fq)
    res["converted"], res["not_converted"] = convert(unet, originals)
    del originals
    torch.cuda.empty_cache()
    res["unet_weights_mb"]["real"] = module_bytes(unet) / 2**20
    res["decode_buffer_mb"] = sum(b.numel() * 2 for b in _BUF.values()) / 2**20
    print("converted", res["converted"], "not converted", len(res["not_converted"]), flush=True)
    res["layer_check"] = compare_layers(fq_layers, capture_layers(unet, args, kwargs, lambda m: isinstance(m, _Real)))
    del fq_layers
    torch.cuda.empty_cache()
    lc = res["layer_check"]
    print("layer check: %d/%d outputs bit-identical, %d mismatches with identical input; first mismatch: %s"
          % (lc["n_out_equal"], lc["n_layers"], lc["n_mismatch_with_equal_input"], lc["first_mismatch"]), flush=True)
    img_real_dec = gen_images(pipe, a.n_images)
    res["latency"]["real_decoded"] = time_unet(unet, args, kwargs)
    time_by_batch(res, "real_decoded", unet, args, kwargs, batches)
    print("real decoded", res["latency"]["real_decoded"], flush=True)
    res["path_table"] = choose_paths(unet, args, kwargs, a.allow_i8)
    img_real_best = gen_images(pipe, a.n_images)
    res["latency"]["real_best"] = time_unet(unet, args, kwargs)
    print("real best", res["latency"]["real_best"], flush=True)

    res["images"] = dict(
        real_decoded_bitidentical_to_fakequant=bool(np.array_equal(img_real_dec, img_fq)),
        real_decoded_u8_identical_to_fakequant=bool(np.array_equal(to_u8(img_real_dec), to_u8(img_fq))),
        psnr_real_decoded_vs_fakequant=psnr(img_real_dec, img_fq),
        psnr_real_best_vs_fakequant=psnr(img_real_best, img_fq),
        max_absdiff_u8_real_best_vs_fakequant=int(np.abs(to_u8(img_real_best).astype(int) - to_u8(img_fq).astype(int)).max()),
        psnr_fakequant_vs_fp16=psnr(img_fq, img_fp16),
    )
    L = res["latency"]
    res["speedup_vs_fp16"] = {k: L["fp16"]["graph_ms"] / v["graph_ms"] for k, v in L.items()}
    res["speedup_vs_fakequant"] = {k: L["fakequant"]["graph_ms"] / v["graph_ms"] for k, v in L.items()}
    res["speedup_vs_fp16_by_batch"] = {b: {k: v["fp16"]["graph_ms"] / x["graph_ms"] for k, x in v.items()}
                                       for b, v in res.get("latency_by_batch", {}).items()}
    stem = os.path.splitext(os.path.abspath(a.out))[0]
    np.savez_compressed(stem + "_images.npz", fp16=to_u8(img_fp16), fakequant=to_u8(img_fq),
                        real_decoded=to_u8(img_real_dec), real_best=to_u8(img_real_best))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("images", "speedup_vs_fp16", "unet_weights_mb", "converted")}, indent=1))
    print(json.dumps({b: {k: round(x["graph_ms"], 2) for k, x in v.items()} for b, v in res.get("latency_by_batch", {}).items()}))
    print(json.dumps(res["speedup_vs_fp16_by_batch"]))
    print(json.dumps({k: v for k, v in res["layer_check"].items() if k != "mismatches_with_equal_input"}, indent=1))


if __name__ == "__main__":
    main()
