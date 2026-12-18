"""End-to-end PixArt-alpha 1024px latency + image fidelity with the REAL Chameleon W4A8 kernel.

Modes (same pipeline, same seeds; only the 282 quantized linears differ):
  fp16   : stock diffusers pipeline
  fakeq  : the paper's numerics in fake-quant form (dequantized weights from the
           bit-identical quantizer + chameleon_dit_quant.pertensor_quant_activation)
  real   : packed 4-bit weights + Triton v2 W4A8 kernel (FP8 activations)

Per-layer weight format + per-bucket activation format come from the shipped config.
Reports wall-clock per image (pipeline / transformer-only), weight memory, and PSNR of
real vs fakeq images (should be ~identical) and fakeq vs fp16 (quantization effect).
"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn
import triton, triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "chameleon-dit", "generation"))
from chameleon_w4a8 import pack_weight, FMT_INT4_ASYM, FMT_FP4, FMT_NF4          # noqa: E402
from chameleon_w4a8_v2 import pack_weight_v2, w4a8_linear_v2                       # noqa: E402
from chameleon_dit_quant import pertensor_quant_activation                         # noqa: E402
import mx_quant                                                                     # noqa: E402
from chameleon_w4a8_v2 import amax as _amax, cast_fp8 as _cast_fp8, _cvt_fp8       # noqa: E402

MX_ENC = {FMT_INT4_ASYM: mx_quant.encode_int4_mx, FMT_FP4: mx_quant.encode_fp4_mx,
          FMT_NF4: mx_quant.encode_nf4_mx}
_UNIT = {}


def to_blocked(m):
    """cuBLAS 128x4 swizzled block-scale layout."""
    r, c = m.shape
    R, C = -(-r // 128), -(-c // 4)
    p = torch.zeros(R * 128, C * 4, device=m.device, dtype=m.dtype); p[:r, :c] = m
    return p.view(R, 128, C, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def unit_scales(M, K, dev, k=0):
    """activation block scales = 2^-k everywhere (exact pre-scale keeping the fp16 output in range)."""
    if (M, K, k) not in _UNIT:
        _UNIT[(M, K, k)] = to_blocked(torch.full((M, K // 32), 127 - k, device=dev, dtype=torch.uint8)).view(torch.float8_e8m0fnu)
    return _UNIT[(M, K, k)]


MX_K = {"e4m3": 3, "e5m2": 10}           # 448/2^3, 57344/2^10 ~ 56 -> fp16-safe accumulator outputs
MX_OUT = __import__("os").environ.get("MX_OUT", "fp16")    # fp16 (fused epilogue) | fp32 (reference path)


@triton.jit
def _mx_epilogue(y_ptr, amax_ptr, b_ptr, n, N, mult, HAS_BIAS: tl.constexpr, B: tl.constexpr):
    """y <- y * (amax * mult) + bias, in place, fp16."""
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    s = tl.maximum(tl.load(amax_ptr), 1e-8) * mult
    y = tl.load(y_ptr + i, mask=m, other=0.0).to(tl.float32) * s
    if HAS_BIAS:
        y += tl.load(b_ptr + i % N, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + i, y.to(tl.float16), mask=m)


MX_V3 = __import__("os").environ.get("MX_V3", "1") == "1"   # pow2 act scale folded into E8M0 A scales
_ABUF = {}
_BIAS_OK = {}


@triton.jit
def _amax_v3(x_ptr, out_ptr, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.abs(tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32))
    tl.atomic_max(out_ptr, tl.max(v, axis=0), sem="relaxed")


def amax_v3(x):
    out = torch.zeros(1, device=x.device, dtype=torch.float32)
    n = x.numel()
    _amax_v3[(triton.cdiv(n, 8192),)](x, out, n, B=8192, num_warps=8)
    return out


@triton.jit
def _cast_pow2(x_ptr, amax_ptr, y_ptr, sa_ptr, n, nfill, E5M2: tl.constexpr, B: tl.constexpr):
    """y = fp8(x / 2^e), e = ceil(log2(amax / fmax)); also fills the blocked E8M0 A-scale buffer
    with (127 + e) so the GEMM output is already in real units."""
    fmax = 57344.0 if E5M2 else 448.0
    e = tl.math.ceil(tl.math.log2(tl.maximum(tl.load(amax_ptr), 1e-30) / fmax))
    inv = tl.math.exp2(-e)
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    x = tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32) * inv
    tl.store(y_ptr + i, _cvt_fp8(x, E5M2), mask=i < n)
    f = pid * B + tl.arange(0, B)
    tl.store(sa_ptr + f, (127.0 + e).to(tl.uint8), mask=f < nfill)


def mx_linear_v3(x2, act, w_el, w_sc, bias):
    M, K = x2.shape
    key = (M, K)
    if key not in _ABUF:
        nfill = (-(-M // 128) * 128) * (-(-(K // 32) // 4) * 4)
        _ABUF[key] = torch.empty(nfill, device=x2.device, dtype=torch.uint8)
    sa = _ABUF[key]
    xa = amax_v3(x2)
    xq = torch.empty(x2.shape, device=x2.device,
                     dtype=torch.float8_e5m2 if act == "e5m2" else torch.float8_e4m3fn)
    n = x2.numel()
    _cast_pow2[(triton.cdiv(max(n, sa.numel()), 8192),)](x2, xa, xq, sa, n, sa.numel(), E5M2=(act == "e5m2"),
                                                          B=8192, num_warps=8)
    sav = sa.view(torch.float8_e8m0fnu)
    ok = _BIAS_OK.get("mx")
    if bias is not None and ok is not False:
        try:
            y = torch._scaled_mm(xq, w_el.t(), scale_a=sav, scale_b=w_sc, bias=bias, out_dtype=torch.float16)
            _BIAS_OK["mx"] = True
            return y
        except Exception as ex:                       # cuBLAS MX may not take a bias epilogue
            _BIAS_OK["mx"] = False
            print("[mx v3] bias epilogue not supported, using bias pass:", str(ex)[:120])
    y = torch._scaled_mm(xq, w_el.t(), scale_a=sav, scale_b=w_sc, out_dtype=torch.float16)
    if bias is not None:
        y += bias
    return y


def mx_linear(x2, act, w_el, w_sc, bias):
    if MX_V3:
        return mx_linear_v3(x2, act, w_el, w_sc, bias)
    M, K = x2.shape
    N = w_el.shape[0]
    xa = _amax(x2)
    xq = _cast_fp8(x2, xa, act)
    fmax = 57344.0 if act == "e5m2" else 448.0
    if MX_OUT == "fp32":
        y = torch._scaled_mm(xq, w_el.t(), scale_a=unit_scales(M, K, x2.device), scale_b=w_sc, out_dtype=torch.float32)
        y = y * (xa / fmax)
        return (y + bias.float() if bias is not None else y).half()
    k = MX_K[act]
    y = torch._scaled_mm(xq, w_el.t(), scale_a=unit_scales(M, K, x2.device, k), scale_b=w_sc, out_dtype=torch.float16)
    n = y.numel()
    _mx_epilogue[(triton.cdiv(n, 4096),)](y, xa, bias if bias is not None else y, n, N, float(2 ** k) / fmax,
                                          HAS_BIAS=bias is not None, B=4096, num_warps=8)
    return y


def pack_mx(w, wfmt):
    """Chameleon-MX weights -> (E4M3 elements [N,K], blocked E8M0 scales, fake-quant dq fp16)."""
    N, K = w.shape
    dq, el, e = MX_ENC[wfmt](w.float().reshape(-1, 32))
    sc = (e.reshape(N, K // 32) + 127).clamp(0, 254).to(torch.uint8)
    return el.reshape(N, K).to(torch.float8_e4m3fn), to_blocked(sc).view(torch.float8_e8m0fnu), dq.reshape(N, K).half()

CFG = __import__("os").environ.get("CHAM_DIT_CFG", os.path.join(os.environ.get("CHAMELEON_OUTPUT_ROOT", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "outputs")), "chameleon-dit/saved_configs/coco_eval_w4a8_10b_iaw.json"))
FMT_ID = {"int4_asym": FMT_INT4_ASYM, "fp4_e2m1": FMT_FP4, "nf4": FMT_NF4}
ACT = {1: "e4m3", 2: "e5m2"}
PROMPTS = ["A man riding a wave on top of a surfboard.",
           "A plate of food with broccoli and rice on a wooden table.",
           "A red double decker bus driving down a city street.",
           "Two cats sleeping on a couch next to a remote control.",
           "A kitchen with white cabinets and a stainless steel refrigerator.",
           "A giraffe standing next to a tree in a grassy field.",
           "A person skiing down a snowy mountain slope.",
           "A bowl of fruit with bananas and apples on a counter."]

STATE = {"t": 999}


class QLinear(nn.Module):
    def __init__(self, lin, wfmt, lut, mode):
        super().__init__()
        self.mode, self.lut, self.nb = mode, lut, len(lut)
        self.bias = lin.bias
        w = lin.weight.data.half()
        if mode == "real":
            self.pw = pack_weight_v2(w, 32, wfmt)
            self.pw.pop("dq")                                  # keep only packed tensors
        elif mode in ("mx", "mxfakeq"):
            el, sc, dq = pack_mx(w, wfmt)
            if mode == "mx":
                self.w_el, self.w_sc = el, sc
            else:
                self.w = dq
        else:
            self.w = pack_weight(w, 32, wfmt)["dq"].half()
        self.out_features = lin.out_features

    def code(self):
        return int(self.lut[min(STATE["t"] // (1000 // self.nb), self.nb - 1)])

    def forward(self, x):
        c = self.code()
        if self.mode == "real":
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            y = w4a8_linear_v2(x2, ACT[c], self.pw, self.bias)
            return y.reshape(*x.shape[:-1], self.out_features)
        if self.mode == "mx":
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            return mx_linear(x2, ACT[c], self.w_el, self.w_sc, self.bias).reshape(*x.shape[:-1], self.out_features)
        if self.mode == "fakeq32":    # control: identical numerics, fp32 matmul instead of fp16
            return nn.functional.linear(pertensor_quant_activation(x, c).float(), self.w.float(),
                                        None if self.bias is None else self.bias.float()).half()
        if self.mode == "mxfakeq" and MX_V3:
            return nn.functional.linear(mx_quant.pertensor_quant_activation_pow2(x, c), self.w, self.bias)
        return nn.functional.linear(pertensor_quant_activation(x, c), self.w, self.bias)


def install(pipe, cfg, mode):
    tr = pipe.transformer
    for name, L in cfg["layers"].items():
        parent, child = name.rsplit(".", 1)
        mod = tr.get_submodule(parent)
        setattr(mod, child, QLinear(getattr(mod, child), FMT_ID[L["weight_format"]],
                                    cfg["activation_lut"][name]["format_lut"], mode))
    orig = tr.forward

    def fwd(*a, timestep=None, **k):
        if timestep is not None and not STATE.get("graph"):     # graph wrapper sets t itself
            STATE["t"] = int(timestep.flatten()[0].item() if torch.is_tensor(timestep) else timestep)
        return orig(*a, timestep=timestep, **k)
    tr.forward = fwd
    torch.cuda.empty_cache()


def weight_bytes(tr):
    n = 0
    for m in tr.modules():
        if isinstance(m, QLinear):
            src = ([m.pw["codes_t"], m.pw["scale_t"], m.pw["zero_t"]] if m.mode == "real" else
                   [m.w_el, m.w_sc] if m.mode == "mx" else [m.w])
            n += sum(t.numel() * t.element_size() for t in src)
        elif isinstance(m, nn.Linear):
            n += m.weight.numel() * 2
    return n


def timed_transformer(pipe):
    """wrap transformer forward with cuda events to isolate denoiser time."""
    tr, acc = pipe.transformer, []
    orig = tr.forward

    def fwd(*a, **k):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); out = orig(*a, **k); e.record(); acc.append((s, e)); return out
    tr.forward = fwd
    return acc


def _clone(v):
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, dict):
        return {k: _clone(x) for k, x in v.items()}
    return v


class GraphedTransformer:
    """One CUDA graph per denoising timestep (the schedule, hence the per-step activation
    formats, is fixed).  Inputs are copied into static buffers, the graph is replayed."""
    def __init__(self, tr):
        self.tr, self.fwd, self.g = tr, tr.forward, {}

    def __call__(self, hidden_states, encoder_hidden_states=None, timestep=None, **kw):
        key = int(timestep.flatten()[0].item())
        STATE["t"], STATE["graph"] = key, True
        E = self.g.get(key)
        if E is None:
            st = dict(h=hidden_states.clone(), e=encoder_hidden_states.clone(), t=timestep.clone(),
                      kw={k: _clone(v) for k, v in kw.items()})
            call = lambda: self.fwd(st["h"], encoder_hidden_states=st["e"], timestep=st["t"], **st["kw"])
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    call()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=getattr(self, "pool", None)):
                out = call()
            self.pool = g.pool()
            E = self.g[key] = (g, st, out)
        g, st, out = E
        st["h"].copy_(hidden_states); st["e"].copy_(encoder_hidden_states); st["t"].copy_(timestep)
        for k, v in kw.items():
            if torch.is_tensor(v):
                st["kw"][k].copy_(v)
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    if torch.is_tensor(vv):
                        st["kw"][k][kk].copy_(vv)
        g.replay()
        return tuple(o.clone() if torch.is_tensor(o) else o for o in out)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fp16", "fakeq", "real", "mx", "mxfakeq"], required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="e2e_out")
    ap.add_argument("--graph", action="store_true", help="CUDA-graph each denoiser step (fp16/real)")
    a = ap.parse_args()
    from diffusers import PixArtAlphaPipeline
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(CFG))
    pipe = PixArtAlphaPipeline.from_pretrained(cfg["model_id"], torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if a.mode != "fp16":
        install(pipe, cfg, a.mode)
    wb = weight_bytes(pipe.transformer)

    # pre-encode prompts so latency measures denoise+decode (T5 is common to all modes)
    enc = [pipe.encode_prompt(p, do_classifier_free_guidance=True) for p in PROMPTS]
    def run(i, seed):
        pe, pm, ne, nm = enc[i]
        g = torch.Generator("cuda").manual_seed(seed)
        return pipe(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
                    negative_prompt_attention_mask=nm, num_inference_steps=a.steps,
                    guidance_scale=4.5, generator=g, output_type="np").images[0]

    run(0, 0)                                           # warm-up (Triton autotune / cuBLAS)
    if a.graph:
        assert a.mode not in ("fakeq", "mxfakeq"), "fake-quant path has host syncs (.item()); not graphable"
        pipe.transformer.forward = GraphedTransformer(pipe.transformer)
        run(0, 0)                                       # capture all 20 step graphs
    acc = timed_transformer(pipe)
    lat = []
    for r in range(a.reps):
        acc.clear(); torch.cuda.synchronize(); t0 = time.perf_counter()
        run(0, 1000 + r); torch.cuda.synchronize()
        lat.append(((time.perf_counter() - t0) * 1e3, sum(s.elapsed_time(e) for s, e in acc)))
    lat = np.array(lat)
    imgs = []
    for i in range(len(PROMPTS)):
        im = (run(i, 42 + i) * 255).round().astype(np.uint8)
        imgs.append(im); np.save(f"{a.out}/{a.mode}{'_g' if a.graph else ''}_{i}.npy", im)
    res = dict(mode=a.mode, graph=a.graph, gpu=torch.cuda.get_device_name(), steps=a.steps,
               pipeline_ms_median=float(np.median(lat[:, 0])), denoiser_ms_median=float(np.median(lat[:, 1])),
               transformer_weight_MB=wb / 2**20, peak_mem_GB=torch.cuda.max_memory_allocated() / 2**30)
    for ref in ("fp16", "fakeq", "mxfakeq"):
        if ref != a.mode and os.path.exists(f"{a.out}/{ref}_0.npy"):
            res[f"psnr_vs_{ref}"] = float(np.mean([psnr(im, np.load(f"{a.out}/{ref}_{i}.npy"))
                                                    for i, im in enumerate(imgs)]))
    print(json.dumps(res, indent=1))
    json.dump(res, open(f"{a.out}/{a.mode}{'_g' if a.graph else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
