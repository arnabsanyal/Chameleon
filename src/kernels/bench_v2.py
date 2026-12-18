"""v2 per-layer benchmark + whole-model (PixArt-alpha, canonical Chameleon-DiT W4A8 iaw)
per-image totals over the 282 quantized linears x 20 sampling steps.

Per-image total = sum over layers, steps of time(shape, weight fmt, act fmt at that step),
using the shipped config (per-layer weight format + per-bucket activation-format LUT).
"""
import os
import argparse, collections, json
import torch, torch.nn.functional as F
from triton.testing import do_bench, do_bench_cudagraph
from chameleon_w4a8 import (pack_weight, act_quant, w4a8_linear, fake_quant_reference,
                            FMT_INT4_ASYM, FMT_FP4, FMT_NF4)
from chameleon_w4a8_v2 import pack_weight_v2, amax, cast_fp8, w4a8_gemm, w4a8_linear_v2

CFG = __import__("os").environ.get("CHAM_DIT_CFG", os.path.join(os.environ.get("CHAMELEON_OUTPUT_ROOT", os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "outputs")), "chameleon-dit/saved_configs/coco_eval_w4a8_10b_iaw.json"))
FMT_ID = {"int4_asym": FMT_INT4_ASYM, "fp4_e2m1": FMT_FP4, "nf4": FMT_NF4}
FMT_NAME = {FMT_INT4_ASYM: "INT4", FMT_FP4: "FP4", FMT_NF4: "NF4"}
ACT = {1: "e4m3", 2: "e5m2"}
STEPS = 20


def layer_shape(name):
    img, txt = 2 * 4096, 2 * 120
    if "caption_projection.linear_1" in name:
        return (txt, 4096, 1152)
    if "caption_projection" in name or "attn2.to_k" in name or "attn2.to_v" in name:
        return (txt, 1152, 1152)
    if "ff.net.0" in name:
        return (img, 1152, 4608)
    if "ff.net.2" in name:
        return (img, 4608, 1152)
    return (img, 1152, 1152)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="bench_v2.json")
    ap.add_argument("--graph", action="store_true", help="time with CUDA graphs (no launch overhead)")
    a = ap.parse_args()
    global do_bench
    if a.graph:
        do_bench = lambda f: do_bench_cudagraph(f)
    cfg = json.load(open(CFG))
    # (shape, fmt, act) -> occurrences per image
    occ = collections.Counter()
    for name, L in cfg["layers"].items():
        lut = cfg["activation_lut"][name]["format_lut"]
        for step in range(STEPS):
            t = int(999 - step * 1000 / STEPS)                       # bucket of each sampling step
            code = lut[min(t // (1000 // len(lut)), len(lut) - 1)]
            occ[(layer_shape(name), FMT_ID[L["weight_format"]], ACT.get(code, "e4m3"))] += 1
    print("per-image GEMM calls by (shape, wfmt, act):")
    for k, v in sorted(occ.items(), key=lambda kv: -kv[1]):
        print(f"   {k[0]} {FMT_NAME[k[1]]:>4} {k[2]}  x{v}")

    torch.manual_seed(0); dev = "cuda"; res = {}
    hdr = (f"{'shape':>18} {'w':>4} {'act':>4} | {'err':>7} | {'fp16':>5} {'fakeq':>6} {'v0':>5} | "
           f"{'v2 std':>6} {'v2 fA+cast':>10} {'v2 fA+fused':>11} {'v2 gemm':>7} | best-real/fp16")
    print("\n" + hdr)
    for (shape, wf, af) in sorted(occ, key=lambda k: (k[0], k[1], k[2])):
        M, K, N = shape
        x = torch.randn(M, K, device=dev, dtype=torch.float16); x[:, torch.randperm(K)[:8]] *= 20
        w = torch.randn(N, K, device=dev, dtype=torch.float16) * .02
        b = torch.randn(N, device=dev, dtype=torch.float16) * .01
        pw0 = pack_weight(w, 32, wf); pw = pack_weight_v2(w, 32, wf)
        ref = fake_quant_reference(x, af, pw0, b).float()
        out = w4a8_linear_v2(x, af, pw, b).float()
        out_f = w4a8_linear_v2(x, af, pw, b, fuse_cast=True).float()
        err = max(float((o - ref).abs().max() / ref.abs().max()) for o in (out, out_f))
        xa = amax(x); xq = cast_fp8(x, xa, af)
        t = dict(
            fp16=do_bench(lambda: F.linear(x, w, b)),
            fakeq=do_bench(lambda: fake_quant_reference(x, af, pw0, b)),
            v0=do_bench(lambda: w4a8_linear(*act_quant(x, af), pw0, b)),
            v2_standalone=do_bench(lambda: w4a8_linear_v2(x, af, pw, b)),
            v2_fusedamax_sepcast=do_bench(lambda: w4a8_linear_v2(x, af, pw, b, x_amax=xa)),
            v2_fusedamax_fusedcast=do_bench(lambda: w4a8_linear_v2(x, af, pw, b, x_amax=xa, fuse_cast=True)),
            v2_gemm_only=do_bench(lambda: w4a8_gemm(xq, xa, pw, af, b)),
        )
        t = {k: v * 1e3 for k, v in t.items()}
        best = min(t["v2_fusedamax_sepcast"], t["v2_fusedamax_fusedcast"])
        res[str((shape, wf, af))] = dict(err=err, **t)
        print(f"{M:5d}x{K:5d}x{N:5d} {FMT_NAME[wf]:>4} {af:>4} | {err:7.1e} | {t['fp16']:5.0f} {t['fakeq']:6.0f} "
              f"{t['v0']:5.0f} | {t['v2_standalone']:6.0f} {t['v2_fusedamax_sepcast']:10.0f} "
              f"{t['v2_fusedamax_fusedcast']:11.0f} {t['v2_gemm_only']:7.0f} | {t['fp16'] / best:5.2f}x", flush=True)

    tot = collections.Counter()
    for k, n in occ.items():
        r = res[str(k)]
        for m in ("fp16", "fakeq", "v0", "v2_standalone", "v2_fusedamax_sepcast",
                  "v2_fusedamax_fusedcast", "v2_gemm_only"):
            tot[m] += n * r[m]
    tot["v2_best_fused"] = sum(n * min(res[str(k)]["v2_fusedamax_sepcast"], res[str(k)]["v2_fusedamax_fusedcast"])
                               for k, n in occ.items())
    print("\nPer-image time in the 282 quantized linears x 20 steps (ms):")
    for m in ("fp16", "fakeq", "v0", "v2_standalone", "v2_best_fused", "v2_gemm_only"):
        print(f"   {m:>22}: {tot[m] / 1e3:8.1f} ms   ({tot['fp16'] / tot[m]:.2f}x vs fp16)")
    json.dump(dict(per_shape=res, totals_us=tot, occurrences={str(k): v for k, v in occ.items()}),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
