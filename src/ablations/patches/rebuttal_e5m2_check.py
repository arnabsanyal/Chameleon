"""
Appendix A.14, role of FP8 E5M2 (measurement): is there a MECHANISM behind routing heavy-tailed / low-SNR
activations to FP8 E5M2 rather than E4M3?

Both formats use the shipped static per-(layer, bucket) max-abs scale (E4M3: amax/448, E5M2:
amax/57344) and saturate at the same calibrated amax, so they differ only in
  * resolution near the max: E4M3 has 3 mantissa bits, E5M2 2;
  * reach below the max: E4M3 flushes values below ~amax*2^-18.8 to zero and goes subnormal
    below amax*2^-14.8; E5M2 reaches ~amax*2^-32.8 / subnormal below amax*2^-29.8.
This patch runs ordinary Chameleon SDXL W4A8 generation (cached calibration, unchanged
outputs) and, for every non-shortcut activation tensor at every step, ALSO quantises a random
2^17-element sample with BOTH formats at the shipped amax. Per (layer, bucket) it accumulates:
flush-to-zero and subnormal fractions of nonzero values, saturation fraction (inference |x| >
calibrated amax), SQNR on all values and on the bulk (|x| <= p99), and mean relative error on
all nonzeros and on the smallest 10%. Writes <output-dir>/e5m2_check.json.

Usage: python rebuttal_e5m2_check.py --target sdxl -- <sdxl CLI args incl. --load-weights>
"""
import json
import os
from collections import defaultdict

import torch

from _shim import parse_target, import_target, run_cli

SAMPLE = 1 << 17
KEYS = ["n", "nnz", "flush4", "flush5", "sub4", "sub5", "sat", "sig", "e4", "e5",
        "sig_b", "e4_b", "e5_b", "rel4", "rel5", "rel4_s", "rel5_s", "n_s", "calls",
        "log2_depth_med"]


def _fwd(cfg):
    _, quant = import_target(cfg)
    import dynamic_fake_quant as dfq
    D = dfq.DynamicTimestepFakeQuantize
    orig = D.forward
    stats = defaultdict(lambda: dict.fromkeys(KEYS, 0.0))
    meta = {}
    gen = torch.Generator(device="cpu").manual_seed(0)

    def fwd(self, x, t):
        out = orig(self, x, t)
        if not self.enabled:
            return out
        t_val = int(t.item()) if isinstance(t, torch.Tensor) else int(t)
        b = min(t_val // self.bucket_size, self.num_buckets - 1)
        fmt = int(self.format_lut[b].item())
        s = float(self.scale_lut[b].item()); zp = float(self.zp_lut[b].item())
        if fmt == dfq.FORMAT_FP8_E4M3:
            amax = s * 448.0
        elif fmt == dfq.FORMAT_FP8_E5M2:
            amax = s * 57344.0
        elif fmt == dfq.FORMAT_INT8_ASYM:
            amax = max(abs(-zp * s), abs((255.0 - zp) * s))
        else:
            return out                                  # MX shortcut layers: not in scope
        with torch.no_grad():
            flat = x.detach().reshape(-1)
            if flat.numel() > SAMPLE:
                idx = torch.randint(flat.numel(), (SAMPLE,), generator=gen).to(flat.device)
                flat = flat[idx]
            xf = flat.float()
            s4, s5 = amax / 448.0, amax / 57344.0
            q4 = dfq._fp8_e4m3_fake_quant(xf / s4) * s4
            q5 = dfq._fp8_e5m2_fake_quant(xf / s5) * s5
            a = xf.abs(); nz = a > 0
            p99 = torch.quantile(a, 0.99) if a.numel() <= 1 << 24 else a.max()
            bulk = a <= p99
            d4, d5 = (q4 - xf) ** 2, (q5 - xf) ** 2
            st = stats[(id(self), b)]
            meta.setdefault(id(self), self)
            st["calls"] += 1; st["n"] += xf.numel(); st["nnz"] += int(nz.sum())
            st["flush4"] += int(((q4 == 0) & nz).sum()); st["flush5"] += int(((q5 == 0) & nz).sum())
            st["sub4"] += int(((a < s4 * 2.0 ** -6) & nz).sum()); st["sub5"] += int(((a < s5 * 2.0 ** -14) & nz).sum())
            st["sat"] += int((a > amax).sum())
            st["sig"] += float((xf * xf).sum()); st["e4"] += float(d4.sum()); st["e5"] += float(d5.sum())
            st["sig_b"] += float((xf[bulk] ** 2).sum()); st["e4_b"] += float(d4[bulk].sum()); st["e5_b"] += float(d5[bulk].sum())
            if nz.any():
                an = a[nz]
                r4 = (q4 - xf).abs()[nz] / an; r5 = (q5 - xf).abs()[nz] / an
                st["rel4"] += float(r4.sum()); st["rel5"] += float(r5.sum())
                small = an <= torch.quantile(an, 0.10)
                st["rel4_s"] += float(r4[small].sum()); st["rel5_s"] += float(r5[small].sum()); st["n_s"] += int(small.sum())
                st["log2_depth_med"] += float(torch.log2(amax / an.median().clamp(min=1e-30)))
        return out

    D.forward = fwd
    return quant, stats, meta


def main():
    cfg = parse_target()
    assert cfg["module"] == "chameleon_generation", "SDXL only (--target sdxl)"
    out_dir = None
    fw = cfg["forwarded"]
    if "--output-dir" in fw:
        out_dir = fw[fw.index("--output-dir") + 1]
    quant, stats, meta = _fwd(cfg)

    names = {}
    Q = quant.ChameleonQuantizer
    orig_load = Q.load_weight_quantization

    def load(self, path):
        r = orig_load(self, path)
        for ql, nm in zip(self.quant_layers, self.layer_names):
            names[id(ql.fake_quant)] = (nm, bool(ql.is_shortcut))
        return r
    Q.load_weight_quantization = load
    print("[rebuttal_e5m2_check] E4M3-vs-E5M2 probe installed (generation outputs unchanged)")
    try:
        run_cli(cfg)
    finally:
        rows = []
        for (fid, b), st in stats.items():
            fq = meta[fid]
            nm, sc = names.get(fid, (f"layer@{fid}", False))
            rows.append({"layer": nm, "bucket": b, "shortcut": sc,
                         "routed_fmt": int(fq.format_lut[b].item()), **st})
        os.makedirs(out_dir or ".", exist_ok=True)
        p = os.path.join(out_dir or ".", "e5m2_check.json")
        with open(p, "w") as fh:
            json.dump({"num_buckets": next(iter(meta.values())).num_buckets if meta else None,
                       "sample_per_call": SAMPLE, "rows": rows}, fh)
        print(f"[rebuttal_e5m2_check] wrote {p} ({len(rows)} (layer,bucket) rows)")


if __name__ == "__main__":
    main()
