"""
Appendix A.14, Table 12: training-free TDQ-style proxy on SDXL.

TDQ (So et al., NeurIPS 2023) keeps ONE integer activation format and adapts the quantisation
SCALE per timestep (learned). This proxy keeps the same idea without training:
  * every non-shortcut activation -> INT8-asym (shortcut layers keep MXFP8, as in all arms);
  * one (scale, zero-point) per (layer, timestep bucket), set from calibration data:
      --clip minmax : raw calibration [min, max]  (the earlier collapsed row; diagnostic)
      --clip mse    : clipping range searched per (layer, bucket) to minimise INT8 MSE on a
                      reservoir sample of that bucket's calibration activations.
  --num-buckets (forwarded) sets the timestep granularity (10 = TDQ-like, 1 = static).

Usage: python rebuttal_tdq_proxy.py --target sdxl --clip mse -- <sdxl CLI args> --num-buckets 10
"""
import argparse
import json
import os

import torch

from _shim import parse_target, import_target, patch_symbol, run_cli

RES = 1 << 16          # reservoir size per (layer, bucket)
PER_CALL = 2048        # values sampled per forward call
ALPHAS = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2]


def int8_asym(x, lo, hi):
    s = max((hi - lo) / 255.0, 1e-8)
    zp = round(-lo / s)
    return (torch.clamp(torch.round(x / s + zp), 0, 255) - zp) * s, s, float(zp)


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser()
    p.add_argument("--clip", choices=["minmax", "mse"], required=True)
    p.add_argument("--zero", action="store_true", help="force the INT8 range to include 0 (standard asym practice)")
    p.add_argument("--headroom", type=float, default=1.0, help="scale the calibrated range by this factor")
    args = p.parse_args(cfg["leftover"])
    fwd = cfg["forwarded"]
    out_dir = fwd[fwd.index("--output-dir") + 1] if "--output-dir" in fwd else "."
    selector, quant = import_target(cfg)
    QF = selector.QuantFormat
    S = selector.PerBucketActivationStats

    def route(kurtosis, diffusion_snr, is_shortcut=False):
        return QF.MXFP8_E4M3 if is_shortcut else QF.INT8_ASYM
    patch_symbol("route_format_by_kurtosis_snr", route, selector, quant)

    log = {"clip": args.clip, "zero": args.zero, "headroom": args.headroom, "alpha_hist": {}, "entries": 0,
           "no_zero_buckets": 0, "int8_buckets": 0}
    orig_szp0 = S.compute_scale_zp

    def szp_range(self, bucket_idx, fmt, lo=None, hi=None):
        if fmt != QF.INT8_ASYM:
            return orig_szp0(self, bucket_idx, fmt)
        lo = self.min_val[bucket_idx] if lo is None else lo
        hi = self.max_val[bucket_idx] if hi is None else hi
        log["int8_buckets"] += 1
        log["no_zero_buckets"] += int(lo > 0 or hi < 0)
        if args.zero:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        lo, hi = lo * args.headroom, hi * args.headroom
        s = (hi - lo) / 255.0 if hi - lo > 1e-8 else 1.0
        return s, float(round(-lo / max(s, 1e-8)))
    S.compute_scale_zp = szp_range
    if args.clip == "mse":
        orig_update = S.update
        orig_szp = szp_range
        gen = torch.Generator(device="cpu").manual_seed(0)

        def update(self, activations, bucket_idx):
            orig_update(self, activations, bucket_idx)
            if not hasattr(self, "_res"):
                self._res = [[] for _ in range(self.num_buckets)]
                self._seen = [0] * self.num_buckets
            flat = activations.detach().reshape(-1)
            idx = torch.randint(flat.numel(), (min(PER_CALL, flat.numel()),), generator=gen).to(flat.device)
            self._res[bucket_idx].append(flat[idx].float().cpu())
            self._seen[bucket_idx] += 1
            tot = sum(t.numel() for t in self._res[bucket_idx])
            if tot > 2 * RES:     # keep a uniform-ish subsample: concatenate and thin
                cat = torch.cat(self._res[bucket_idx])
                keep = torch.randperm(cat.numel(), generator=gen)[:RES]
                self._res[bucket_idx] = [cat[keep]]

        def compute_scale_zp(self, bucket_idx, fmt):
            if fmt != QF.INT8_ASYM or not getattr(self, "_res", None) or not self._res[bucket_idx]:
                return orig_szp(self, bucket_idx, fmt)
            x = torch.cat(self._res[bucket_idx])
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            x = x.to(dev)
            lo0, hi0 = self.min_val[bucket_idx], self.max_val[bucket_idx]
            best = None
            for a in ALPHAS:
                q, s, zp = int8_asym(x, a * lo0, a * hi0)
                e = float(((q - x) ** 2).mean())
                if best is None or e < best[0]:
                    best = (e, a, s, zp)
            log["alpha_hist"][best[1]] = log["alpha_hist"].get(best[1], 0) + 1
            log["entries"] += 1
            self._res[bucket_idx] = []        # free memory once used
            return szp_range(self, bucket_idx, fmt, best[1] * lo0, best[1] * hi0)

        S.update = update
        S.compute_scale_zp = compute_scale_zp

    print(f"[rebuttal_tdq_proxy] TDQ-style proxy: all non-shortcut activations INT8-asym, clip={args.clip}")
    try:
        run_cli(cfg)
    finally:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "tdq_proxy_stats.json"), "w") as fh:
            json.dump({k: ({str(a): n for a, n in v.items()} if k == "alpha_hist" else v) for k, v in log.items()}, fh)
        print(f"[rebuttal_tdq_proxy] clip-alpha histogram: {log['alpha_hist']} over {log['entries']} entries")


if __name__ == "__main__":
    main()
