"""
Appendix A.14, Table 11: is the FID gain from routing to FP8 E5M2 just the
extra quantisation noise?

rebuttal_e5m2_check.py showed that at the shipped calibrated amax E5M2 never represents activations better than
E4M3 (2x relative error, no flush/saturation advantage). This patch keeps the shipped rule /
LUT / scales and changes ONLY the (layer, bucket) entries the rule routes to E5M2:

  --mode e4     : quantise them with E4M3 at the same calibrated amax (scale*57344/448).
                  Control: "E5M2 slots -> E4M3", everything else identical.
  --mode noise  : E4M3 as above, PLUS zero-mean multiplicative Gaussian noise x*sigma*N(0,1),
                  with sigma set per call so the total MSE equals what E5M2 would have given on
                  that exact tensor: sigma^2 = (MSE_E5M2 - MSE_E4M3) / mean(x^2).
                  Same error energy and relative (FP-like) structure as E5M2, but random and
                  independent of E5M2's rounding grid.

Reading: noise ~= rule (E5M2) and e4 worse  -> the gain is error magnitude (noise), not the format.
         noise ~= e4                        -> E5M2's deterministic rounding does something specific.

Usage: python rebuttal_e5m2_noise.py --target sdxl --mode {e4,noise} -- <sdxl CLI args>
"""
import argparse

import torch

from _shim import parse_target, import_target, run_cli


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["e4", "noise"])
    p.add_argument("--noise-seed", type=int, default=1234)
    args = p.parse_args(cfg["leftover"])
    import_target(cfg)
    import dynamic_fake_quant as dfq

    D = dfq.DynamicTimestepFakeQuantize
    orig_apply = D._apply_format
    gens = {}
    stats = {"calls": 0, "sigma_sum": 0.0}

    def _gen(dev):
        if dev not in gens:
            gens[dev] = torch.Generator(device=dev).manual_seed(args.noise_seed)
        return gens[dev]

    def apply(self, x, fmt_code, scale, zp):
        if fmt_code != dfq.FORMAT_FP8_E5M2:
            return orig_apply(self, x, fmt_code, scale, zp)
        orig_dtype = x.dtype
        xf = x.float()
        s5 = max(scale, 1e-8)
        s4 = s5 * (57344.0 / 448.0)                       # same amax, E4M3 grid
        q4 = dfq._fp8_e4m3_fake_quant(xf / s4) * s4
        if args.mode == "noise":
            q5 = dfq._fp8_e5m2_fake_quant(xf / s5) * s5
            sig = (xf * xf).mean()
            extra = ((q5 - xf) ** 2).mean() - ((q4 - xf) ** 2).mean()
            sigma = torch.sqrt(extra.clamp(min=0) / sig.clamp(min=1e-30))
            eps = torch.randn(xf.shape, generator=_gen(xf.device), device=xf.device)
            q4 = q4 + xf * sigma * eps
            stats["calls"] += 1
            if stats["calls"] % 20000 == 1:
                stats["sigma_sum"] = float(sigma)
                print(f"[rebuttal_e5m2_noise] call {stats['calls']}: sigma={float(sigma):.4f}", flush=True)
        return q4.to(orig_dtype)

    D._apply_format = apply
    print(f"[rebuttal_e5m2_noise] E5M2-routed slots -> E4M3 (mode={args.mode}, seed={args.noise_seed})")
    run_cli(cfg)


if __name__ == "__main__":
    main()
