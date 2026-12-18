"""
Appendix A.14, Table 13 (bottom): does the timestep axis matter at lower activation precision?
Runs Chameleon at W4A6 by mapping every 8-bit activation format to its 6-bit counterpart, so the
SAME kappa/SNR routing (and LUT) is used, only with 6-bit element formats:

    INT8-asym   -> INT6-asym   scale=(max-min)/63, zp=round(-min/scale), q in [0,63]
    FP8 E4M3    -> FP6 E2M3    (OCP: bias 1, max 7.5)    scale = max|x| / 7.5
    FP8 E5M2    -> FP6 E3M2    (OCP: bias 3, max 28)     scale = max|x| / 28
    MXFP8 E4M3  -> MXFP6 E2M3  block 32, shared 2^floor(log2 max)   (SDXL shortcut layers)
    MXINT8      -> MXINT6      block 32

SDXL (--target sdxl): static per-bucket scales (patches the calibrator's compute_scale_zp and the
fake-quantiser's _apply_format). DiT (--target dit): dynamic per-tensor scales (patches
pertensor_quant_activation). Optional --force {INT8_ASYM,FLOAT8_E4M3,FLOAT8_E5M2} pins every
non-shortcut layer to one format (SDXL: "single-format A6" baseline).

Usage: python rebuttal_a6.py --target sdxl [--force FLOAT8_E4M3] -- <CLI args incl. --num-buckets B>
"""
import argparse
import torch
from _shim import parse_target, import_target, patch_symbol, run_cli


def minifloat(x, e_bits, m_bits, bias, fmax):
    """Round-to-nearest-even onto a sign/e_bits/m_bits minifloat (no inf/nan, saturating)."""
    a = x.abs().clamp(max=fmax)
    min_exp = 1 - bias                                   # exponent of the smallest normal
    e = torch.floor(torch.log2(a.clamp(min=2.0 ** (min_exp - m_bits - 1))))
    e = torch.clamp(e, min=min_exp)                      # subnormals share min_exp
    step = torch.exp2(e - m_bits)
    return torch.sign(x) * torch.clamp(torch.round(a / step) * step, max=fmax)


def fp6_e2m3(x): return minifloat(x, 2, 3, 1, 7.5)
def fp6_e3m2(x): return minifloat(x, 3, 2, 3, 28.0)


def int6_asym(x, s, zp):
    return (torch.clamp(torch.round(x / s + zp), 0.0, 63.0) - zp) * s


def mx6(x, block, use_fp):
    shape = x.shape; flat = x.flatten(); n = flat.numel()
    pad = (block - n % block) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    b = flat.view(-1, block)
    bs = torch.exp2(torch.floor(torch.log2(b.abs().amax(1, keepdim=True).clamp(min=1e-10))))
    nrm = b / bs                                         # in (-2, 2)
    q = fp6_e2m3(nrm) if use_fp else torch.clamp(torch.round(nrm / (2.0 / 31)), -32, 31) * (2.0 / 31)
    return (q * bs).flatten()[:n].view(shape)


def self_test():
    v = torch.tensor([0.0, 0.1, 0.13, 1.0, 1.06, 7.4, 7.5, 100.0, -3.3])
    print("[rebuttal A6] E2M3", fp6_e2m3(v).tolist())
    print("[rebuttal A6] E3M2", fp6_e3m2(v).tolist())
    g2 = sorted(set(fp6_e2m3(torch.linspace(0, 8, 4001)).tolist()))
    g3 = sorted(set(fp6_e3m2(torch.linspace(0, 30, 6001)).tolist()))
    assert len(g2) == 32 and max(g2) == 7.5, (len(g2), max(g2))
    assert len(g3) == 32 and max(g3) == 28.0, (len(g3), max(g3))
    print(f"[rebuttal A6] grid sizes OK: E2M3 {len(g2)} non-neg levels (max 7.5), E3M2 {len(g3)} (max 28)")


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser()
    p.add_argument("--force", choices=["INT8_ASYM", "FLOAT8_E4M3", "FLOAT8_E5M2"], default=None)
    args = p.parse_args(cfg["leftover"])
    self_test()
    if cfg["module"] == "chameleon_generation":                       # ── SDXL ──
        selector, quant = import_target(cfg)
        import dynamic_fake_quant as dfq
        QF = selector.QuantFormat
        S = selector.PerBucketActivationStats
        orig_scale = S.compute_scale_zp

        def compute_scale_zp(self, bucket_idx, fmt):
            mn, mx = self.min_val[bucket_idx], self.max_val[bucket_idx]
            amax = max(abs(mn), abs(mx), 1e-8)
            if fmt == QF.FLOAT8_E4M3:
                return amax / 7.5, 0.0
            if fmt == QF.FLOAT8_E5M2:
                return amax / 28.0, 0.0
            if fmt == QF.INT8_ASYM:
                r = mx - mn; s = r / 63.0 if r > 1e-8 else 1.0
                return s, float(round(-mn / max(s, 1e-8)))
            return orig_scale(self, bucket_idx, fmt)
        S.compute_scale_zp = compute_scale_zp

        D = dfq.DynamicTimestepFakeQuantize

        def _apply_format(self, x, fmt_code, scale, zp):
            od = x.dtype; xf = x.float(); s = max(scale, 1e-8)
            if fmt_code == dfq.FORMAT_INT8_ASYM:
                r = int6_asym(xf, s, zp)
            elif fmt_code == dfq.FORMAT_FP8_E4M3:
                r = fp6_e2m3(xf / s) * s
            elif fmt_code == dfq.FORMAT_FP8_E5M2:
                r = fp6_e3m2(xf / s) * s
            elif fmt_code == dfq.FORMAT_MXFP8_E4M3:
                r = mx6(xf, self.mx_block_size, True)
            elif fmt_code == dfq.FORMAT_MXINT8:
                r = mx6(xf, self.mx_block_size, False)
            else:
                r = xf
            return r.to(od)
        D._apply_format = _apply_format

        if args.force:
            forced = QF[args.force]; orig_route = selector.route_format_by_kurtosis_snr

            def route(kurtosis, diffusion_snr, is_shortcut=False):
                return orig_route(kurtosis, diffusion_snr, is_shortcut) if is_shortcut else forced
            patch_symbol("route_format_by_kurtosis_snr", route, selector, quant)
        print(f"[rebuttal A6] SDXL activations -> 6-bit palette (INT6-asym / FP6 E2M3 / FP6 E3M2 / MXFP6); force={args.force}")
    else:                                                               # ── DiT ──
        q, _ = import_target(cfg)
        assert not args.force, "--force is SDXL-only"

        def pertensor_quant_activation(x, fmt_code):
            od = x.dtype; xf = x.float()
            mn, mx = xf.min(), xf.max()
            if fmt_code == q.FORMAT_INT8_ASYM:
                s = torch.clamp((mx - mn) / 63.0, min=1e-8); zp = torch.round(-mn / s)
                r = int6_asym(xf, s, zp)
            else:
                amax = torch.maximum(mn.abs(), mx.abs()).clamp(min=1e-8)
                if fmt_code == q.FORMAT_FP8_E4M3:
                    s = amax / 7.5; r = fp6_e2m3(xf / s) * s
                else:
                    s = amax / 28.0; r = fp6_e3m2(xf / s) * s
            return r.to(od)
        q.pertensor_quant_activation = pertensor_quant_activation
        print("[rebuttal A6] DiT per-tensor activations -> 6-bit palette (INT6-asym / FP6 E2M3 / FP6 E3M2)")
    run_cli(cfg)


if __name__ == "__main__":
    main()
