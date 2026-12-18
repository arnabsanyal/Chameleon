"""
Appendix A.14, Table 9: threshold-sensitivity grid.

Sets any of the four routing constants read by route_format_by_kurtosis_snr:
    --k-low   KURTOSIS_LOW        (shipped 3.0)
    --k-high  KURTOSIS_HIGH       (shipped 5.0)
    --tau-low SNR_DIFFUSION_LOW   (shipped 0.2)
    --tau-high SNR_DIFFUSION_HIGH (shipped 2.0)
Generalises routing_perturb_thresholds.py (which only moved the kappa pair).
Like that patch, the run must calibrate from scratch (no --load-weights /
--load-activation-lut), otherwise the baked LUT bypasses routing.

Usage:
    python rebuttal_set_thresholds.py --target sdxl --k-low 2.5 -- <sdxl CLI args>
"""
import argparse

from _shim import parse_target, import_target, patch_symbol, run_cli

CONSTS = {
    "k_low":    "KURTOSIS_LOW",
    "k_high":   "KURTOSIS_HIGH",
    "tau_low":  "SNR_DIFFUSION_LOW",
    "tau_high": "SNR_DIFFUSION_HIGH",
}


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser()
    for k in CONSTS:
        p.add_argument("--" + k.replace("_", "-"), dest=k, type=float, default=None)
    args = p.parse_args(cfg["leftover"])

    selector, quant = import_target(cfg)
    for k, sym in CONSTS.items():
        v = getattr(args, k)
        if v is not None:
            old = getattr(selector, sym)
            patch_symbol(sym, v, selector, quant)
            print(f"[rebuttal_set_thresholds] {sym}: {old} -> {v}")
    if not (selector.KURTOSIS_LOW < selector.KURTOSIS_HIGH
            and selector.SNR_DIFFUSION_LOW < selector.SNR_DIFFUSION_HIGH):
        raise SystemExit("[rebuttal_set_thresholds] inconsistent thresholds (low must be < high)")
    print("[rebuttal_set_thresholds] active: kappa=(%g, %g) tau=(%g, %g)" % (
        selector.KURTOSIS_LOW, selector.KURTOSIS_HIGH,
        selector.SNR_DIFFUSION_LOW, selector.SNR_DIFFUSION_HIGH))
    run_cli(cfg)


if __name__ == "__main__":
    main()
