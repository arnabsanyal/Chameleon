"""
Appendix A.14, Table 13 (top): calibration-seed variance. Offsets the noise seed of every
SDXL calibration sample (shipped: seed = sample index) by --seed-offset, so B=1 vs B=10 can be
compared against the run-to-run spread of calibration. Generation seeds are untouched.

Usage: python rebuttal_calib_seed.py --target sdxl --seed-offset 1000 -- <sdxl CLI args incl. --num-buckets B>
"""
import argparse
from _shim import parse_target, import_target, run_cli


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser(); p.add_argument("--seed-offset", type=int, required=True)
    args = p.parse_args(cfg["leftover"])
    _, quant = import_target(cfg)
    Q = quant.ChameleonQuantizer
    orig = Q._run_calibration_sample

    def run(self, prompt, sample_idx, *a, **k):
        return orig(self, prompt, sample_idx + args.seed_offset, *a, **k)
    Q._run_calibration_sample = run
    print(f"[rebuttal_calib_seed] calibration noise seeds offset by {args.seed_offset}")
    run_cli(cfg)


if __name__ == "__main__":
    main()
