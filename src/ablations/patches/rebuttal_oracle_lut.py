"""
Appendix A.14, Table 12 (MoFQ-style, activations row): replace the kappa/SNR rule by an
error-based choice. Builds the EXACT per-(layer, bucket) MSQE argmin LUT over --candidates
and generates with it (with --num-buckets 1 this is one format per layer, as in MoFQ).
--mode rule keeps the shipped rule LUT and only dumps the agreement statistics.

Flow (SDXL target only):
  1. Normal calibration runs unchanged (stats pass -> rule LUT, scales/zps).
  2. Oracle pass: re-run the calibration prompts with the SAME full-precision
     forward the stats pass uses; for every non-shortcut layer and bucket,
     fake-quantise the layer output with each candidate format using exactly the
     scale/zp the shipped calibrator would assign it (compute_scale_zp), and
     accumulate sum||y - Q_f(y)||^2 and sum||y||^2.
  3. Rewrite the LUT: f* = argmin_f MSQE (shortcut layers keep the MXFP8 pin, so
     the comparison isolates the kappa/SNR rule).  --mode rule keeps the rule LUT
     (analysis only).
  4. Dump per-entry errors, kappa, SNR, rule and oracle choices to
     <output-dir>/oracle_lut_stats.json for the agreement analysis.

Must calibrate from scratch (no --load-weights / --load-activation-lut).

Usage:
    python rebuttal_oracle_lut.py --target sdxl [--mode oracle|rule] -- <sdxl CLI args>
"""
import argparse
import json
import math
import os

import torch

from _shim import parse_target, import_target, run_cli


def _forwarded_value(fwd, flag):
    if flag in fwd:
        i = fwd.index(flag)
        if i + 1 < len(fwd):
            return fwd[i + 1]
    return None


def main():
    cfg = parse_target()
    assert cfg["module"] == "chameleon_generation", "oracle LUT is SDXL-only (--target sdxl)"
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["oracle", "rule"], default="oracle")
    p.add_argument("--candidates", default="INT8_ASYM,FLOAT8_E4M3,FLOAT8_E5M2",
                   help="comma list of QuantFormat names the oracle may choose from "
                        "(MoFQ-style activations-only row: INT8_ASYM,FLOAT8_E4M3 with --num-buckets 1)")
    args = p.parse_args(cfg["leftover"])
    out_dir = _forwarded_value(cfg["forwarded"], "--output-dir") or "."

    selector, quant = import_target(cfg)
    QF = selector.QuantFormat
    CODE = selector.QUANT_FORMAT_TO_CODE
    CANDS = [QF[n.strip()] for n in args.candidates.split(",")]

    # ── oracle-aware forward for both quantized layer classes ────────────────
    def wrap_forward(cls):
        orig = cls.forward

        def fwd(self, x):
            if not getattr(self, "_oracle_on", False):
                return orig(self, x)
            out = self.layer(x)                       # same FP forward as the stats pass
            nb = self.fake_quant.num_buckets
            b = min(self.current_timestep // self.fake_quant.bucket_size, nb - 1)
            y = out.float()
            self._oracle_sig[b] += (y * y).sum(dtype=torch.float64)
            for i, f in enumerate(CANDS):
                prm = self._oracle_params[b][i]
                if prm is None:
                    continue
                q = self.fake_quant._apply_format(y, CODE[f], prm[0], prm[1]).float()
                self._oracle_err[b, i] += ((q - y) ** 2).sum(dtype=torch.float64)
            return out
        cls.forward = fwd

    wrap_forward(quant.ChameleonQuantizedLinear)
    wrap_forward(quant.ChameleonQuantizedConv2d)

    Q = quant.ChameleonQuantizer
    orig_cal = Q.calibrate_activations

    def oracle_cal(self, num_calibration_samples=128, num_inference_steps=20,
                   guidance_scale=7.5, verbose=False):
        orig_cal(self, num_calibration_samples=num_calibration_samples,
                 num_inference_steps=num_inference_steps,
                 guidance_scale=guidance_scale, verbose=verbose)
        nb = self.num_buckets
        alphas = self.pipe.scheduler.alphas_cumprod
        bsize = 1000 // nb

        print(f"\n[rebuttal_oracle_lut] oracle pass: {num_calibration_samples} prompts x "
              f"{num_inference_steps} steps, candidates={[c.name for c in CANDS]}")
        for layer in self.quant_layers:
            st = layer.activation_stats
            dev = layer.layer.weight.device
            layer._oracle_err = torch.zeros(nb, len(CANDS), dtype=torch.float64, device=dev)
            layer._oracle_sig = torch.zeros(nb, dtype=torch.float64, device=dev)
            layer._oracle_params = [
                [st.compute_scale_zp(b, f) if (st is not None and st.has_data(b)) else None
                 for f in CANDS] for b in range(nb)]
            layer._oracle_on = not layer.is_shortcut

        prompts = self._get_calibration_prompts(num_calibration_samples)
        with torch.no_grad():
            for i, pr in enumerate(prompts):
                self._run_calibration_sample(pr, i, num_inference_steps, guidance_scale)
                if (i + 1) % 8 == 0:
                    print(f"[rebuttal_oracle_lut] oracle pass {i + 1}/{len(prompts)}", flush=True)
                    torch.cuda.empty_cache()

        dump, changed, total = [], 0, 0
        FULL = [QF.INT8_ASYM, QF.FLOAT8_E4M3, QF.FLOAT8_E5M2]     # bookkeeping axis (rule may pick outside CANDS)
        share = {m: [[0] * len(FULL) for _ in range(nb)] for m in ("rule", "oracle")}
        for layer, name in zip(self.quant_layers, self.layer_names):
            layer._oracle_on = False
            if layer.is_shortcut or layer.activation_stats is None:
                continue
            st = layer.activation_stats
            ent = {"layer": name, "buckets": []}
            for b in range(nb):
                if not st.has_data(b):
                    continue
                err = layer._oracle_err[b].tolist()
                sig = float(layer._oracle_sig[b])
                kappa = float(st.compute_kurtosis(b))
                t_mid = min(b * bsize + bsize // 2, len(alphas) - 1)
                snr = float(selector.compute_diffusion_snr(t_mid, alphas))
                rule_f = selector.route_format_by_kurtosis_snr(kappa, snr, False)
                ora_i = min(range(len(CANDS)), key=lambda k: err[k])
                ora_f = CANDS[ora_i]
                share["rule"][b][FULL.index(rule_f)] += 1
                share["oracle"][b][FULL.index(ora_f)] += 1
                total += 1
                changed += int(ora_f != rule_f)
                if args.mode == "oracle":
                    sc, zp = st.compute_scale_zp(b, ora_f)
                    layer.fake_quant.calibrate_bucket(b, CODE[ora_f], sc, zp)
                ent["buckets"].append({
                    "b": b, "kappa": kappa, "snr": snr,
                    "rule": rule_f.name, "oracle": ora_f.name,
                    "sqnr_db": {c.name: (10 * math.log10(sig / e) if e > 0 else float("inf"))
                                for c, e in zip(CANDS, err)},
                })
            dump.append(ent)

        agree = 1 - changed / max(total, 1)
        print(f"\n[rebuttal_oracle_lut] rule vs oracle agreement: {agree:.1%} "
              f"({total - changed}/{total} non-shortcut (layer,bucket) entries); "
              f"LUT {'REWRITTEN to oracle' if args.mode == 'oracle' else 'kept as rule'}")
        print("  b | rule  INT8/E4M3/E5M2 | oracle INT8/E4M3/E5M2")
        for b in range(nb):
            print(f"  {b} | {share['rule'][b]} | {share['oracle'][b]}")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "oracle_lut_stats.json"), "w") as fh:
            json.dump({"mode": args.mode, "agreement": agree, "entries": total,
                       "candidates": [c.name for c in CANDS],
                       "share": share, "layers": dump}, fh)
        print(f"[rebuttal_oracle_lut] wrote {os.path.join(out_dir, 'oracle_lut_stats.json')}")

    Q.calibrate_activations = oracle_cal
    print(f"[rebuttal_oracle_lut] calibrate_activations wrapped (mode={args.mode})")
    run_cli(cfg)


if __name__ == "__main__":
    main()
