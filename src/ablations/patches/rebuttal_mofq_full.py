"""
Appendix A.14, Table 12: full MoFQ-style baseline on SDXL W4A8.

MoFQ (Zhang et al. 2023) picks ONE format per layer, INT vs FP at the same bit width, by
quantisation error. The activations-only row covers one side; this arm does both:
  * weights: per LAYER, INT4-asym vs FP4-E2M1 (per-output-channel scales, as in Chameleon's
    quantisers), whichever gives the lower total squared error on that layer's weights.
    Chameleon's per-channel FP16 fallback (best SNR < min_snr_threshold) is kept unchanged, so
    only format selection differs from the shipped arm;
  * activations: per layer, INT8-asym vs FP8-E4M3 by calibration MSE, one range over all
    timesteps (the activations-only row: rebuttal_oracle_lut --candidates INT8_ASYM,FLOAT8_E4M3, B=1).

Usage: python rebuttal_mofq_full.py --target sdxl --mode oracle --candidates INT8_ASYM,FLOAT8_E4M3 \
           -- <sdxl CLI args> --num-buckets 1
"""
import atexit
import json
import os
from collections import Counter

import torch

from _shim import parse_target, import_target, patch_symbol
import rebuttal_oracle_lut


def install_weight_patch():
    cfg = parse_target()
    fwd = cfg["forwarded"]
    out_dir = fwd[fwd.index("--output-dir") + 1] if "--output-dir" in fwd else "."
    selector, quant = import_target(cfg)
    QF = selector.QuantFormat
    CANDS = [QF.INT4_ASYM, QF.FP4_E2M1]
    stats = {"layers": Counter(), "fp16_channels": 0, "channels": 0}

    def q(ch, f):
        if f == QF.INT4_ASYM:
            return selector.quantize_to_int4_asymmetric(ch)[0]
        return selector.quantize_to_fp4_e2m1(ch)

    def select_formats_for_layer(weight_tensor, layer_name, is_conv=False, formats=None,
                                 min_snr_threshold=20.0, mx_block_size=32, verbose=False):
        C = weight_tensor.size(0)
        flat = weight_tensor.view(C, -1).float()
        err = {f: 0.0 for f in CANDS}     # total squared error per candidate (fallback channels included)
        snr = []
        for c in range(C):
            ch = flat[c]
            s = {}
            for f in CANDS:
                qc = q(ch, f).float()
                err[f] += float(((qc - ch) ** 2).sum())
                s[f] = selector.compute_snr_db(ch, qc)
            # FP16 fallback decided exactly as in the shipped arm: best SNR over the FULL W4 palette
            full = selector.compute_snr_for_all_formats(ch, formats, mx_block_size)
            s["_fallback"] = max(full.values()) < min_snr_threshold
            snr.append(s)
        layer_f = min(CANDS, key=lambda f: err[f])
        infos, counts = [], Counter()
        for c in range(C):
            fb = snr[c].pop("_fallback")
            f = QF.FP16 if fb else layer_f      # same FP16 channels as the shipped selection
            infos.append(selector.ChannelFormatInfo(channel_idx=c, selected_format=f,
                                                    snr_db=snr[c][layer_f], all_snrs=dict(snr[c])))
            counts[f] += 1
        stats["layers"][layer_f.value] += 1
        stats["fp16_channels"] += counts.get(QF.FP16, 0)
        stats["channels"] += C
        return selector.LayerFormatInfo(layer_name=layer_name, channel_formats=infos,
                                        format_distribution=dict(counts))

    patch_symbol("select_formats_for_layer", select_formats_for_layer, selector, quant)

    def dump():
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "mofq_weight_stats.json"), "w") as fh:
            json.dump({"layers": dict(stats["layers"]), "fp16_channels": stats["fp16_channels"],
                       "channels": stats["channels"]}, fh)
        print(f"[rebuttal_mofq_full] MoFQ weights: per-layer {dict(stats['layers'])}, "
              f"FP16-fallback channels {stats['fp16_channels']}/{stats['channels']}")
    atexit.register(dump)
    print("[rebuttal_mofq_full] MoFQ-style weight selection installed (per layer INT4-asym vs FP4-E2M1)")


if __name__ == "__main__":
    install_weight_patch()
    rebuttal_oracle_lut.main()      # activation side = the MoFQ-style activations-only row (re-parses the same argv)
