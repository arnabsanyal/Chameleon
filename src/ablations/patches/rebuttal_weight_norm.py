"""
Appendix A.14, Table 10: sensitivity of Chameleon's weight-format selection to the
error measure. Shipped: per output channel, argmax over formats of L2-SNR
10*log10(E[x^2]/E[(x-q)^2]). This patch ranks formats by an alternative measure instead,
while the FP16 fallback (best L2-SNR < min_snr_threshold) is left on L2 so that only the
format RANKING changes, not how many channels stay in FP16.

  --norm l2      shipped (control)
  --norm l1      20*log10(E|x| / E|x-q|)
  --norm linf    20*log10(max|x| / max|x-q|)
  --norm cos     -10*log10(1 - cos(x, q))

Writes <output-dir>/weight_norm_stats.json: per-format channel counts and agreement with L2.

Usage: python rebuttal_weight_norm.py --target sdxl --norm l1 -- <sdxl CLI args>
"""
import argparse, atexit, json, math, os
from collections import Counter

import torch
from _shim import parse_target, import_target, patch_symbol, run_cli


def score(x, q, norm):
    x = x.float(); e = x - q.float()
    if norm == "l1":
        return 20 * math.log10((x.abs().mean() / e.abs().mean().clamp(min=1e-12)).item() + 1e-12)
    if norm == "linf":
        return 20 * math.log10((x.abs().max() / e.abs().max().clamp(min=1e-12)).item() + 1e-12)
    if norm == "cos":
        c = torch.nn.functional.cosine_similarity(x.flatten(), q.float().flatten(), dim=0).item()
        return -10 * math.log10(max(1 - c, 1e-12))
    return 10 * math.log10((x.pow(2).mean() / e.pow(2).mean().clamp(min=1e-20)).item() + 1e-12)


def main():
    cfg = parse_target()
    p = argparse.ArgumentParser(); p.add_argument("--norm", choices=["l2", "l1", "linf", "cos"], required=True)
    args = p.parse_args(cfg["leftover"])
    fwd = cfg["forwarded"]
    out_dir = fwd[fwd.index("--output-dir") + 1] if "--output-dir" in fwd else "."
    selector, quant = import_target(cfg)
    QF = selector.QuantFormat
    orig_all = selector.compute_snr_for_all_formats
    stats = dict(norm=args.norm, chosen=Counter(), l2_choice=Counter(), agree=0, total=0, fp16=0)

    # re-quantise once per format so the alternative score sees the same q as the L2 SNR
    def quantize(x, fmt, bs):
        orig = x.float()
        fn = {QF.INT4_SYM: lambda t: selector.quantize_to_int4_symmetric(t)[0],
              QF.INT4_ASYM: lambda t: selector.quantize_to_int4_asymmetric(t)[0],
              QF.NF4: selector.quantize_to_nf4, QF.FP4_E2M1: selector.quantize_to_fp4_e2m1,
              QF.MXINT4: lambda t: selector.quantize_to_mxint4(t, bs),
              QF.MXFP4_E2M1: lambda t: selector.quantize_to_mxfp4_e2m1(t, bs),
              QF.INT8_SYM: lambda t: selector.quantize_to_int8_symmetric(t)[0],
              QF.INT8_ASYM: lambda t: selector.quantize_to_int8_asymmetric(t)[0],
              QF.MXINT8: lambda t: selector.quantize_to_mxint8(t, bs)}[fmt]
        return fn(orig)

    def select_best_format_for_channel(channel_data, formats=None, min_snr_threshold=20.0, mx_block_size=32):
        l2 = orig_all(channel_data, formats, mx_block_size)
        l2_best = max(l2, key=l2.get)
        if args.norm == "l2":
            best = l2_best; alt = l2
        else:
            alt = {f: score(channel_data, quantize(channel_data, f, mx_block_size), args.norm) for f in l2}
            best = max(alt, key=alt.get)
        stats["total"] += 1; stats["l2_choice"][l2_best.value] += 1
        stats["agree"] += int(best == l2_best)
        best_snr = l2[best]
        if l2[l2_best] < min_snr_threshold:          # FP16 fallback decided on L2 (shipped rule)
            best = QF.FP16; l2[QF.FP16] = float("inf"); stats["fp16"] += 1
        stats["chosen"][best.value] += 1
        return selector.ChannelFormatInfo(channel_idx=-1, selected_format=best, snr_db=best_snr, all_snrs=l2)

    patch_symbol("select_best_format_for_channel", select_best_format_for_channel, selector, quant)

    def dump():
        os.makedirs(out_dir, exist_ok=True)
        s = dict(stats, chosen=dict(stats["chosen"]), l2_choice=dict(stats["l2_choice"]),
                 agreement=stats["agree"] / max(stats["total"], 1))
        json.dump(s, open(os.path.join(out_dir, "weight_norm_stats.json"), "w"), indent=1)
        print(f"[rebuttal_weight_norm] norm={args.norm} channels={stats['total']} agreement_with_L2={s['agreement']:.3f} chosen={s['chosen']}")
    atexit.register(dump)
    print(f"[rebuttal_weight_norm] weight-format ranking by {args.norm} (FP16 fallback stays on L2)")
    run_cli(cfg)


if __name__ == "__main__":
    main()
