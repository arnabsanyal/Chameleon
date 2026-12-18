"""
Appendix A.14, SDXL-Turbo format statistics and Table 17: Chameleon-on-MixDQ weight formats and
per-block sensitivity.

Wraps chameleon_weight_fold.chameleon_fake_quant_weight BEFORE the MixDQ custom pipeline does
`from chameleon_weight_fold import chameleon_fake_quant_weight`, so every weight fold is seen.
  * always: logs (layer, w_bit, shape, chosen group size / format or per-channel codes) and
    dumps <output-dir>/turbo_weight_formats.json
  * --revert GROUP: for layers whose name matches GROUP, replace Chameleon's adaptive palette by a
    fixed symmetric per-output-channel INT{w_bit} (max-abs scale) -> sensitivity of that block
    group to the adaptive weight palette. Groups: down | mid | up | attn | ff | resnet
  * --revert-to mixdq: use MixDQ's own calibrated symmetric per-channel fold instead

Usage: python rebuttal_turbo_fold.py --target lcm [--revert up] -- <chameleon_lcm_generation args>
"""
import argparse, atexit, collections, inspect, json, os, sys
import torch
from _shim import parse_target, run_cli

GROUPS = {"down": lambda n: n.startswith("down_blocks"), "mid": lambda n: n.startswith("mid_block"),
          "up": lambda n: n.startswith("up_blocks"), "attn": lambda n: ".attn1." in n or ".attn2." in n,
          "ff": lambda n: ".ff." in n, "resnet": lambda n: ".resnets." in n}


def _caller():
    """(layer name, MixDQ's quantized module under construction) from from_float()'s frame."""
    for fr in inspect.stack()[2:12]:
        fm = fr.frame.f_locals.get("float_mod")
        if fm is not None:
            return getattr(fm, "module_name", None) or "?", fr.frame.f_locals.get("new_mod")
    return "?", None


def _mixdq_fold(w, bits, new_mod):
    """MixDQ's own W{bits} fold: symmetric per-output-channel with its CALIBRATED scales
    (exactly the pipeline's non-Chameleon branch)."""
    lv = float((1 << (bits - 1)) - 1)
    s = new_mod.weight_scales.float().view(-1, *([1] * (w.dim() - 1)))
    return torch.clamp(torch.round(w.float() / s), -lv, lv) * s


def _int_sym_per_channel(w, bits):
    lv = float((1 << (bits - 1)) - 1)
    flat = w.reshape(w.shape[0], -1)
    s = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / lv
    return (torch.clamp(torch.round(flat / s), -lv, lv) * s).reshape(w.shape)


def main():
    cfg = parse_target()
    assert cfg["module"] == "chameleon_lcm_generation", "pass --target lcm"
    p = argparse.ArgumentParser(); p.add_argument("--revert", choices=list(GROUPS), default=None)
    p.add_argument("--revert-to", choices=["mixdq", "naive"], default="naive",
                   help="naive: max-abs per-channel INT-sym (default; Table 17); mixdq: MixDQ's calibrated symmetric fold")
    args = p.parse_args(cfg["leftover"])
    fwd = cfg["forwarded"]
    out_dir = fwd[fwd.index("--output-dir") + 1] if "--output-dir" in fwd else "."
    sys.path.insert(0, str(cfg["code_dir"]))
    import chameleon_weight_fold as cwf
    orig = cwf.chameleon_fake_quant_weight
    log = []

    def wrapped(weight, weight_bits):
        name, new_mod = _caller()
        if args.revert and GROUPS[args.revert](name):
            log.append(dict(layer=name, w_bit=weight_bits, shape=list(weight.shape), reverted=True, to=args.revert_to))
            if args.revert_to == "mixdq":
                assert new_mod is not None and hasattr(new_mod, "weight_scales"), f"no MixDQ scales for {name}"
                return _mixdq_fold(weight, weight_bits, new_mod), {"reverted": True}
            return _int_sym_per_channel(weight.float(), weight_bits), {"reverted": True}
        q, info = orig(weight, weight_bits)
        e = dict(layer=name, w_bit=weight_bits, shape=list(weight.shape), reverted=False)
        if "codes" in info:
            e["codes"] = dict(collections.Counter(int(c) for c in info["codes"]))
        else:
            e.update(group_size=info.get("group_size"), format=info.get("format"), snr_db=info.get("snr_db"))
        log.append(e)
        return q, info
    cwf.chameleon_fake_quant_weight = wrapped

    def dump():
        os.makedirs(out_dir, exist_ok=True)
        json.dump(dict(revert=args.revert, revert_to=args.revert_to, layers=log), open(os.path.join(out_dir, "turbo_weight_formats.json"), "w"), indent=1)
        print(f"[rebuttal_turbo_fold] logged {len(log)} weight folds (revert={args.revert}) "
              f"reverted={sum(e['reverted'] for e in log)} unnamed={sum(e['layer'] == '?' for e in log)}")
    atexit.register(dump)
    print(f"[rebuttal_turbo_fold] weight-fold logger installed; revert={args.revert}")
    run_cli(cfg)


if __name__ == "__main__":
    main()
