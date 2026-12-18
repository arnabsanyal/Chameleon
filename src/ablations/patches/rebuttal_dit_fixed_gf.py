"""
Appendix A.14, Table 14: how much of the PixArt-alpha gain is group size?
Restrict Chameleon-DiT's joint (g, f) weight search to a fixed group size and/or
a fixed format, so integer / fixed-FP / NF4 / adaptive can be compared at the
SAME group size (activations unchanged: macro-routed LUT + dynamic per-tensor).

    --group-sizes 32            -> search only g=32
    --formats INT4_ASYM         -> single fixed format (any WeightFormat name)
    --formats NF4,FP4_E2M1      -> restricted palette

Mutates the module-level search tables the quantizer reads at construction
(GROUP_SIZE_SEARCH, FORMAT_SEARCH_BY_BITS[bits]) and verifies after injection
that every layer's chosen (g, f) lies inside the restricted space.

Usage:
    python rebuttal_dit_fixed_gf.py --target dit --group-sizes 32 --formats INT4_ASYM \
        -- --weight-bits 4 --input-aware-weights ...
"""
import argparse
from collections import Counter

from _shim import parse_target, import_target, run_cli


def main():
    cfg = parse_target()
    assert cfg["module"] == "chameleon_dit_generation", "pass --target dit"
    p = argparse.ArgumentParser()
    p.add_argument("--group-sizes", type=str, default=None)
    p.add_argument("--formats", type=str, default=None)
    p.add_argument("--bits", type=int, default=None,
                   help="which FORMAT_SEARCH_BY_BITS entry to restrict (default: --weight-bits)")
    args = p.parse_args(cfg["leftover"])

    fwd = cfg["forwarded"]
    bits = args.bits or (int(fwd[fwd.index("--weight-bits") + 1]) if "--weight-bits" in fwd else 4)

    q, _ = import_target(cfg)
    gs = fs = None
    if args.group_sizes:
        gs = [int(x) for x in args.group_sizes.split(",")]
        q.GROUP_SIZE_SEARCH[:] = gs          # in place: keeps every alias consistent
        print(f"[rebuttal_dit_fixed_gf] GROUP_SIZE_SEARCH -> {q.GROUP_SIZE_SEARCH}")
    if args.formats:
        fs = [q.WeightFormat[n.strip()] for n in args.formats.split(",")]
        q.FORMAT_SEARCH_BY_BITS[bits] = fs
        print(f"[rebuttal_dit_fixed_gf] FORMAT_SEARCH_BY_BITS[{bits}] -> {[f.name for f in fs]}")

    Q = q.ChameleonDiTQuantizer
    for meth in ("inject_weight_quantization", "load_weight_quantization"):
        if not hasattr(Q, meth):
            continue
        orig = getattr(Q, meth)

        def checked(self, *a, _orig=orig, _m=meth, **k):
            r = _orig(self, *a, **k)
            res = getattr(self, "layer_search_results", None) or {}
            cnt, bad = Counter(), 0
            for v in (res.values() if isinstance(res, dict) else res):
                g, f = v[0], v[1]
                fname = getattr(f, "name", str(f))
                cnt[(g, fname)] += 1
                if (gs and g not in gs) or (fs and fname not in [x.name for x in fs]):
                    bad += 1
            print(f"[rebuttal_dit_fixed_gf] after {_m}: (g,f) histogram {dict(cnt)}")
            if bad:
                raise SystemExit(f"[rebuttal_dit_fixed_gf] {bad} layers escaped the restricted search space")
            if not cnt:
                print("[rebuttal_dit_fixed_gf] WARNING: no layer_search_results to verify")
            return r
        setattr(Q, meth, checked)
    run_cli(cfg)


if __name__ == "__main__":
    main()
