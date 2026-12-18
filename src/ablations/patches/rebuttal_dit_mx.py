"""
Appendix A.14, real kernels: "Chameleon-MX", deployable on hardware with native block-scaled
MMA (e.g. NVIDIA Blackwell). Identical to Chameleon-DiT (input-aware per-layer format selection,
macro-routed per-tensor FP8 activations) except (a) the weight group quantisers are replaced by
MX-native versions from src/kernels/mx_quant.py: block 32, power-of-two (E8M0) block scales,
E4M3-exact elements; GROUP_SIZE_SEARCH is pinned to [32] (the MX block size); and (b) the
per-tensor activation scale is rounded up to a power of two so it folds into the E8M0 block
scales of the MXFP8 GEMM (one shared exponent per tensor).

Usage:
    python rebuttal_dit_mx.py --target dit -- --weight-bits 4 --input-aware-weights ...
"""
import sys
from collections import Counter
from pathlib import Path

from _shim import parse_target, import_target, run_cli

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kernels"))
import mx_quant  # noqa: E402


def main():
    cfg = parse_target()
    assert cfg["module"] == "chameleon_dit_generation", "pass --target dit"
    q, _ = import_target(cfg)
    mx_quant.self_test()
    # group_format_quantize resolves these names in the module globals at call time
    q._group_quant_int4 = mx_quant.group_quant_int4_mx
    q._group_quant_nf4 = mx_quant.group_quant_nf4_mx
    q._group_quant_fp4 = mx_quant.group_quant_fp4_mx
    q.GROUP_SIZE_SEARCH[:] = [32]
    # activations: same macro-routed per-tensor FP8, but the per-tensor scale is a power of two
    q._orig_pertensor_quant_activation = q.pertensor_quant_activation
    q.pertensor_quant_activation = mx_quant.pertensor_quant_activation_pow2
    print("[rebuttal MX] 4-bit primitives -> MX-native (E8M0 block-32); GROUP_SIZE_SEARCH -> [32]; "
          "act per-tensor scale -> power of two")

    Q = q.ChameleonDiTQuantizer
    orig = Q.inject_weight_quantization

    def checked(self, *a, **k):
        r = orig(self, *a, **k)
        res = getattr(self, "layer_search_results", None) or {}
        cnt = Counter((v[0], getattr(v[1], "name", str(v[1]))) for v in
                      (res.values() if isinstance(res, dict) else res))
        print(f"[rebuttal MX] (g,f) histogram {dict(cnt)}")
        assert all(g == 32 for g, _ in cnt), "a layer escaped g=32"
        return r
    Q.inject_weight_quantization = checked
    run_cli(cfg)


if __name__ == "__main__":
    main()
