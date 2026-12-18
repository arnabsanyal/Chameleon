"""Chameleon-MX weight quantisers (paper Appendix A.14): Chameleon-DiT's 4-bit palette constrained to what
Blackwell's block-scaled tensor cores execute natively.

  * block = 32 input channels (= the MX block; Chameleon-DiT already picks g=32 everywhere)
  * one power-of-two scale per block (E8M0); per block we try the two nearest exponents and keep
    the lower-MSE one (a fair MX quantiser, not "always round the scale up")
  * every dequantised element / scale is EXACTLY representable in E4M3, so all three formats run
    as ONE MXFP8 x MXFP8 GEMM (activations: E4M3/E5M2 per-tensor -> unit block scales + epilogue)

      INT4_ASYM : w = (q - z) * 2^e,  q, z in [0, 15]          -> element q - z in [-15, 15]
      FP4_E2M1  : w = e2m1 * 2^e                                -> OCP MXFP4 exactly
      NF4       : w = nf4_e4m3[i] * 2^e,  NF4 levels rounded to E4M3 (only change of a format)

Functions take/return a (n_groups, 32) float tensor of de-quantised values (fake-quant), with the
same signature as chameleon_dit_quant._group_quant_*; `encode_*` additionally return the E4M3
elements and the integer exponent for the kernel.
"""
import torch

NF4_LEVELS = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
              -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
              0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
              0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
FP4_LEVELS = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _e4m3(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def _snap(normed, levels):
    mids = (levels[:-1] + levels[1:]) / 2
    return levels[torch.bucketize(normed.contiguous(), mids)]


def _best_of_two(grouped, e_hi, quant_at):
    """quant_at(e) -> (dq, elem); pick per-row the exponent in {e_hi, e_hi-1} with lower MSE."""
    best = None
    for e in (e_hi, e_hi - 1):
        dq, elem = quant_at(e)
        err = ((dq - grouped) ** 2).sum(dim=1, keepdim=True)
        if best is None:
            best = [dq, elem, e, err]
        else:
            m = err < best[3]
            best = [torch.where(m, dq, best[0]), torch.where(m, elem, best[1]),
                    torch.where(m, e, best[2]), torch.where(m, err, best[3])]
    return best[0], best[1], best[2]


def encode_int4_mx(grouped):
    g = grouped.float()
    lo, hi = g.min(1, keepdim=True)[0], g.max(1, keepdim=True)[0]
    e_hi = torch.ceil(torch.log2((hi - lo).clamp(min=1e-30) / 15))

    def at(e):
        s = torch.exp2(e)
        z = torch.clamp(torch.round(-lo / s), 0, 15)
        q = torch.clamp(torch.round(g / s + z), 0, 15)
        return (q - z) * s, q - z
    return _best_of_two(g, e_hi, at)


def encode_fp4_mx(grouped):
    g = grouped.float()
    lv = torch.tensor(FP4_LEVELS, device=g.device)
    amax = g.abs().max(1, keepdim=True)[0].clamp(min=1e-30)
    e_hi = torch.ceil(torch.log2(amax / 6))

    def at(e):
        s = torch.exp2(e)
        el = _snap((g / s).clamp(-6, 6), lv)
        return el * s, el
    return _best_of_two(g, e_hi, at)


def encode_nf4_mx(grouped):
    g = grouped.float()
    lv = _e4m3(torch.tensor(NF4_LEVELS, device=g.device))
    amax = g.abs().max(1, keepdim=True)[0].clamp(min=1e-30)
    e_hi = torch.ceil(torch.log2(amax))

    def at(e):
        s = torch.exp2(e)
        el = _snap((g / s).clamp(-1, 1), lv)
        return el * s, el
    return _best_of_two(g, e_hi, at)


def _dq(enc):
    def f(grouped):
        return enc(grouped)[0].to(grouped.dtype)
    f.__name__ = enc.__name__.replace("encode", "group_quant")
    return f


group_quant_int4_mx = _dq(encode_int4_mx)
group_quant_fp4_mx = _dq(encode_fp4_mx)
group_quant_nf4_mx = _dq(encode_nf4_mx)


def self_test(device="cpu"):
    torch.manual_seed(0)
    w = torch.randn(4096, 32, device=device) * torch.rand(4096, 1, device=device) * 0.1
    for enc in (encode_int4_mx, encode_fp4_mx, encode_nf4_mx):
        dq, el, e = enc(w)
        assert torch.equal(_e4m3(el), el), f"{enc.__name__}: elements not E4M3-exact"
        assert torch.equal(e, torch.round(e)), "non-integer exponent"
        assert torch.allclose(dq, el * torch.exp2(e)), "dq != elem * 2^e"
        snr = 10 * torch.log10((w ** 2).sum() / ((w - dq) ** 2).sum())
        print(f"  {enc.__name__:16s} OK  SNR {snr:.2f} dB  exp range [{int(e.min())}, {int(e.max())}]")


if __name__ == "__main__":
    self_test()


# ── activations: per-tensor FP8 with a POWER-OF-TWO scale (one shared exponent per tensor) ──
# For floating-point element formats a pow2 scale only shifts the exponent window (no mantissa
# rounding change except at the subnormal / saturation edges), and it folds EXACTLY into the
# E8M0 block scales of an MXFP8 GEMM -> no output rescale pass.
FP8_MAX = {1: 448.0, 2: 57344.0}           # LUT code -> format max (1 = E4M3, 2 = E5M2)


def act_pow2_exponent(amax, code):
    """e such that 2^e >= amax / fmax (smallest such power of two)."""
    return torch.ceil(torch.log2(torch.clamp(amax, min=1e-30) / FP8_MAX[code]))


def pertensor_quant_activation_pow2(x, fmt_code):
    """Drop-in for chameleon_dit_quant.pertensor_quant_activation (FP8 codes); INT8 falls back."""
    if fmt_code not in FP8_MAX:
        import chameleon_dit_quant as _q
        return _q._orig_pertensor_quant_activation(x, fmt_code)
    xf = x.float()
    s = torch.exp2(act_pow2_exponent(xf.abs().amax(), fmt_code))
    dt = torch.float8_e5m2 if fmt_code == 2 else torch.float8_e4m3fn
    return ((xf / s).clamp(-FP8_MAX[fmt_code], FP8_MAX[fmt_code]).to(dt).float() * s).to(x.dtype)
