"""
Chameleon-DiT W4A8 kernel v2 (exact Chameleon numerics; engineering only, numerics unchanged).

vs v0/v1 (chameleon_w4a8.py):
  * coalesced layouts: codes [K/2, N] (two k per byte, low nibble = even k),
    scale [K/G, N] fp32, zero [K/G, N] uint8 — all contiguous along N
  * INT4_ASYM decode = ONE gather from a 32-entry E4M3 table indexed by
    q - z + 16  (value q - z in [-15, 15] is exact in E4M3) — no int->fp16->fp8
    conversion, no row-sum correction
  * act quant: single-pass Triton amax + cast kernel that reads the scale on-device
    (no host sync), or cast fused into the GEMM's A load (A_FP16=True)
Numerics are identical to the fake-quant reference (see chameleon_w4a8.fake_quant_reference).
"""
import torch
import triton
import triton.language as tl

from chameleon_w4a8 import (FMT_INT4_ASYM, FMT_FP4, FMT_NF4, NF4_LEVELS, FP4_LEVELS,
                            pack_weight, amax as amax_v1)


# ── activation side ─────────────────────────────────────────────────────────

@triton.jit
def _amax_kernel(x_ptr, out_ptr, n, B: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    m = tl.zeros((B,), tl.float32)
    for it in range(ITERS):
        i = (pid * ITERS + it) * B + tl.arange(0, B)
        m = tl.maximum(m, tl.abs(tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32)))
    tl.atomic_max(out_ptr, tl.max(m, axis=0))


def amax(x):
    out = torch.zeros(1, device=x.device, dtype=torch.float32)
    n = x.numel(); B, IT = 4096, 8
    _amax_kernel[(triton.cdiv(n, B * IT),)](x, out, n, B=B, ITERS=IT, num_warps=8)
    return out


@triton.jit
def _cvt_fp8(x, E5M2: tl.constexpr):
    """fp32 -> fp8, single round-to-nearest-even (bit-matches torch .to(float8))."""
    if E5M2:
        x = tl.minimum(tl.maximum(x, -57344.0), 57344.0)
        y = tl.inline_asm_elementwise("cvt.rn.satfinite.e5m2x2.f32 $0, $1, $1;", "=h,f", [x],
                                      dtype=tl.int16, is_pure=True, pack=1)
        return (y & 0xFF).to(tl.int8).to(tl.float8e5, bitcast=True)
    else:
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        y = tl.inline_asm_elementwise("cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;", "=h,f", [x],
                                      dtype=tl.int16, is_pure=True, pack=1)
        return (y & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _cast_kernel(x_ptr, amax_ptr, y_ptr, n, E5M2: tl.constexpr, B: tl.constexpr):
    fmax = 57344.0 if E5M2 else 448.0
    inv = fmax / tl.maximum(tl.load(amax_ptr), 1e-8)
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32) * inv
    tl.store(y_ptr + i, _cvt_fp8(x, E5M2), mask=i < n)


def cast_fp8(x, x_amax, fmt):
    dt = torch.float8_e5m2 if fmt == "e5m2" else torch.float8_e4m3fn
    y = torch.empty(x.shape, device=x.device, dtype=dt)
    n = x.numel()
    _cast_kernel[(triton.cdiv(n, 8192),)](x, x_amax, y, n, E5M2=(fmt == "e5m2"), B=8192, num_warps=8)
    return y


# ── weight packing (reuses the reference quantiser, then re-lays out) ───────

def pack_weight_v2(w, g, fmt):
    pw = pack_weight(w, g, fmt)                       # bit-identical quantiser
    N, K = w.shape
    q = torch.empty(N, K, device=w.device, dtype=torch.uint8)
    q[:, 0::2] = pw["codes"] & 0xF
    q[:, 1::2] = pw["codes"] >> 4
    qt = q.t().contiguous()                           # [K, N]
    codes_t = (qt[0::2] | (qt[1::2] << 4)).contiguous()   # [K/2, N]
    out = dict(codes_t=codes_t, scale_t=pw["scale"].t().contiguous().float(),
               fmt=fmt, g=g, dq=pw["dq"], N=N, K=K)
    out["zero_t"] = (pw["zero"].t().contiguous().to(torch.uint8) if pw["zero"] is not None
                     else torch.zeros(1, device=w.device, dtype=torch.uint8))
    return out


_LUT = {}


def _lut(fmt, device):
    key = (fmt, str(device))
    if key not in _LUT:
        if fmt == FMT_INT4_ASYM:     # index q - z + 16 -> value q - z  (exact in e4m3)
            t = torch.arange(32, device=device, dtype=torch.float32) - 16
            _LUT[key] = t.to(torch.float8_e4m3fn)
        elif fmt == FMT_FP4:
            _LUT[key] = torch.tensor(FP4_LEVELS + [0.0] * 17, device=device).to(torch.float8_e4m3fn)
        else:
            _LUT[key] = torch.tensor(NF4_LEVELS * 2, device=device, dtype=torch.float16)
    return _LUT[key]


# ── GEMM ────────────────────────────────────────────────────────────────────

def _configs():
    cfgs = []
    for bm, bn, ng, w, s in [(128, 128, 1, 8, 3), (128, 128, 2, 8, 3), (128, 128, 2, 8, 4),
                             (128, 128, 4, 8, 2), (128, 256, 1, 8, 3), (128, 256, 2, 8, 2),
                             (256, 128, 1, 8, 3), (256, 128, 2, 8, 2), (128, 64, 2, 4, 4),
                             (64, 128, 2, 4, 4), (64, 64, 2, 4, 5), (128, 128, 1, 4, 4)]:
        cfgs.append(triton.Config({"BM": bm, "BN": bn, "NG": ng, "GROUP_M": 8},
                                  num_warps=w, num_stages=s))
    return cfgs


@triton.autotune(configs=_configs(), key=["M", "N", "K", "FMT", "G", "A_FP16", "E5M2"])
@triton.jit
def _w4a8_v2(a_ptr, amax_ptr, codes_ptr, s_ptr, z_ptr, lut_ptr, bias_ptr, c_ptr,
             M, N, K,
             FMT: tl.constexpr, G: tl.constexpr, A_FP16: tl.constexpr, E5M2: tl.constexpr,
             HAS_BIAS: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, NG: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    gid = pid // (GROUP_M * nn)
    fm = gid * GROUP_M
    gm = min(nm - fm, GROUP_M)
    pm = fm + (pid % (GROUP_M * nn)) % gm
    pn = (pid % (GROUP_M * nn)) // gm
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, G)
    rkh = tl.arange(0, G // 2)
    mmask = rm < M
    nmask = rn < N
    fmax = 57344.0 if E5M2 else 448.0
    a_scale = tl.maximum(tl.load(amax_ptr), 1e-8) / fmax
    inv = fmax / tl.maximum(tl.load(amax_ptr), 1e-8)
    LUTN: tl.constexpr = 32
    lut = tl.load(lut_ptr + tl.arange(0, LUTN))

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, K // G, NG):
        for j in tl.static_range(NG):
            kg = kb + j
            k0 = kg * G
            a = tl.load(a_ptr + rm[:, None] * K + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
            if A_FP16:
                a = _cvt_fp8(a.to(tl.float32) * inv, E5M2)
            p = tl.load(codes_ptr + (k0 // 2 + rkh)[:, None] * N + rn[None, :],
                        mask=nmask[None, :], other=0)                       # [G/2, BN] coalesced
            q = tl.permute(tl.join((p & 0xF).to(tl.int32), (p >> 4).to(tl.int32)),
                           (0, 2, 1)).reshape(G, BN)
            if FMT == 0:
                z = tl.load(z_ptr + kg * N + rn, mask=nmask, other=0).to(tl.int32)
                q = q - z[None, :] + 16
            w = tl.gather(lut, q.reshape(G * BN), axis=0).reshape(G, BN)
            s = tl.load(s_ptr + kg * N + rn, mask=nmask, other=0.0)
            if FMT == 2:
                part = tl.dot(a.to(tl.float16), w, out_dtype=tl.float32)
            else:
                part = tl.dot(a, w, out_dtype=tl.float32)
            acc += part * s[None, :]

    acc = acc * a_scale
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=nmask, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16),
             mask=mmask[:, None] & nmask[None, :])


def w4a8_gemm(a, x_amax, pw, act_fmt, bias=None):
    """a: fp8 [M,K] (pre-cast) or fp16 [M,K] (cast fused in-kernel)."""
    M, K = a.shape
    N = pw["N"]
    c = torch.empty(M, N, device=a.device, dtype=torch.float16)
    grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)
    _w4a8_v2[grid](a, x_amax, pw["codes_t"], pw["scale_t"], pw["zero_t"], _lut(pw["fmt"], a.device),
                   bias if bias is not None else c, c, M, N, K,
                   FMT=pw["fmt"], G=pw["g"], A_FP16=(a.dtype == torch.float16),
                   E5M2=(act_fmt == "e5m2"), HAS_BIAS=bias is not None)
    return c


def w4a8_linear_v2(x, act_fmt, pw, bias=None, x_amax=None, fuse_cast=False):
    """Full layer.  x_amax given => amax was fused into the producer's epilogue."""
    if x_amax is None:
        x_amax = amax(x)
    a = x if fuse_cast else cast_fp8(x, x_amax, act_fmt)
    return w4a8_gemm(a, x_amax, pw, act_fmt, bias)
