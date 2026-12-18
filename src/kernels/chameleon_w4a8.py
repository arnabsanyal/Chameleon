"""
Chameleon-DiT real W4A8 kernels for sm_89 (RTX 6000 Ada); paper Appendix A.14, Table 16.

Numerics mirror the fake-quant path used for every reported FID
(chameleon_dit_quant.py):
  activations : per-tensor dynamic max-abs scale, routed format FP8 E4M3 / E5M2
                (pertensor_quant_activation)
  weights     : group-wise along K (input channels), per-layer format
                INT4_ASYM -> w = s_g * (q - z_g)          (_group_quant_int4)
                FP4_E2M1  -> w = s_g * fp4_level[q]       (_group_quant_fp4)
                NF4       -> w = a_g * nf4_level[q]       (_group_quant_nf4)

Kernel paths (format chosen per layer; activation format per (layer, bucket)):
  INT4_ASYM, FP4 : decoded integer / FP4 level is EXACT in E4M3 -> FP8 x FP8
                   tensor-core MMA per K-group, group scale applied in FP32.
  NF4            : NF4 levels are not E4M3-representable -> decode to FP16 and
                   upcast the FP8 activation to FP16 (exact) -> FP16 MMA.
"""
import torch
import triton
import triton.language as tl

FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}
TORCH_FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
FMT_INT4_ASYM, FMT_FP4, FMT_NF4 = 0, 1, 2

NF4_LEVELS = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
              -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
              0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
              0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
FP4_LEVELS = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
              0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]          # 15 levels (code 15 unused)


# ── offline packing (bit-for-bit the same quantisers as chameleon_dit_quant) ──

def _groups(w, g):
    N, K = w.shape
    assert K % g == 0, "PixArt K dims are multiples of 32"
    return w.float().reshape(N, K // g, g)


def pack_weight(w: torch.Tensor, g: int, fmt: int):
    """-> dict(codes uint8 [N, K//2] (low nibble = even k), scale fp32 [N, K//g],
               zero fp32 [N, K//g] (INT4_ASYM only), dq fp16 reference)."""
    G = _groups(w, g)
    if fmt == FMT_INT4_ASYM:
        gmin, gmax = G.amin(-1, keepdim=True), G.amax(-1, keepdim=True)
        s = (gmax - gmin).clamp(min=1e-8) / 15
        z = torch.clamp(torch.round(-gmin / s), 0, 15)
        q = torch.clamp(torch.round(G / s + z), 0, 15)
        dq = (q - z) * s
        zero = z.squeeze(-1)
    else:
        levels = torch.tensor(FP4_LEVELS if fmt == FMT_FP4 else NF4_LEVELS, device=w.device)
        amax = G.abs().amax(-1, keepdim=True).clamp(min=1e-8)
        s = amax / 6.0 if fmt == FMT_FP4 else amax
        q = torch.bucketize((G / s).contiguous(), (levels[:-1] + levels[1:]) / 2)
        dq = levels[q] * s
        zero = None
    q = q.reshape(w.shape).to(torch.uint8)
    codes = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return dict(codes=codes, scale=s.squeeze(-1).contiguous(), zero=zero,
                fmt=fmt, g=g, dq=dq.reshape(w.shape).to(torch.float16))


# ── activation quantisation: amax + single-rounding PTX cast ────────────────

@triton.jit
def _act_quant_kernel(x_ptr, y_ptr, inv_scale_ptr, n, E5M2: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32) * tl.load(inv_scale_ptr)
    if E5M2:
        x = tl.minimum(tl.maximum(x, -57344.0), 57344.0)
        y = tl.inline_asm_elementwise("cvt.rn.satfinite.e5m2x2.f32 $0, $1, $1;", "=h,f", [x],
                                      dtype=tl.int16, is_pure=True, pack=1)
    else:
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        y = tl.inline_asm_elementwise("cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;", "=h,f", [x],
                                      dtype=tl.int16, is_pure=True, pack=1)
    tl.store(y_ptr + i, (y & 0xFF).to(tl.int8), mask=m)


def act_quant(x: torch.Tensor, fmt: str):
    """Per-tensor dynamic FP8 quant. Returns (x_fp8, scale fp32[1])."""
    xc = x.contiguous()
    scale = (xc.abs().amax().float().clamp(min=1e-8) / FP8_MAX[fmt]).reshape(1)
    y = torch.empty(xc.shape, device=x.device, dtype=torch.int8)
    n = xc.numel()
    _act_quant_kernel[(triton.cdiv(n, 4096),)](xc, y, 1.0 / scale, n, E5M2=(fmt == "e5m2"), B=4096)
    return y.view(TORCH_FP8[fmt]), scale


# ── W4A8 GEMM ───────────────────────────────────────────────────────────────

def _configs():
    return [triton.Config({"BM": bm, "BN": bn, "GROUP_M": 8}, num_warps=w, num_stages=s)
            for bm, bn, w, s in [(128, 128, 8, 3), (128, 128, 4, 4), (128, 64, 4, 4),
                                 (64, 128, 4, 4), (256, 128, 8, 3), (128, 256, 8, 3),
                                 (64, 64, 4, 5)]]


@triton.autotune(configs=_configs(), key=["M", "N", "K", "FMT", "G"])
@triton.jit
def _w4a8_kernel(a_ptr, codes_ptr, s_ptr, z_ptr, lut_ptr, bias_ptr, c_ptr, a_scale_ptr,
                 M, N, K,
                 FMT: tl.constexpr, G: tl.constexpr, HAS_BIAS: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    # grouped launch order for L2 reuse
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
    KG = K // G
    if FMT != 0:
        lut = tl.load(lut_ptr + tl.arange(0, 16))               # fp8 (FP4) or fp16 (NF4) codebook

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kg in range(0, KG):
        k0 = kg * G
        a = tl.load(a_ptr + rm[:, None] * K + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
        p = tl.load(codes_ptr + rn[None, :] * (K // 2) + (k0 // 2 + rkh)[:, None],
                    mask=nmask[None, :], other=0)               # [G/2, BN] packed nibbles
        lo = (p & 0xF).to(tl.int32)
        hi = (p >> 4).to(tl.int32)
        q = tl.join(lo, hi)                                     # [G/2, BN, 2]
        q = tl.permute(q, (0, 2, 1)).reshape(G, BN)             # k = 2j + {0,1}
        s = tl.load(s_ptr + rn * KG + kg, mask=nmask, other=0.0)
        if FMT == 0:                                            # INT4_ASYM: (q - z) exact in e4m3
            z = tl.load(z_ptr + rn * KG + kg, mask=nmask, other=0.0).to(tl.int32)
            w = (q - z[None, :]).to(tl.float16).to(tl.float8e4nv)
            part = tl.dot(a, w, out_dtype=tl.float32)
        elif FMT == 1:                                          # FP4: level exact in e4m3
            w = tl.gather(lut, q.reshape(G * BN), axis=0).reshape(G, BN)
            part = tl.dot(a, w, out_dtype=tl.float32)
        else:                                                   # NF4: fp16 MMA
            w = tl.gather(lut, q.reshape(G * BN), axis=0).reshape(G, BN)
            part = tl.dot(a.to(tl.float16), w, out_dtype=tl.float32)
        acc += part * s[None, :]

    acc = acc * tl.load(a_scale_ptr)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=nmask, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16),
             mask=mmask[:, None] & nmask[None, :])



# ── v1: single-pass amax + GEMM with fused in-register FP8 cast ─────────────

@triton.jit
def _amax_kernel(x_ptr, out_ptr, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.max(tl.abs(tl.load(x_ptr + i, mask=i < n, other=0.0).to(tl.float32)), axis=0)
    tl.atomic_max(out_ptr, v)            # non-negative floats: IEEE order == int order


def amax(x):
    out = torch.zeros(1, device=x.device, dtype=torch.float32)
    n = x.numel()
    _amax_kernel[(triton.cdiv(n, 8192),)](x, out, n, B=8192)
    return out


@triton.jit
def _cvt_fp8(x, E5M2: tl.constexpr):
    """fp32 -> fp8 with ONE round-to-nearest-even (bit-matches torch's cast)."""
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


def _configs_v1():
    return [triton.Config({"BM": bm, "BN": bn, "NG": ng, "GROUP_M": 8}, num_warps=w, num_stages=s)
            for bm, bn, ng, w, s in [(128, 128, 1, 8, 3), (128, 128, 2, 8, 3), (128, 128, 4, 8, 2),
                                     (128, 64, 2, 4, 3), (64, 128, 2, 4, 3), (128, 256, 2, 8, 2),
                                     (256, 128, 2, 8, 2), (128, 128, 2, 4, 3)]]


@triton.autotune(configs=_configs_v1(), key=["M", "N", "K", "FMT", "G", "E5M2"])
@triton.jit
def _w4a8_v1_kernel(x_ptr, amax_ptr, codes_ptr, s_ptr, z_ptr, lut_ptr, bias_ptr, c_ptr,
                    M, N, K,
                    FMT: tl.constexpr, G: tl.constexpr, E5M2: tl.constexpr, HAS_BIAS: tl.constexpr,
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
    KG = K // G
    fmax = 57344.0 if E5M2 else 448.0
    a_scale = tl.maximum(tl.load(amax_ptr), 1e-8) / fmax
    inv = 1.0 / a_scale
    lut = tl.load(lut_ptr + tl.arange(0, 16))

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, KG, NG):
        for j in tl.static_range(NG):
            kg = kb + j
            k0 = kg * G
            x = tl.load(x_ptr + rm[:, None] * K + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
            a = _cvt_fp8(x.to(tl.float32) * inv, E5M2)                    # fused act quant
            p = tl.load(codes_ptr + rn[None, :] * (K // 2) + (k0 // 2 + rkh)[:, None],
                        mask=nmask[None, :], other=0)
            q = tl.permute(tl.join((p & 0xF).to(tl.int32), (p >> 4).to(tl.int32)), (0, 2, 1)).reshape(G, BN)
            w = tl.gather(lut, q.reshape(G * BN), axis=0).reshape(G, BN)
            s = tl.load(s_ptr + rn * KG + kg, mask=nmask, other=0.0)
            if FMT == 2:                                                    # NF4: fp16 MMA
                part = tl.dot(a.to(tl.float16), w, out_dtype=tl.float32)
            else:                                                           # INT4 / FP4: fp8 MMA
                part = tl.dot(a, w, out_dtype=tl.float32)
            if FMT == 0:                                                    # a.(q - z) = a.q - z * sum(a)
                z = tl.load(z_ptr + rn * KG + kg, mask=nmask, other=0.0)
                rs = tl.sum(a.to(tl.float32), axis=1)
                part = part - rs[:, None] * z[None, :]
            acc += part * s[None, :]

    acc = acc * a_scale
    if HAS_BIAS:
        acc += tl.load(bias_ptr + rn, mask=nmask, other=0.0).to(tl.float32)[None, :]
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16),
             mask=mmask[:, None] & nmask[None, :])


def _lut_v1(fmt, device):
    key = ("v1", fmt, str(device))
    if key not in _LUT_CACHE:
        if fmt == FMT_INT4_ASYM:
            _LUT_CACHE[key] = torch.arange(16, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
        elif fmt == FMT_FP4:
            _LUT_CACHE[key] = torch.tensor(FP4_LEVELS + [0.0], device=device).to(torch.float8_e4m3fn)
        else:
            _LUT_CACHE[key] = torch.tensor(NF4_LEVELS, device=device, dtype=torch.float16)
    return _LUT_CACHE[key]


def w4a8_linear_v1(x, act_fmt, pw, bias=None, x_amax=None):
    """fp16 x [M, K] -> fp16 [M, N].  x_amax: optional precomputed per-tensor amax
    (e.g. fused into the producer's epilogue); computed here in one pass otherwise."""
    M, K = x.shape
    N = pw["codes"].shape[0]
    if x_amax is None:
        x_amax = amax(x)
    c = torch.empty(M, N, device=x.device, dtype=torch.float16)
    z = pw["zero"] if pw["zero"] is not None else pw["scale"]
    grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)
    _w4a8_v1_kernel[grid](x, x_amax, pw["codes"], pw["scale"], z, _lut_v1(pw["fmt"], x.device),
                          bias if bias is not None else c, c, M, N, K,
                          FMT=pw["fmt"], G=pw["g"], E5M2=(act_fmt == "e5m2"),
                          HAS_BIAS=bias is not None)
    return c


_LUT_CACHE = {}


def _lut(fmt, device):
    key = (fmt, str(device))
    if key not in _LUT_CACHE:
        if fmt == FMT_FP4:
            _LUT_CACHE[key] = torch.tensor(FP4_LEVELS + [0.0], device=device).to(torch.float8_e4m3fn)
        elif fmt == FMT_NF4:
            _LUT_CACHE[key] = torch.tensor(NF4_LEVELS, device=device, dtype=torch.float16)
        else:
            _LUT_CACHE[key] = torch.zeros(16, device=device, dtype=torch.float16)
    return _LUT_CACHE[key]


def w4a8_linear(a_fp8, a_scale, pw, bias=None):
    """a_fp8 [M, K] (e4m3 or e5m2), packed weight pw -> fp16 [M, N]."""
    M, K = a_fp8.shape
    N = pw["codes"].shape[0]
    c = torch.empty(M, N, device=a_fp8.device, dtype=torch.float16)
    z = pw["zero"] if pw["zero"] is not None else pw["scale"]
    grid = lambda META: (triton.cdiv(M, META["BM"]) * triton.cdiv(N, META["BN"]),)
    _w4a8_kernel[grid](a_fp8, pw["codes"], pw["scale"], z, _lut(pw["fmt"], a_fp8.device),
                       bias if bias is not None else c, c, a_scale, M, N, K,
                       FMT=pw["fmt"], G=pw["g"], HAS_BIAS=bias is not None)
    return c


def fake_quant_reference(x, fmt, pw, bias=None):
    """The exact computation behind the reported FIDs (pertensor fake quant + F.linear)."""
    xf = x.float()
    scale = xf.abs().amax().clamp(min=1e-8) / FP8_MAX[fmt]
    xq = (xf / scale).clamp(-FP8_MAX[fmt], FP8_MAX[fmt]).to(TORCH_FP8[fmt]).float() * scale
    return torch.nn.functional.linear(xq.to(torch.float16), pw["dq"], bias)
