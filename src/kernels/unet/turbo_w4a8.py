"""
Real W4A8 kernels for Chameleon on SDXL-Turbo (Triton).

Turbo's quantized layers use 4-bit weights in groups of g = 32 along the flattened input dimension
(Chameleon's per-layer search picks INT4-asym for 769 of 777 layers and NF4 for the other 8) and MixDQ's
static per-tensor INT8 activations. The kernels reproduce the fake-quant model's operands bit for bit:

  a = fp16((clamp(rint(x / s_a + z_a), -128, 127) - z_a) * s_a)      MixDQ's _fake_quant_a8
  w = fp16((q - z) * s)   INT4-asym, q, z in [0, 15], fp32 s per (group, n)   Chameleon's group quantizer
  w = fp16(L[q] * s)      NF4, L the 16 NF4 levels, s = the group's absmax

Two ways to run a layer:
  decoded  act_fq() + decode_w4() + the fake-quant model's own F.linear / F.conv2d call: output
           bit-identical to the fake-quant model; weights stay 4-bit at rest (decoded per call into a
           reusable buffer)
  fused    w4a8_linear(): one kernel, activation fake-quant and weight decode in registers, FP16 tensor-core
           MMA with FP32 accumulation; same operands, different accumulation order
plus w4a8_linear_i8(), an exact-integer variant (INT8 MMA per group of 32, then the group scale).

Packed layout ("group pairs"): codes are padded to a multiple of 64 along K; byte row r = 32*b + i holds
the codes of k = 64*b + i (low nibble) and k = 64*b + 32 + i (high nibble), so one byte tile unpacks into
two contiguous 32-wide k ranges, each exactly one group, with no register shuffles.
  qw  uint8 [Kp/2, N]    sc  fp32 [Kp/32, N]    zp  uint8 [Kp/32, N] (INT4-asym)    lut fp32 [16] (NF4)
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

G = 32          # Chameleon's group size on Turbo
PAIR = 64       # packing block: two groups


# ── packing and PyTorch references ────────────────────────────────────────────

# NF4 levels exactly as Chameleon defines them (chameleon_lcm_quant.NF4_LEVELS, fp32)
NF4_LEVELS = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
              0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]


def _groups(weight, group_size):
    """Chameleon's grouping: flatten to [N, K], zero-pad K to a multiple of the group size."""
    w = weight.reshape(weight.shape[0], -1).float()
    N, K = w.shape
    pad = (group_size - K % group_size) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    return w, N, K


def _pack(q, scale, zp, N, K, fmt, lut, group_size):
    """q: codes [N, Kp32]; scale/zp: [N, Kp32/G]. Pads to a multiple of 64 and packs group pairs."""
    assert group_size == G
    Kp32 = q.shape[1]
    Kp = -(-Kp32 // PAIR) * PAIR
    if Kp != Kp32:                                     # one empty group: code 0, scale 0 -> weight 0
        q = torch.nn.functional.pad(q, (0, Kp - Kp32))
        scale = torch.nn.functional.pad(scale, (0, 1))
        if zp is not None:
            zp = torch.nn.functional.pad(zp, (0, 1))
    qt = q.t().contiguous().reshape(Kp // PAIR, PAIR, N)
    qw = (qt[:, :G] | (qt[:, G:] << 4)).reshape(Kp // 2, N).contiguous()
    sc = scale.t().contiguous().float()
    z = zp.t().contiguous().to(torch.uint8) if zp is not None else None
    return dict(fmt=fmt, qw=qw, zp=z, sc=sc, lut=lut, K=K, N=N, group_size=group_size)


def pack_int4_asym(weight: torch.Tensor, group_size: int = G):
    """Chameleon's per-group INT4-asym quantization (chameleon_lcm_quant._group_quant_int4_asym, same ops),
    returned as codes. weight: [N, K] or a conv weight [N, C, kh, kw] (flattened like Chameleon)."""
    w, N, K = _groups(weight, group_size)
    grouped = w.reshape(-1, group_size)
    g_min = grouped.amin(dim=1, keepdim=True)
    g_max = grouped.amax(dim=1, keepdim=True)
    scale = ((g_max - g_min) / 15.0).clamp(min=1e-8)
    zp = torch.clamp(torch.round(-g_min / scale), 0, 15)
    q = torch.clamp(torch.round(grouped / scale + zp), 0, 15)
    return _pack(q.reshape(N, -1).to(torch.uint8), scale.reshape(N, -1), zp.reshape(N, -1), N, K,
                 "int4_asym", None, group_size)


def pack_nf4(weight: torch.Tensor, group_size: int = G):
    """Chameleon's per-group NF4 (chameleon_lcm_quant._group_quant_nf4, same ops), as codes + fp32 absmax."""
    w, N, K = _groups(weight, group_size)
    grouped = w.reshape(-1, group_size)
    levels = torch.tensor(NF4_LEVELS, device=w.device, dtype=torch.float32)
    max_abs = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    idx = ((grouped / max_abs).unsqueeze(-1) - levels.view(1, 1, -1)).abs().argmin(dim=-1)
    return _pack(idx.reshape(N, -1).to(torch.uint8), max_abs.reshape(N, -1), None, N, K, "nf4", levels,
                 group_size)


def unpack_codes(p):
    """Codes [Kp, N] (uint8) from the group-pair layout."""
    qw = p["qw"]
    b = qw.reshape(-1, G, qw.shape[1])
    return torch.cat([b & 0xF, b >> 4], dim=1).reshape(-1, qw.shape[1])


def dequant_int4_asym(p, dtype=torch.float16):
    """Reference dequantization, [N, K]: fp16((q - z) * s) for INT4-asym, fp16(lut[q] * s) for NF4."""
    q = unpack_codes(p)
    g = torch.arange(q.shape[0], device=q.device) // p["group_size"]
    if p["fmt"] == "nf4":
        w = p["lut"][q.long()] * p["sc"][g]
    else:
        w = (q.float() - p["zp"][g].float()) * p["sc"][g]
    return w[: p["K"]].t().contiguous().to(dtype)


def fake_quant_a8(x: torch.Tensor, s_a, z_a) -> torch.Tensor:
    """MixDQ's per-tensor INT8 activation fake-quant (QuantizedConv2d/Linear._fake_quant_a8)."""
    xf = x.float()
    # divide by a 1-element CUDA tensor, as MixDQ's buffers do (a Python-float divisor makes PyTorch multiply
    # by the reciprocal, which rounds differently); pass tensors when calling inside CUDA-graph capture
    s = s_a if torch.is_tensor(s_a) else torch.as_tensor([s_a], dtype=torch.float32, device=x.device)
    z = z_a if torch.is_tensor(z_a) else torch.as_tensor([z_a], dtype=torch.float32, device=x.device)
    q = torch.clamp(torch.round(xf / s + z), -128.0, 127.0)
    return ((q - z) * s).to(x.dtype)


def exact_reference(x: torch.Tensor, p: dict, s_a: float, z_a: float, bias=None) -> torch.Tensor:
    """FP64 product of the quantized operands (no fp16 rounding): what w4a8_linear_i8 computes."""
    s = torch.as_tensor([s_a], dtype=torch.float32, device=x.device)
    qa = torch.clamp(torch.round(x.float() / s + z_a), -128, 127).double()
    a = (qa - z_a) * s.double()
    q = unpack_codes(p).double()
    g = torch.arange(q.shape[0], device=q.device) // p["group_size"]
    w = ((q - p["zp"][g].double()) * p["sc"][g].double())[: p["K"]]      # [K, N]
    y = a.reshape(-1, p["K"]) @ w
    if bias is not None:
        y = y + bias.double()
    return y.reshape(*x.shape[:-1], p["N"])


# ── Triton building blocks ────────────────────────────────────────────────────

@triton.jit
def _act_fq(x, s_a, z_a):
    q = libdevice.rint(libdevice.div_rn(x.to(tl.float32), s_a) + z_a)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0)
    return ((q - z_a) * s_a).to(tl.float16)


@triton.jit
def _codes_pair(qw_ptr, k0, offs_n, N, nmask):
    """Codes of the group pair starting at k0 (a multiple of 64): two [32, BLOCK_N] int tiles (k0.., k0+32..)."""
    r = k0 // 2 + tl.arange(0, 32)
    byte = tl.load(qw_ptr + r[:, None] * N + offs_n[None, :], mask=nmask[None, :], other=0)
    return byte & 0xF, byte >> 4


@triton.jit
def _w_pair(qw_ptr, zp_ptr, sc_ptr, lut_ptr, k0, offs_n, N, FMT: tl.constexpr):
    """Dequantized fp16 tiles [32, BLOCK_N] for k0..k0+31 (group k0/32) and k0+32..k0+63 (group k0/32 + 1)."""
    nmask = offs_n < N
    lo, hi = _codes_pair(qw_ptr, k0, offs_n, N, nmask)
    g0 = k0 // 32
    s0 = tl.load(sc_ptr + g0 * N + offs_n, mask=nmask, other=0.0)
    s1 = tl.load(sc_ptr + (g0 + 1) * N + offs_n, mask=nmask, other=0.0)
    if FMT == 1:
        v0 = tl.load(lut_ptr + lo.to(tl.int32))
        v1 = tl.load(lut_ptr + hi.to(tl.int32))
    else:
        # q - z exactly in fp32 without int->float conversions (slow on GA10x): the bits 0x4B000000 | q are
        # the float 2^23 + q, and (2^23 + q) - (2^23 + z) is exact
        z0 = tl.load(zp_ptr + g0 * N + offs_n, mask=nmask, other=0).to(tl.float32) + 8388608.0
        z1 = tl.load(zp_ptr + (g0 + 1) * N + offs_n, mask=nmask, other=0).to(tl.float32) + 8388608.0
        v0 = (lo.to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - z0[None, :]
        v1 = (hi.to(tl.int32) | 0x4B000000).to(tl.float32, bitcast=True) - z1[None, :]
    return (v0 * s0[None, :]).to(tl.float16), (v1 * s1[None, :]).to(tl.float16)


def _fmt_args(p):
    """(zp, lut, FMT) kernel arguments; unused pointers point at the scales."""
    if p["fmt"] == "nf4":
        return p["sc"], p["lut"], 1
    return p["zp"], p["sc"], 0


# ── fused W4A8 linear ─────────────────────────────────────────────────────────

def _configs():
    return [triton.Config(dict(BLOCK_M=bm, BLOCK_N=bn, PAIRS=pr), num_warps=w, num_stages=st)
            for bm, bn, w, st in [(128, 128, 8, 3), (128, 128, 4, 4), (64, 128, 4, 4), (128, 64, 4, 4),
                                  (64, 64, 4, 4), (128, 256, 8, 3), (64, 256, 8, 3), (32, 128, 4, 4),
                                  (16, 128, 4, 4), (256, 128, 8, 3), (32, 64, 4, 4), (16, 64, 4, 4)]
            for pr in (1, 2)]


def _prune(configs, named_args, **kw):
    """PAIRS=2 needs Kp to be a multiple of 128."""
    return [c for c in configs if named_args["Kp"] % (64 * c.kwargs["PAIRS"]) == 0]


# QUANT_A and FMT are in the key: the autotuner caches per key, and without them the fused kernel and its
# pre-quantized variant would share (and inherit each other's) tile choice for the same shape
@triton.autotune(configs=_configs(), key=["M", "N", "K", "QUANT_A", "FMT"],
                 prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _w4a8_linear_kernel(x_ptr, qw_ptr, zp_ptr, sc_ptr, lut_ptr, b_ptr, y_ptr, M, N, K, Kp, s_a, z_a,
                        sxm, sxk, sym, syn, HAS_BIAS: tl.constexpr, FMT: tl.constexpr, QUANT_A: tl.constexpr,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, PAIRS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mmask = offs_m[:, None] < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, Kp, 64 * PAIRS):
        for j in tl.static_range(PAIRS):
            k0 = kb + 64 * j
            k_lo = k0 + tl.arange(0, 32)
            k_hi = k_lo + 32
            m_lo = mmask & (k_lo[None, :] < K)
            m_hi = mmask & (k_hi[None, :] < K)
            x_lo = tl.load(x_ptr + offs_m[:, None] * sxm + k_lo[None, :] * sxk, mask=m_lo, other=0.0)
            x_hi = tl.load(x_ptr + offs_m[:, None] * sxm + k_hi[None, :] * sxk, mask=m_hi, other=0.0)
            if QUANT_A:
                a_lo = tl.where(m_lo, _act_fq(x_lo, s_a, z_a), 0.0)
                a_hi = tl.where(m_hi, _act_fq(x_hi, s_a, z_a), 0.0)
            else:
                a_lo = x_lo.to(tl.float16)
                a_hi = x_hi.to(tl.float16)
            w_lo, w_hi = _w_pair(qw_ptr, zp_ptr, sc_ptr, lut_ptr, k0, offs_n, N, FMT)
            acc = tl.dot(a_lo, w_lo, acc)
            acc = tl.dot(a_hi, w_hi, acc)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)[None, :]
    ym = mmask & (offs_n[None, :] < N)
    tl.store(y_ptr + offs_m[:, None] * sym + offs_n[None, :] * syn, acc.to(tl.float16), mask=ym)


def w4a8_linear(x: torch.Tensor, p: dict, s_a: float, z_a: float, bias: torch.Tensor = None,
                quant_a: bool = True):
    """y = fake_quant_a8(x) @ dequant(p)^T + bias in one fused kernel. x: [..., K] fp16.
    quant_a=False skips the activation fake-quant (W4A16)."""
    K, N = p["K"], p["N"]
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    zp, lut, fmt = _fmt_args(p)
    _w4a8_linear_kernel[grid](x2, p["qw"], zp, p["sc"], lut, bias if bias is not None else y, y,
                              M, N, K, p["qw"].shape[0] * 2, float(s_a), float(z_a),
                              x2.stride(0), x2.stride(1), y.stride(0), y.stride(1),
                              HAS_BIAS=bias is not None, FMT=fmt, QUANT_A=quant_a)
    return y.reshape(*x.shape[:-1], N)


# ── exact-integer variant: INT8 tensor cores, one MMA per group of 32 ─────────
# y = s_a * sum_g s[n,g] * sum_{k in g} (q_a - z_a)(q_w - z_w) + bias, the per-group sums exact in INT32
# (q_a in [-128, 127], q_w - z_w in [-15, 15]) with the zero-point term folded in per group. This is the exact
# product of the quantized operands; the fake-quant path rounds each operand to fp16 first, so the two differ
# by fp16 rounding. Cheap where rescaling a register accumulator per group is cheap (mma.sync on Ampere/Ada).

def _configs_i8():
    return [triton.Config(dict(BLOCK_M=bm, BLOCK_N=bn), num_warps=w, num_stages=st)
            for bm, bn, w, st in [(128, 128, 8, 3), (128, 64, 4, 4), (64, 128, 4, 4), (64, 64, 4, 4),
                                  (128, 256, 8, 3), (32, 128, 4, 4), (16, 128, 4, 4), (64, 256, 8, 3)]]


@triton.jit
def _qa_tile(x_ptr, offs_m, k, M, K, sxm, sxk, s_a, z_a, z_ai, A_CODES: tl.constexpr):
    m = (offs_m[:, None] < M) & (k[None, :] < K)
    if A_CODES:                                       # x holds precomputed int8 codes (act_codes)
        qa = tl.load(x_ptr + offs_m[:, None] * sxm + k[None, :] * sxk, mask=m, other=0)
        return tl.where(m, qa, z_ai).to(tl.int8)
    x = tl.load(x_ptr + offs_m[:, None] * sxm + k[None, :] * sxk, mask=m, other=0.0)
    qa = libdevice.rint(libdevice.div_rn(x.to(tl.float32), s_a) + z_a)
    qa = tl.minimum(tl.maximum(qa, -128.0), 127.0)
    return tl.where(m, qa, z_a).to(tl.int8)          # padded k contributes (z_a - z_a) = 0


@triton.autotune(configs=_configs_i8(), key=["M", "N", "K", "A_CODES"])
@triton.jit
def _w4a8_linear_i8_kernel(x_ptr, qw_ptr, zp_ptr, sc_ptr, b_ptr, y_ptr, M, N, K, Kp, s_a, z_a, z_ai,
                           sxm, sxk, sym, syn, HAS_BIAS: tl.constexpr, A_CODES: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, Kp, 64):
        k_lo = k0 + tl.arange(0, 32)
        qa_lo = _qa_tile(x_ptr, offs_m, k_lo, M, K, sxm, sxk, s_a, z_a, z_ai, A_CODES)
        qa_hi = _qa_tile(x_ptr, offs_m, k_lo + 32, M, K, sxm, sxk, s_a, z_a, z_ai, A_CODES)
        lo, hi = _codes_pair(qw_ptr, k0, offs_n, N, nmask)
        g0 = k0 // 32
        z0 = tl.load(zp_ptr + g0 * N + offs_n, mask=nmask, other=0).to(tl.int32)
        z1 = tl.load(zp_ptr + (g0 + 1) * N + offs_n, mask=nmask, other=0).to(tl.int32)
        s0 = tl.load(sc_ptr + g0 * N + offs_n, mask=nmask, other=0.0)
        s1 = tl.load(sc_ptr + (g0 + 1) * N + offs_n, mask=nmask, other=0.0)
        w0 = lo.to(tl.int32) - z0[None, :]
        w1 = hi.to(tl.int32) - z1[None, :]
        p0 = tl.dot(qa_lo, w0.to(tl.int8), out_dtype=tl.int32) - z_ai * tl.sum(w0, axis=0)[None, :]
        p1 = tl.dot(qa_hi, w1.to(tl.int8), out_dtype=tl.int32) - z_ai * tl.sum(w1, axis=0)[None, :]
        acc += p0.to(tl.float32) * s0[None, :] + p1.to(tl.float32) * s1[None, :]
    acc = acc * s_a
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=nmask, other=0.0).to(tl.float32)[None, :]
    ym = (offs_m[:, None] < M) & nmask[None, :]
    tl.store(y_ptr + offs_m[:, None] * sym + offs_n[None, :] * syn, acc.to(tl.float16), mask=ym)


def w4a8_linear_i8(x: torch.Tensor, p: dict, s_a: float, z_a: float, bias: torch.Tensor = None,
                   pre_quant: bool = False):
    """Exact-integer W4A8 linear (INT8 MMA). INT4-asym only; z_a must be an integer (MixDQ's are).
    pre_quant=True quantizes the activations once (act_codes) instead of in every output tile."""
    assert p["fmt"] == "int4_asym" and float(z_a).is_integer(), (p["fmt"], z_a)
    K, N = p["K"], p["N"]
    if pre_quant:
        x = act_codes(x, s_a, z_a)
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _w4a8_linear_i8_kernel[grid](x2, p["qw"], p["zp"], p["sc"], bias if bias is not None else y, y,
                                 M, N, K, p["qw"].shape[0] * 2, float(s_a), float(z_a), int(z_a),
                                 x2.stride(0), x2.stride(1), y.stride(0), y.stride(1),
                                 HAS_BIAS=bias is not None, A_CODES=pre_quant)
    return y.reshape(*x.shape[:-1], N)


# ── decode-then-GEMM path ─────────────────────────────────────────────────────
# Each call decodes the 4-bit weights into a reusable fp16 buffer in the [N, K] layout of the fake-quant
# model's weight and makes the same F.linear / F.conv2d call on the same bit-exact operands, so the output is
# bit-identical to the fake-quant path. The activation fake-quant is one fused elementwise pass.

@triton.jit
def _decode_kernel(qw_ptr, zp_ptr, sc_ptr, lut_ptr, o_ptr, N, K, FMT: tl.constexpr, BLOCK_N: tl.constexpr):
    k0 = tl.program_id(0) * 64
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    w_lo, w_hi = _w_pair(qw_ptr, zp_ptr, sc_ptr, lut_ptr, k0, offs_n, N, FMT)
    k_lo = k0 + tl.arange(0, 32)
    nm = offs_n[None, :] < N
    tl.store(o_ptr + offs_n[None, :] * K + k_lo[:, None], w_lo, mask=nm & (k_lo[:, None] < K))
    tl.store(o_ptr + offs_n[None, :] * K + (k_lo + 32)[:, None], w_hi, mask=nm & ((k_lo + 32)[:, None] < K))


def decode_w4(p: dict, out: torch.Tensor = None) -> torch.Tensor:
    """fp16 [N, K] = dequant(p), written into `out` (a reusable buffer with at least N*K elements) if given."""
    N, K = p["N"], p["K"]
    if out is None:
        out = torch.empty((N, K), device=p["qw"].device, dtype=torch.float16)
    else:
        out = out.reshape(-1)[: N * K].view(N, K)
    zp, lut, fmt = _fmt_args(p)
    _decode_kernel[(p["qw"].shape[0] * 2 // 64, triton.cdiv(N, 64))](p["qw"], zp, p["sc"], lut, out, N, K,
                                                                     FMT=fmt, BLOCK_N=64, num_warps=4)
    return out


@triton.jit
def _act_fq_kernel(x_ptr, o_ptr, n, s_a, z_a, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(o_ptr + offs, _act_fq(x, s_a, z_a), mask=offs < n)


def _match_layout(x: torch.Tensor):
    """(x, out) with out laid out exactly like x whenever x is non-overlapping and dense, which is the layout the
    fake-quant elementwise ops (x.float(), /, round, ...) give their result. The GEMM that follows then sees the
    same strides as in the fake-quant model: a permuted view such as Transformer2D's permute+reshape input makes
    F.linear take the matmul path (separate bias add) instead of addmm, and its result differs in the last bit.
    Elementwise kernels may walk the storage linearly because x and out share strides. Non-dense x falls back
    to a contiguous copy."""
    o = torch.empty_like(x)                 # preserve_format: x's exact strides iff x is non-overlapping and dense
    if o.stride() == x.stride():
        return x, o
    x = x.contiguous()
    return x, torch.empty_like(x)


def act_fq(x: torch.Tensor, s_a: float, z_a: float) -> torch.Tensor:
    """fake_quant_a8 in one Triton pass (elementwise on the storage, so any dense memory format)."""
    x, o = _match_layout(x)
    n = x.numel()
    _act_fq_kernel[(triton.cdiv(n, 4096),)](x, o, n, float(s_a), float(z_a), BLOCK=4096, num_warps=8)
    return o


@triton.jit
def _act_codes_kernel(x_ptr, o_ptr, n, s_a, z_a, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    q = libdevice.rint(libdevice.div_rn(x.to(tl.float32), s_a) + z_a)
    tl.store(o_ptr + offs, tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8), mask=offs < n)


def act_codes(x: torch.Tensor, s_a: float, z_a: float) -> torch.Tensor:
    """MixDQ's int8 activation codes clamp(rint(x / s_a + z_a), -128, 127), one pass."""
    x = x.contiguous()
    o = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    n = x.numel()
    _act_codes_kernel[(triton.cdiv(n, 4096),)](x, o, n, float(s_a), float(z_a), BLOCK=4096, num_warps=8)
    return o


def w4a8_linear_pre(x, p, s_a, z_a, bias=None):
    """Fused W4 GEMM on activations fake-quantized once up front (act_fq): same operands as w4a8_linear,
    without redoing the activation quantization in every output tile."""
    return w4a8_linear(act_fq(x, s_a, z_a), p, s_a, z_a, bias, quant_a=False)


@triton.jit
def _prep_kernel(x_ptr, a_ptr, n_act, s_a, z_a, qw_ptr, zp_ptr, sc_ptr, lut_ptr, o_ptr, N, K, n_act_blocks,
                 n_nblocks, FMT: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_N: tl.constexpr):
    """One launch for both per-layer preparations: blocks [0, n_act_blocks) fake-quantize the activation,
    the rest decode the weights (saves a kernel launch per layer)."""
    pid = tl.program_id(0)
    if pid < n_act_blocks:
        offs = pid * BLOCK_A + tl.arange(0, BLOCK_A)
        x = tl.load(x_ptr + offs, mask=offs < n_act, other=0.0)
        tl.store(a_ptr + offs, _act_fq(x, s_a, z_a), mask=offs < n_act)
    else:
        q = pid - n_act_blocks
        k0 = (q // n_nblocks) * 64
        offs_n = (q % n_nblocks) * BLOCK_N + tl.arange(0, BLOCK_N)
        w_lo, w_hi = _w_pair(qw_ptr, zp_ptr, sc_ptr, lut_ptr, k0, offs_n, N, FMT)
        k_lo = k0 + tl.arange(0, 32)
        nm = offs_n[None, :] < N
        tl.store(o_ptr + offs_n[None, :] * K + k_lo[:, None], w_lo, mask=nm & (k_lo[:, None] < K))
        tl.store(o_ptr + offs_n[None, :] * K + (k_lo + 32)[:, None], w_hi, mask=nm & ((k_lo + 32)[:, None] < K))


def prep_decode(x, p, s_a, z_a, buf=None):
    """(fake_quant_a8(x), dequant(p) as [N, K]) from one kernel launch."""
    x, a = _match_layout(x)
    N, K = p["N"], p["K"]
    w = torch.empty((N, K), device=x.device, dtype=torch.float16) if buf is None else buf.reshape(-1)[: N * K].view(N, K)
    n_act = x.numel()
    n_act_blocks = triton.cdiv(n_act, 2048)
    n_nblocks = triton.cdiv(N, 64)
    grid = (n_act_blocks + (p["qw"].shape[0] * 2 // 64) * n_nblocks,)
    zp, lut, fmt = _fmt_args(p)
    _prep_kernel[grid](x, a, n_act, float(s_a), float(z_a), p["qw"], zp, p["sc"], lut, w, N, K, n_act_blocks,
                       n_nblocks, FMT=fmt, BLOCK_A=2048, BLOCK_N=64, num_warps=4)
    return a, w


def w4a8_linear_decoded(x, p, s_a, z_a, bias=None, buf=None, quant_a=True):
    if quant_a:
        a, w = prep_decode(x, p, s_a, z_a, buf)
    else:
        a, w = x, decode_w4(p, buf)
    return torch.nn.functional.linear(a, w, bias)


def w4a8_conv2d_decoded(x, p, s_a, z_a, bias=None, kernel_size=(3, 3), stride=1, padding=1, buf=None,
                        quant_a=True):
    C = p["K"] // (kernel_size[0] * kernel_size[1])
    if quant_a:
        a, w = prep_decode(x, p, s_a, z_a, buf)
    else:
        a, w = x, decode_w4(p, buf)
    w = w.view(p["N"], C, *kernel_size)                        # contiguous, like the fake-quant weight
    if x.is_contiguous(memory_format=torch.channels_last):
        w = w.contiguous(memory_format=torch.channels_last)
    return torch.nn.functional.conv2d(a, w, bias, stride, padding)


# ── probes (bit-exactness checks of the in-kernel operand paths) ──────────────

@triton.jit
def _probe_act(x_ptr, o_ptr, n, s_a, z_a, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    tl.store(o_ptr + offs, _act_fq(x, s_a, z_a), mask=offs < n)


def probe_act(x, s_a, z_a):
    o = torch.empty_like(x)
    n = x.numel()
    _probe_act[(triton.cdiv(n, 1024),)](x.reshape(-1), o.reshape(-1), n, float(s_a), float(z_a), BLOCK=1024)
    return o


def probe_w_tile(p):
    """Dequantized [N, K] weight via the in-kernel tile path (_w_pair, shared by decode and the fused GEMM)."""
    return decode_w4(p)
