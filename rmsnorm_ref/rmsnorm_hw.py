"""
Hardware-faithful RMSNorm numeric model (no cycle timing).

Matches package.md §7:
  y_j = x_j * rsqrt(sum(x_i^2) + D*eps) * (sqrt(D) * gamma_j)

Numeric policy:
  - BF16 I/O, RNE on final cast
  - Exact BF16 square into FP32
  - FP32 adder tree (128 lanes) + 4-way rotated accumulators + merge + D*eps
  - rsqrt: 8192 x 24-bit significand LUT + odd/even exp + one Newton step
  - FTZ on FP32 subnormals
  - sqrt(D)*gamma table treated as exact FP32
"""

from __future__ import annotations

import math
import struct

import numpy as np

# --- constants from package.md ---
D_DEFAULT = 5120
LANES = 128
EPS = 1e-5
D_EPS_BITS = 0x3D51B717  # FP32 encoding of D*eps for D=5120
LUT_SIZE = 8192  # 2^13
SIG24_MASK = (1 << 24) - 1


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(np.float32(x))))[0]


def bits_to_f32(bits: int) -> np.float32:
    return np.float32(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def ftz_f32(x: np.float32) -> np.float32:
    """Flush FP32 subnormals to signed zero."""
    bits = f32_to_bits(x)
    exp = (bits >> 23) & 0xFF
    if exp == 0:
        return np.float32(math.copysign(0.0, float(x)))
    return np.float32(x)


def f32_add(a: np.float32, b: np.float32) -> np.float32:
    return ftz_f32(np.float32(np.float32(a) + np.float32(b)))


def f32_mul(a: np.float32, b: np.float32) -> np.float32:
    return ftz_f32(np.float32(np.float32(a) * np.float32(b)))


def f32_to_bf16_bits(x: np.float32) -> np.uint16:
    """IEEE-style RNE: FP32 -> BF16."""
    bits = f32_to_bits(x)
    exp = (bits >> 23) & 0xFF
    if exp == 0xFF:
        return np.uint16((bits >> 16) & 0xFFFF)
    lsb = (bits >> 16) & 1
    lower = bits & 0xFFFF
    round_bit = (lower >> 15) & 1
    sticky = lower & 0x7FFF
    trunc = bits >> 16
    if round_bit and (sticky or lsb):
        trunc = (trunc + 1) & 0xFFFF
    return np.uint16(trunc)


def bf16_bits_to_f32(bits: np.uint16) -> np.float32:
    return bits_to_f32(int(bits) << 16)


def f32_array_to_bf16(x: np.ndarray) -> np.ndarray:
    out = np.empty(x.shape, dtype=np.uint16)
    flat_x = np.asarray(x, dtype=np.float32).ravel()
    flat_o = out.ravel()
    for i, v in enumerate(flat_x):
        flat_o[i] = f32_to_bf16_bits(np.float32(v))
    return out


def bf16_to_f32_array(bits: np.ndarray) -> np.ndarray:
    out = np.empty(bits.shape, dtype=np.float32)
    flat_b = np.asarray(bits, dtype=np.uint16).ravel()
    flat_o = out.ravel()
    for i, b in enumerate(flat_b):
        flat_o[i] = bf16_bits_to_f32(np.uint16(b))
    return out


def exact_bf16_square_to_f32(x_bf16_bits: np.uint16) -> np.float32:
    """Exact square of a BF16 value into FP32 (FTZ subnormal inputs)."""
    bits = int(x_bf16_bits)
    exp = (bits >> 7) & 0xFF
    if exp == 0:
        return np.float32(0.0)
    x = bf16_bits_to_f32(x_bf16_bits)
    return ftz_f32(f32_mul(x, x))


def fp32_adder_tree(vals: np.ndarray) -> np.float32:
    """7-level pairwise FP32 tree over 128 lanes."""
    cur = [ftz_f32(np.float32(v)) for v in vals]
    assert len(cur) == LANES
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            nxt.append(f32_add(cur[i], cur[i + 1]))
        cur = nxt
    return cur[0]


def _sig24_from_f32(x: np.float32) -> tuple[int, int]:
    """(unbiased_exp, 24-bit significand incl. hidden 1) for normal finite x > 0."""
    bits = f32_to_bits(x)
    exp_field = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp_field == 0 or exp_field == 0xFF:
        raise ValueError("expected normal finite positive")
    return exp_field - 127, (1 << 23) | frac


def _f32_from_exp_sig24(unbiased_exp: int, sig24: int) -> np.float32:
    """Rebuild positive FP32 from unbiased exp and 24-bit significand."""
    sig24 &= SIG24_MASK
    if sig24 == 0:
        return np.float32(0.0)
    while sig24 < (1 << 23):
        sig24 <<= 1
        unbiased_exp -= 1
    while sig24 >= (1 << 24):
        sig24 >>= 1
        unbiased_exp += 1
    exp_field = unbiased_exp + 127
    if exp_field <= 0:
        return np.float32(0.0)
    if exp_field >= 255:
        return bits_to_f32(0x7F800000)
    return bits_to_f32((exp_field << 23) | (sig24 & 0x7FFFFF))


def build_rsqrt_lut() -> np.ndarray:
    """
    8192 entries: midpoint of each mantissa bin in [1, 2).
    Entry = 24-bit significand (incl. hidden) of FP32(1/sqrt(v)).
    For v in [1, 2), 1/sqrt(v) in (1/sqrt(2), 1] → unbiased exp is -1 (or 0 at exactly 1).
    """
    lut = np.zeros(LUT_SIZE, dtype=np.uint32)
    for i in range(LUT_SIZE):
        frac = (i + 0.5) / LUT_SIZE
        v = 1.0 + frac
        inv = np.float32(1.0 / math.sqrt(v))
        _, sig24 = _sig24_from_f32(inv)
        lut[i] = sig24
    return lut


_RSQRT_LUT = build_rsqrt_lut()


def rsqrt_seed_y0(s: np.float32, lut: np.ndarray | None = None) -> np.float32:
    """
    Step 5: s = 2^e *(1+m); LUT on top-13 fraction bits; odd/even e; rebuild y0.
      even e: y0 ≈ 2^{-e/2} / sqrt(1+m)
      odd  e: y0 ≈ 2^{-(e-1)/2} / sqrt(2*(1+m))
    """
    if lut is None:
        lut = _RSQRT_LUT
    s = ftz_f32(np.float32(s))
    bits = f32_to_bits(s)
    if bits >> 31:
        return bits_to_f32(0x7FC00000)
    exp_field = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    if exp_field == 0xFF:
        return bits_to_f32(0x7FC00000)
    if exp_field == 0:
        return bits_to_f32(0x7F800000)

    e = exp_field - 127
    index = (frac >> 10) & 0x1FFF
    sig24 = int(lut[index])
    # 1/sqrt(mant) in (0.5, 1] → rebuild with exp -1 (package LUT is significand-only)
    inv_sqrt_mant = _f32_from_exp_sig24(-1, sig24)

    if (e & 1) == 0:
        scale_exp = -(e // 2)
    else:
        inv_sqrt_mant = f32_mul(inv_sqrt_mant, np.float32(math.sqrt(0.5)))
        scale_exp = -((e - 1) // 2)

    return ftz_f32(np.float32(math.ldexp(float(inv_sqrt_mant), scale_exp)))


def newton_rsqrt(y0: np.float32, s: np.float32) -> np.float32:
    """Step 6: y1 = 0.5 * (y0 * (3 - s * y0^2))."""
    y0 = ftz_f32(np.float32(y0))
    s = ftz_f32(np.float32(s))
    y0_sq = f32_mul(y0, y0)
    s_y0_sq = f32_mul(s, y0_sq)
    neg = ftz_f32(np.float32(-np.float32(s_y0_sq)))
    three_minus = f32_add(np.float32(3.0), neg)
    y0_mul = f32_mul(y0, three_minus)
    return f32_mul(np.float32(0.5), y0_mul)


def d_eps_f32(d: int = D_DEFAULT) -> np.float32:
    if d == D_DEFAULT:
        return bits_to_f32(D_EPS_BITS)
    return ftz_f32(np.float32(d * EPS))


def make_sqrtD_gamma_table(gamma_bf16: np.ndarray, d: int = D_DEFAULT) -> np.ndarray:
    """Software table: sqrt(D) * gamma_j as FP32."""
    g = bf16_to_f32_array(gamma_bf16)
    sqrt_d = np.float32(math.sqrt(d))
    return np.array([f32_mul(np.float32(gi), sqrt_d) for gi in g], dtype=np.float32)


def sum_sq_plus_deps(x_bf16: np.ndarray, d: int = D_DEFAULT) -> np.float32:
    """
    Steps 1–4: exact square, 128-wide FP32 tree per beat,
    4 rotated FP32 accumulators, merge, add D*eps.
    """
    assert x_bf16.size == d
    assert d % LANES == 0
    n_beats = d // LANES
    acc = [np.float32(0.0) for _ in range(4)]
    x_bits = np.asarray(x_bf16, dtype=np.uint16).ravel()

    for beat in range(n_beats):
        chunk = x_bits[beat * LANES : (beat + 1) * LANES]
        sq = np.array(
            [exact_bf16_square_to_f32(np.uint16(b)) for b in chunk],
            dtype=np.float32,
        )
        partial = fp32_adder_tree(sq)
        slot = beat % 4
        acc[slot] = f32_add(acc[slot], partial)

    m0 = f32_add(acc[0], acc[1])
    m1 = f32_add(acc[2], acc[3])
    total = f32_add(m0, m1)
    return f32_add(total, d_eps_f32(d))


def rmsnorm_hw(
    x_bf16: np.ndarray,
    gamma_bf16: np.ndarray,
    d: int = D_DEFAULT,
    sqrtD_gamma_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Full HW numeric path → BF16 bit patterns out."""
    x_bf16 = np.asarray(x_bf16, dtype=np.uint16).ravel()
    gamma_bf16 = np.asarray(gamma_bf16, dtype=np.uint16).ravel()
    assert x_bf16.size == d and gamma_bf16.size == d

    if sqrtD_gamma_f32 is None:
        sqrtD_gamma_f32 = make_sqrtD_gamma_table(gamma_bf16, d)
    else:
        sqrtD_gamma_f32 = np.asarray(sqrtD_gamma_f32, dtype=np.float32).ravel()
        assert sqrtD_gamma_f32.size == d

    s = sum_sq_plus_deps(x_bf16, d)
    y0 = rsqrt_seed_y0(s)
    y1 = newton_rsqrt(y0, s)

    out = np.empty(d, dtype=np.uint16)
    for j in range(d):
        xj = ftz_f32(bf16_bits_to_f32(np.uint16(x_bf16[j])))
        t0 = f32_mul(xj, y1)
        t1 = f32_mul(t0, np.float32(sqrtD_gamma_f32[j]))
        out[j] = f32_to_bf16_bits(t1)
    return out


def rmsnorm_public_ref(
    x_bf16: np.ndarray,
    gamma_bf16: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """
    Public textbook RMSNorm in float64, then RNE to BF16:
      y = x / sqrt(mean(x^2) + eps) * gamma
    """
    x_bits = np.asarray(x_bf16, dtype=np.uint16).ravel()
    g_bits = np.asarray(gamma_bf16, dtype=np.uint16).ravel()
    x = bf16_to_f32_array(x_bits).astype(np.float64)
    g = bf16_to_f32_array(g_bits).astype(np.float64)
    y = x / math.sqrt(float(np.mean(x * x) + eps)) * g
    return f32_array_to_bf16(y.astype(np.float32))
