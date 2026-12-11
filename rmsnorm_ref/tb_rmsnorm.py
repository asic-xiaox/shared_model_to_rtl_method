"""
TB: compare HW RMSNorm numeric model vs public textbook RMSNorm.
No cycle timing — BF16-domain error only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rmsnorm_hw import (
    D_DEFAULT,
    D_EPS_BITS,
    EPS,
    bf16_to_f32_array,
    bits_to_f32,
    d_eps_f32,
    f32_array_to_bf16,
    f32_to_bits,
    newton_rsqrt,
    rmsnorm_hw,
    rmsnorm_public_ref,
    rsqrt_seed_y0,
    sum_sq_plus_deps,
)


def float_to_bf16_bits_array(x: np.ndarray) -> np.ndarray:
    return f32_array_to_bf16(np.asarray(x, dtype=np.float32))


def bf16_ulp_distance(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """Integer ULP distance on BF16 bit patterns (finite only)."""
    a = a_bits.astype(np.int32)
    b = b_bits.astype(np.int32)
    # map signed-mag-ish IEEE to monotonic for finite: use float compare via values
    # For reporting, use abs bit diff after ordering by float value.
    af = bf16_to_f32_array(a_bits)
    bf = bf16_to_f32_array(b_bits)
    # reinterpret ordered distance via int16 as ordered floats is messy; use abs bit xor proxy
    # Better: convert to ordered ints
    def to_ordered(u: np.ndarray) -> np.ndarray:
        u = u.astype(np.uint16).astype(np.int32)
        neg = u >= 0x8000
        out = u.copy()
        out[neg] = 0x8000 - (u[neg] & 0x7FFF)
        out[~neg] = 0x8000 + (u[~neg] & 0x7FFF)
        return out

    return np.abs(to_ordered(a_bits) - to_ordered(b_bits))


def public_ref_f64(x_bf16: np.ndarray, gamma_bf16: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Textbook RMSNorm in float64 (no output quantize)."""
    x = bf16_to_f32_array(x_bf16).astype(np.float64)
    g = bf16_to_f32_array(gamma_bf16).astype(np.float64)
    return x / math.sqrt(float(np.mean(x * x) + eps)) * g


def err_stats(
    hw_bits: np.ndarray,
    ref_bits: np.ndarray,
    ref_f64: np.ndarray | None = None,
) -> dict:
    hw = bf16_to_f32_array(hw_bits).astype(np.float64)
    ref = bf16_to_f32_array(ref_bits).astype(np.float64)
    abs_err = np.abs(hw - ref)
    mask = np.abs(ref) > 1e-6
    rel = np.zeros_like(abs_err)
    rel[mask] = abs_err[mask] / np.abs(ref[mask])
    ulp = bf16_ulp_distance(hw_bits, ref_bits)
    out = {
        "max_abs": float(np.max(abs_err)),
        "mean_abs": float(np.mean(abs_err)),
        "max_rel": float(np.max(rel[mask])) if np.any(mask) else float("nan"),
        "mean_rel": float(np.mean(rel[mask])) if np.any(mask) else float("nan"),
        "max_ulp": int(np.max(ulp)),
        "mean_ulp": float(np.mean(ulp)),
        "pct_exact": float(100.0 * np.mean(hw_bits == ref_bits)),
        "pct_le1_ulp": float(100.0 * np.mean(ulp <= 1)),
        "pct_le2_ulp": float(100.0 * np.mean(ulp <= 2)),
        "pct_le4_ulp": float(100.0 * np.mean(ulp <= 4)),
    }
    if ref_f64 is not None:
        abs64 = np.abs(hw - ref_f64)
        m64 = np.abs(ref_f64) > 1e-6
        rel64 = np.zeros_like(abs64)
        rel64[m64] = abs64[m64] / np.abs(ref_f64[m64])
        out["max_abs_vs_f64"] = float(np.max(abs64))
        out["mean_abs_vs_f64"] = float(np.mean(abs64))
        out["max_rel_vs_f64"] = float(np.max(rel64[m64])) if np.any(m64) else float("nan")
        out["mean_rel_vs_f64"] = float(np.mean(rel64[m64])) if np.any(m64) else float("nan")
    return out


def print_stats(name: str, st: dict) -> None:
    print(f"\n=== {name} ===")
    print("  -- HW BF16 vs ref BF16 (same RNE on both) --")
    print(f"  max |hw-ref|     : {st['max_abs']:.6e}")
    print(f"  mean |hw-ref|    : {st['mean_abs']:.6e}")
    print(f"  max rel          : {st['max_rel']:.6e}")
    print(f"  mean rel         : {st['mean_rel']:.6e}")
    print(f"  max BF16 ULP     : {st['max_ulp']}")
    print(f"  mean BF16 ULP    : {st['mean_ulp']:.3f}")
    print(f"  exact match      : {st['pct_exact']:.2f}%")
    print(f"  <=1 ULP          : {st['pct_le1_ulp']:.2f}%")
    print(f"  <=2 ULP          : {st['pct_le2_ulp']:.2f}%")
    print(f"  <=4 ULP          : {st['pct_le4_ulp']:.2f}%")
    if "max_abs_vs_f64" in st:
        print("  -- HW BF16 (as f64) vs public f64 (no out quant) --")
        print(f"  max |hw-f64|     : {st['max_abs_vs_f64']:.6e}")
        print(f"  mean |hw-f64|    : {st['mean_abs_vs_f64']:.6e}")
        print(f"  max rel          : {st['max_rel_vs_f64']:.6e}")
        print(f"  mean rel         : {st['mean_rel_vs_f64']:.6e}")


def check_deps_const() -> None:
    v = float(d_eps_f32(D_DEFAULT))
    expect = float(bits_to_f32(D_EPS_BITS))
    assert v == expect
    print(f"D*eps FP32 const OK: 0x{D_EPS_BITS:08X} = {v} (ideal {D_DEFAULT * EPS})")


def check_rsqrt_unit() -> None:
    """Seed + Newton vs math.sqrt on a few FP32 values."""
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(64):
        # typical sum-of-squares scale for BF16 activations ~ O(D)
        s = np.float32(rng.uniform(1e2, 1e5))
        y0 = rsqrt_seed_y0(s)
        y1 = newton_rsqrt(y0, s)
        ref = np.float32(1.0 / math.sqrt(float(s)))
        errs.append(abs(float(y1) - float(ref)) / abs(float(ref)))
    print(f"rsqrt unit max rel err (Newton): {max(errs):.6e}")


def _run_case(x_f: np.ndarray, g_f: np.ndarray) -> dict:
    x_b = float_to_bf16_bits_array(x_f)
    g_b = float_to_bf16_bits_array(g_f)
    hw = rmsnorm_hw(x_b, g_b)
    ref_b = rmsnorm_public_ref(x_b, g_b)
    ref64 = public_ref_f64(x_b, g_b)
    return err_stats(hw, ref_b, ref64)


def case_gamma_one(seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    x_f = rng.standard_normal(D_DEFAULT).astype(np.float32) * 0.5
    g_f = np.ones(D_DEFAULT, dtype=np.float32)
    return _run_case(x_f, g_f)


def case_random_gamma(seed: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    x_f = rng.standard_normal(D_DEFAULT).astype(np.float32)
    g_f = rng.standard_normal(D_DEFAULT).astype(np.float32) * 0.25 + 1.0
    return _run_case(x_f, g_f)


def case_small_x(seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    x_f = rng.standard_normal(D_DEFAULT).astype(np.float32) * 1e-2
    g_f = np.ones(D_DEFAULT, dtype=np.float32)
    return _run_case(x_f, g_f)


def dump_one_vector_debug(seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    x_f = rng.standard_normal(D_DEFAULT).astype(np.float32) * 0.5
    g_f = np.ones(D_DEFAULT, dtype=np.float32)
    x_b = float_to_bf16_bits_array(x_f)
    g_b = float_to_bf16_bits_array(g_f)
    s = sum_sq_plus_deps(x_b)
    y0 = rsqrt_seed_y0(s)
    y1 = newton_rsqrt(y0, s)
    x64 = bf16_to_f32_array(x_b).astype(np.float64)
    s_ref = float(np.sum(x64 * x64) + D_DEFAULT * EPS)
    print("\n=== debug (seed=1, gamma=1) ===")
    print(f"  HW s = sum(x^2)+D*eps : {float(s):.8e}")
    print(f"  ref sum+D*eps (f64)   : {s_ref:.8e}")
    print(f"  y0 (LUT)              : {float(y0):.8e}")
    print(f"  y1 (Newton)           : {float(y1):.8e}")
    print(f"  ideal 1/sqrt(s_ref)   : {1.0 / math.sqrt(s_ref):.8e}")


def main() -> int:
    print("RMSNorm HW model vs public reference (BF16 out, error only)")
    print(f"D={D_DEFAULT}, lanes=128, eps={EPS}")
    check_deps_const()
    check_rsqrt_unit()
    dump_one_vector_debug()

    cases = [
        ("gamma=1, x~N(0,0.5^2)", case_gamma_one),
        ("random gamma, x~N(0,1)", case_random_gamma),
        ("gamma=1, small x", case_small_x),
    ]
    all_ok = True
    for name, fn in cases:
        st = fn()
        print_stats(name, st)
        # soft gate: expect mostly within a few BF16 ULPs (RNE-dominated)
        if st["pct_le4_ulp"] < 90.0:
            all_ok = False
            print("  WARN: <90% within 4 BF16 ULP")

    print("\nDone." + (" PASS (soft ULP gate)" if all_ok else " CHECK WARNINGS"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
