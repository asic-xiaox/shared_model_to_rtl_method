# RMSNorm hardware reference model

Python numeric model of the RMSNorm datapath in `../package.md` §7.  
No cycle / latency simulation — functional / rounding error only.

## Layout

| File               | Role                                         |
| ------------------ | -------------------------------------------- |
| `rmsnorm_hw.py`    | HW-faithful path + public textbook reference |
| `tb_rmsnorm.py`    | Testbench: BF16 error vs public RMSNorm      |
| `requirements.txt` | `numpy`                                      |

## What is modeled

Formula (same as package rewrite):

$$
y_j = x_j \cdot \frac{1}{\sqrt{\sum_i x_i^2 + (D\cdot\epsilon)}} \cdot (\sqrt{D}\cdot\gamma_j)
$$

with $D=5120$, $\epsilon=10^{-5}$, $D\cdot\epsilon$ = FP32 `0x3D51B717`.

Steps mirrored from the note:

1. Exact BF16 square → FP32  
2. 128-lane FP32 adder tree per beat  
3. 4-way rotated FP32 accumulators (40 beats)  
4. Merge + add $D\cdot\epsilon$  
5. rsqrt seed: 8192×24-bit significand LUT + odd/even exponent  
6. One Newton iteration in FP32  
7. $x_j \cdot y_1 \cdot (\sqrt{D}\gamma_j)$ then RNE to BF16  

Also: FTZ on FP32 subnormals. $\sqrt{D}\gamma$ table treated as exact FP32.

Not modeled: pipeline bubbles, cycle counts, back-pressure.

## Public reference

Textbook RMSNorm in float64, then RNE to BF16 for compare:

$$
y = \frac{x}{\sqrt{\mathrm{mean}(x^2)+\epsilon}}\odot\gamma
$$

Same BF16 inputs on both sides. TB reports:

1. HW BF16 vs public ref also RNE’d to BF16 (ULP / exact match)  
2. HW BF16 (upcast) vs public float64 (no output quant) — shows true numeric gap before output RNE hides it

## Run

```bash

py -3 -m pip install -r requirements.txt
py -3 tb_rmsnorm.py
py -3 gen_tb_results_md.py
```

Screenshot-friendly summary: open `TB_RESULTS.md` (tables). Raw console log can also be saved from `tb_rmsnorm.py`.

## Expected error shape

Dominant term is usually final BF16 RNE. Reduction order, LUT seed, single Newton, and FTZ add secondary error (see error table in `package.md` §7).
