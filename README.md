# BF16 RMSNorm hardware reference, and a pre-RTL mapping method

Hardware-style RMSNorm for a 128-wide BF16 datapath, checked against the public formula.

- Exact BF16 square, FP32 adder tree and rotated accumulators
- `D·ε` in FP32 (`0x3D51B717`), 8192×24-bit rsqrt LUT, one Newton step, RNE to BF16
- In the included runs, BF16 outputs match the public result rounded to BF16
- Against float64, relative error is on the order of 1e-3, dominated by the final rounding

Run the check: `rmsnorm_ref/` (`tb_rmsnorm.py`, results in `TB_RESULTS.md`).

The PDF is one worked pass of a pre-RTL method on a public edge model: reject expert and layer splits for single-user traffic, size the systolic array from the bandwidth roof, and state on-chip memory as a read-amplification number. Figures are calculated from the public model, not silicon measurements.

This is not an employer netlist, an FPGA bitstream, or a tapeout.
