# shared/riscv64 — RISC-V 64-bit port foundation (issue #55, second half)

Baseline **RV64GC** (the RISC-V analogue of the ARM64 port's ARMv8.0-A / Pi4
baseline): integer + M (mul/div) + C (compressed) + single/double FP.
Extension variants follow the ARM64 ISA-matrix pattern (`rv64gc` baseline,
then `+V` vector, `+Zbb`/`+Zbkb` bitmanip, `+Zfh` half-float) selected at
build time via the same `ISA=` preset idea as `shared/arm64/Makefile.defs`.

## Status

- [ ] scaffolding (this commit): dir + build presets + port plan
- [ ] Phase 1 (01-qwen3-inference): RV64GC math/SIMD kernels (RVV for the
      vector paths once the baseline is green), ported from `shared/arm64`
- [ ] Phase 2-6: baremetal / trainer / ring1 / ebpf / zero-app, mirroring arm64

## Mapping notes (arm64 -> riscv64)

| ARM64 | RISC-V |
|---|---|
| NEON `q0-q31` | RVV `v0-v31` (VL-agnostic, `vsetvli`) |
| `sdot`/`smmla` dotprod | RVV int8 `vmacc`/`vwmacc` (no dotprod; widen-multiply) |
| `prfm` prefetch | `Zicbop` `prefetch.r/w` or RVV strided preload |
| callee-saved `s1-s11` | callee-saved `s1-s11` (same convention) |
| `bl/ret`, `x30` | `jal/jalr`, `ra` |
| AArch64 flags/`subs` | `beq/bne` after `sub`/`addi` (no flags reg) |
