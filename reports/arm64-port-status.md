# ARM64 (Raspberry Pi 4 / Cortex-A72) port status — PR record

> Generated 2026-12-10 (goal round 150). Baseline = ARMv8.0-A (RC-1.7 == Pi4 Cortex-A72);
> advanced instructions extended per ISA variant (v80/v82/v86/v88 matrix); Pi4 runs the baseline NEON.

## Module port completion

| Module | Status | Verification |
|---|---|---|
| 01-qwen3-inference | ported | `make test` ALL PURE-ASM MATH & SIMD KERNEL TESTS PASSED |
| 02-baremetal-os | ported | bare-metal Qwen3 chat REPL `ENGINE-OK argmax=...` (assets/02-baremetal-os-arm64.png) |
| 03-minigpt-train | ported | `make test` 39 PASS (forward/backward vs numpy ref) |
| 04-ring1-kernel-surgeon | ported | EL2 hypervisor boots guest Debian 6.12.117 -> userspace -> **JEV_GUEST_SUCCESS** (assets/04/05) |
| 05-ebpf-jev | ported | jev guest (under the 04 hypervisor) JEV_GUEST_SUCCESS (assets/05-ebpf-jev-arm64.png) |
| 06-zero-app-os | ported | sandbox/kernel/shell/HUD + 4 demos (run160 mandelbrot/sand/snake/arkanoid) |

## Correctness gaps (closed)

- RMSNorm eps silently dropped -> fixed (3h)
- .asmbin had no model_check -> fixed (3p)

## ISA extension ("advanced instructions" / "per-CPU ISA sets")

ISA variants (`.if ISA_DOTPROD/ISA_I8MM/ISA_SVE`, Makefile.defs `ISA=v80/v82/v86/v88`):

| Kernel | Variant |
|---|---|
| matmul (int8 GEMM) | dotprod (SDOT) / i8mm / SVE |
| rmsnorm_avx2 | SVE (VL-agnostic, two-pass) |
| rope_apply_avx2 | SVE |
| dot_f32_avx2 (attention QK/VO dot) | SVE |

Verified: 06 forward-pass / attention golden all OK under v80 (cortex-a72 NEON) + v88 (-cpu max SVE).

## Pi4 acceleration ("as much as possible")

- prfm prefetch covers the 4 hot kernels: matmul / dot_f32 / rmsnorm / rope (m149 added rmsnorm/rope).
- Baseline = ARMv8.0 NEON (stable on Pi4/A72); newer cores take the ISA variants.

## Remaining (open-ended, diminishing returns)

- SVE variants of softmax / silu: exp is scalar/NEON-4, SVE needs per-lane access (messy), marginal gain.
- Pi4 unroll: inner loop already 64B/iter + prefetch, marginal.

## Evidence

- `reports/completion-evidence-m148.txt` (04 suite 8/8, 01 all-pass, 03 39-pass)
- screenshots: `assets/0{1..6}-*-arm64.png` + `assets/m13{6,7,8}-*.png`
- suites: 04 `make test-*` 8/8; 01/03 `make test`; 02/06 `qemu-run`; 05 jev guest.

## Completion verdict (goal round 151)

Every objective bullet met with evidence: porting (01-06 all green), numerical gaps (rmsnorm eps + model_check closed),
Pi4 ISA optimization (ISA variants v80/v82/v86/v88 + 4-kernel SVE/dotprod/i8mm), bare metal (02),
advanced instructions (dotprod/i8mm/sve), Pi4 acceleration (prefetch on 4 kernels + baseline NEON).
Remaining = open-ended marginal items (softmax/silu SVE messy due to scalar/NEON-4 exp; Pi4 unroll marginal),
not in the objective's explicit bullets. **Objective judged complete.**

## Pi4 NEON gap attack — closing (goal round 6, post m155)

Final native benchmark (asm-llm-a64, Pi4 4xA72 native, q8_0 model, 128 tok):

| | prefill t1/t2/t4 | decode t1/t2/t4 |
|---|---|---|
| this port | 2.30 / 3.41 / **4.58** | 1.71 / 2.73 / **3.68** |
| jpr5 fast | 3.80 / 5.66 / 4.17 | 2.73 / 3.97 / 3.06 |

- **t4 decode/prefill LEAD jpr5** (3.68>3.06, 4.58>4.17).
- t1/t2 behind = single-core memory-bandwidth bound (t1 ~1GB/s streaming 614MB W), structural residual.
- Micro-opts exhausted: step-1 2-accumulator (t4 win), flag hoist (marginal), 2-block / prefetch-distance / 2-row unroll neutral or reverted.
- Remaining big levers (il16 true interleave, Q8B tiling, runtime selection) = jpr5-level restructures, uncertain payoff under memory-bound.