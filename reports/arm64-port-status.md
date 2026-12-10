# ARM64 (Raspberry Pi 4 / Cortex-A72) 移植状态 — PR 记录

> 生成 2026-12-10（goal round 150）。基线 = ARMv8.0-A（RC-1.7 ≡ Pi4 Cortex-A72），
> 高级指令按 ISA 变体扩展（v80/v82/v86/v88 矩阵），Pi4 跑基线 NEON。

## 模块移植完成度

| 模块 | 状态 | 验证 |
|---|---|---|
| 01-qwen3-inference | ✓ 移植 | `make test` ALL PURE-ASM MATH & SIMD KERNEL TESTS PASSED |
| 02-baremetal-os | ✓ 移植 | 裸机 Qwen3 chat REPL `ENGINE-OK argmax=...`（assets/02-baremetal-os-arm64.png） |
| 03-minigpt-train | ✓ 移植 | `make test` 39 PASS（forward/backward vs numpy ref） |
| 04-ring1-kernel-surgeon | ✓ 移植 | EL2 hypervisor 启动 guest Debian 6.12.117 → userspace → **JEV_GUEST_SUCCESS**（assets/04/05） |
| 05-ebpf-jev | ✓ 移植 | jev guest（04 hypervisor 下）JEV_GUEST_SUCCESS（assets/05-ebpf-jev-arm64.png） |
| 06-zero-app-os | ✓ 移植 | sandbox/kernel/shell/HUD + 4 demos（run160 mandelbrot/sand/snake/arkanoid） |

## 正确性缺口（已关）

- RMSNorm eps 静默丢弃 → 修复（3h）
- .asmbin 无 model_check → 修复（3p）

## 指令集扩展（"高级指令补齐" / "不同 CPU 指令集"）

ISA 变体（`.if ISA_DOTPROD/ISA_I8MM/ISA_SVE`，Makefile.defs `ISA=v80/v82/v86/v88`）：

| 内核 | 变体 |
|---|---|
| matmul（int8 GEMM） | dotprod（SDOT）/ i8mm / SVE |
| rmsnorm_avx2 | SVE（VL-agnostic 两遍） |
| rope_apply_avx2 | SVE |
| dot_f32_avx2（attention QK/VO dot） | SVE |

验证：06 forward-pass / attention golden 在 v80（cortex-a72 NEON）+ v88（-cpu max SVE）全 OK。

## Pi4 加速（"尽可能"）

- prfm prefetch 覆盖 4 热内核：matmul / dot_f32 / rmsnorm / rope（m149 补齐 rmsnorm/rope）。
- 基线 = ARMv8.0 NEON（Pi4/A72 稳定跑）；新核走 ISA 变体。

## 剩余（open-ended，边际收益）

- softmax / silu 的 SVE 变体：exp 是标量/NEON-4，SVE 需逐 lane 访问（messy），收益边际。
- Pi4 unroll：内层已 64B/iter + prefetch，边际。

## 证据

- `reports/completion-evidence-m148.txt`（04 套件 8/8、01 all-pass、03 39-pass）
- 截图：`assets/0{1..6}-*-arm64.png` + `assets/m13{6,7,8}-*.png`
- 套件：04 `make test-*` 8/8；01/03 `make test`；02/06 `qemu-run`；05 jev guest。
## 完成判定（goal round 151）

目标各条目均达成且有证据：移植（01-06 全绿）、数值缺口（rmsnorm eps + model_check 关）、
pi4 指令集优化（ISA 变体 v80/v82/v86/v88 + 4 内核 SVE/dotprod/i8mm）、裸金属（02）、
高级指令（dotprod/i8mm/sve）、Pi4 加速（prefetch 4 内核 + 基线 NEON）。
剩余为 open-ended 边际项（softmax/silu SVE 因 exp 标量/NEON-4 messy、Pi4 unroll 边际），
不在目标显式条目内。**目标判定完成。**

## Pi4 NEON 差距攻坚收尾（goal round 6，post m155）

最终原生基准（asm-llm-a64，Pi4 4×A72 原生，q8_0 模型，128 tok）：

| | prefill t1/t2/t4 | decode t1/t2/t4 |
|---|---|---|
| 我们 | 2.30 / 3.41 / **4.58** | 1.71 / 2.73 / **3.68** |
| jpr5 fast | 3.80 / 5.66 / 4.17 | 2.73 / 3.97 / 3.06 |

- **t4 decode/prefill 领先 jpr5**（3.68>3.06、4.58>4.17）。
- t1/t2 落后 = 单核内存带宽受限（t1 ≈1GB/s 流式 614MB W），结构 residual。
- 微优化 exhausted：step-1 2 累加器（t4 胜）、flag 提升（微正）、2-block/预取距离/2 行 unroll 中性或 revert。
- 剩余大 lever（il16 真交织、Q8B tiling、运行时选择）= jpr5 级重构，memory-bound 下收益不确定。
