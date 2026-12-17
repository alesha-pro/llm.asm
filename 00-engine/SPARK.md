# DGX Spark (GB10, aarch64 host)

Linux on **aarch64** (Grace), GPU **NVIDIA GB10** (compute capability 12.1). The engine ELF is still **x86-64** static NASM output; on Spark it is **built with a cross linker** and **run under [box64](https://box64.com/)**.

`gpu_init` tries compute class **0xCDC0** (GB10 / SM121) and falls back to **0xCEC0** (GB20x / SM120). On this GX10, driver 580.95.05 returned **NV_ERR_NOT_SUPPORTED (0x56)** for 0xCDC0 and accepted 0xCEC0. `test_hello` prints **Compute(0xCEC0 / SM120)** and `0xCDC0 rmStatus=0x56`. `nvidia-smi` still reports **NVIDIA GB10**. Desktop RTX 50xx uses 0xCEC0 directly. The SASS pack is `-DSASS_SM120` in both cases.

## Quick test

```bash
chmod +x scripts/spark-test.sh
scripts/spark-test.sh cpu          # no GPU
scripts/spark-test.sh gpu-smoke    # hello, test_model, long-prefill, greedy stability
scripts/spark-test.sh gpu-full     # parity, sampling, chat (see flakes below)
```

Environment: `scripts/spark-test-env.sh` (PATH, `LD`, x86 `objcopy`, `PYTHON=/usr/bin/python3`, `BOX_QWEN35` wrapper).

Build line:

```bash
source scripts/spark-test-env.sh
make -C 00-engine/kernels/sm86/qwen35-moe SASS_DEFINES=-DSASS_SM120 LD="$LD" all
make -C 00-engine/kernels/sm86/dense SASS_DEFINES=-DSASS_SM120 SSE2=1 LD="$LD" BOX64="$BOX64" test-hello
```

`test_hello` prints the class RM actually allocated. On this GX10 that is **Compute(0xCEC0 / SM120)** plus `0xCDC0 rmStatus=0x56`.

## Tooling assumptions

| Tool | Spark setup |
|------|-------------|
| `nasm` | `/home/sysuser/tools/bin` (x86-64 ELF) |
| `ld` | `/home/sysuser/tools/xld/usr/bin/x86_64-linux-gnu-ld` |
| `objcopy` | `x86_64-linux-gnu-objcopy` + `LD_LIBRARY_PATH` for `libbfd` |
| Python + NumPy | `/usr/bin/python3` (3.12); Homebrew 3.14 often has no NumPy |
| GPU exec | `/tmp/src/box64/build/box64` + `build/qwen35` |

Makefiles honor `PYTHON=`, `OBJCOPY=`, `LD=`, `BOX64=`, and pick **`nvdisasm -b SM120`** for `verify` when `SASS_DEFINES` contains `SASS_SM120`.

## What CI does vs Spark

GitHub **ubuntu-latest** runs qwen35 **CPU** tests (`test-emu`, `test-decode-checks`, `test-pdl`, `test-prefill-ref`) on native x86_64. It does **not** run GPU `test_parity` / `test_sampling` / `test_chat`, and does not use `TARGET=nvidia-gb20x` in the main engine job.

Spark is the right place for **GB10 + box64 + real driver** smoke. A self-hosted runner on the box should call `scripts/spark-test.sh` (tier `gpu-smoke` on PRs; `gpu-full` when greedy stability is green).

Suggested upstream addition (x86 CI only): `make -C 00-engine TARGET=nvidia-gb20x verify-static` plus qwen35 `verify` / `test-wy-tail` with `SASS_DEFINES=-DSASS_SM120`.

## GPU exclusivity (read first)

`nvidia-smi --query-compute-apps` on gx10 often shows **Ollama** (`llama-server`, tens of GiB) and **Whisper** on the **only** GB10. Shared VRAM produces **run-to-run greedy drift** that looks like an engine bug.

Before `gpu-smoke` / `gpu-full`:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
# stop unrelated jobs (with operator consent) or test on an idle machine
scripts/spark-gpu-check.sh   # exits 1 if ollama/whisper/large compute PIDs present
```

Override only for debugging: `SPARK_SKIP_GPU_CHECK=1 scripts/spark-test.sh gpu-smoke`.

## GPU test diagnosis (spark-gb10)

Greedy decode (`--temp` default 0) must be **bit-identical** across consecutive processes.

**Root cause (dig 2026-12-17):** Prefill `--dump-logits` is bit-identical across runs; full **re-prefill** of `prompt+token0` always argmaxes `8340`. **Online decode** after the same prefix was nondeterministic (token 2 often ≠ `8340`). **35B** short decode stayed stable. Bisect pointed at **`k_delta128_dec`** (D2 single-token DeltaNet): `-DNO_D2_DELTA_DEC` (use `k_delta128_fast`) cut token-2 gold mismatches from ~7/20 to ~1/20. Aligning `k_delta128_dec` with `k_delta128_fast`'s SM120 load/store schedule (`CCTL.IVALL`, phased A/dt then k/q loads, deferred state `STG`, `CTRL_RD` on out store) brought token-2 gold to **0/20** and 0.8B thinking golden to **10/10**.

**Late flake (token 8 `2014` vs `27382`):** re-prefill of `INPUT+DENSE[:8]` is stable at `2014≈26.86` vs `27382≈26.53` when the GPU is exclusive. Online flipped that near-tie until producer buffers were read L2-only. Contaminated runs (remote Ollama `llama-server` on the same GB10) inflate flake badly — always `spark-gpu-check.sh` / unload models first.

**Fix (GB10 decode L1):** In `k_delta128_dec` and `k_conv4_l2_dec`, load cross-step / cross-QMD buffers with `S_LDG_E*_STRONG_GPU` (L2, not L1): state, q/k/v/alpha/beta, x, hist. Keep weight taps as ordinary `S_LDG_E*`. Also always `INV_ALL` on decode submit (GLOBAL_DATA-only was worse). Exclusive-GPU gate: **0/60 × 3** + `gpu-smoke` PASS. `-DNO_D8_PDL` / PDL-whitelisting `k_delta128_dec` did not help; keep stock PDL.

Earlier exclusive-GPU-only runs still showed ~100% flake before this kernel fix. Flakes also implicate:

- **`test_sampling`**: seeded sampling replays logits; nondeterministic logits break `--seed 42` reproducibility.
- **`test_parity`** (0.8B **dense** leg): wrong or repeated tokens vs pinned goldens.
- **`test_chat`**: replay compares token IDs after `/clear`; any greedy drift fails the assertion.

**35B MoE** pinned parity has passed when logits were stable; treat **`tests/spark_greedy_stability.py`** as the gate before trusting `gpu-full`.

Root cause class matches [PORTING_SM120.md](PORTING_SM120.md) sections 3.4–3.7 (barrier scoreboards, L1 invalidate between dependent work). Further kernel fixes belong in the SM120 pack, not in the test harness.

**`test-pdl`**: loads an x86-64 `libpdl_test.so` with host `ctypes`; skip on aarch64 unless the bake test is run under an x86 Python/box64 combo.

## Models

Default paths in `spark-test-env.sh`:

- `MODEL_08`: `Qwen3.5-0.8B-Q8_0.gguf`
- `MODEL_35`: `Qwen3.5-35B-A3B-Q4_K_M.gguf`

Override with env vars. Do not stop unrelated GPU services (e.g. Ollama) from automation without operator consent.

`Qwen3.5-0.8B-Q4_K_M` is not a default path. On this GX10 it was an unsloth GGUF, checked separately from the pinned Q8_0 parity IDs.

## Measured on one GX10 (2026-12-17)

Host: aarch64, `nvidia-smi` reports NVIDIA GB10, compute capability 12.1. `rm_alloc(0xCDC0)` failed and the engine ran on `0xCEC0`. GPU exclusive. One `--bench` sample per model, `--kv-fp16`. The 5090 column is the published median in [PORTING_SM120.md](PORTING_SM120.md), not a run on this machine.

| Model | GX10 pp512 | 5090 pp512 | GX10 tg128 | 5090 tg128 |
|---|---:|---:|---:|---:|
| `Qwen3.5-0.8B-Q8_0` | 6,057 | 107,869 | 119.7 | 1,294.7 |
| `Qwen3.5-0.8B-Q4_K_M` | 2,956 | 76,744 | 133.7 | 1,193.8 |
| `Qwen3.5-35B-A3B-Q4_K_M` | 1,064 | 20,357 | 31.7 | 488.4 |

Also on that Q4_K_M file: greedy stability 0/60, long-prefill cosine 0.99999 with the same top-5, chat including the 8192-token needle passed. `test_sampling.py` stopped because seeds 42 and 43 at temp 0.7 both matched greedy for 20 tokens. At the step where Q8_0's seeds split, the Q4_K gap between token 4874 and 803 is 1.86 logits (p(best) about 0.93 at temp 0.7) against 0.98 on Q8_0 (p(best) about 0.80). Temp 1.5 does move the Q4_K sample.

`scripts/spark-test.sh cpu` passed on this host (verify, decode checks, prefill ref, emu, wy-tail). `test-pdl` stays skipped on aarch64.

## Dense Qwen3-0.6B on this GPU

`Qwen/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q8_0.gguf`, exclusive GB10, `asm-llm-gpu` built with `-DSASS_SM120`. The run still printed the old SM86 banner; that string is now the SM120 banner. Prompt `The capital of France is`, chat template, 16-token cap, greedy text: `The capital of France is **Paris**.` Gen ids `785 6722 315 9625 374 3070 59604 334 13`.

Same binary, `--bench-pp 512 --bench-tg 128 --kv-fp16`, one sample: **pp512 10,910 tok/s**, **tg128 140.5 tok/s**.

llama.cpp `b1-e1c548b` built here with CUDA 13.0.88 and `CMAKE_CUDA_ARCHITECTURES=121` (nvcc rewrote that to `121a`). `llama-bench -ngl 99 -fa 1 -p 512 -n 128` on the same file, GPU exclusive: **pp512 25,063 ± 1,657**, **tg128 267.3 ± 12.1**. Native CUDA is faster than the box64 SM120 ELF on this die for this dense file.

## Still not run on this machine

- UEFI. The bare-metal image is x86 `BOOTX64.EFI`. This host is aarch64 Grace, `qemu-system-x86_64` is not installed, and that image is not GB10 firmware. It was not booted.
- A 3090. `nvidia-smi` lists only NVIDIA GB10, so the Qwen3.5 files were not remeasured on a 3090.
- A successful 0xCDC0 allocation. The saved RM status is 0x56 (`NV_ERR_NOT_SUPPORTED`). Forcing that class would not match this driver.

## Branch checklist

- [x] `scripts/spark-test.sh cpu` green
- [ ] GPU idle (no Ollama/Whisper on GB10) — `scripts/spark-gpu-check.sh`
- [x] `scripts/spark-test.sh gpu-smoke` green after `k_delta128_dec` SM120 schedule + STRONG_GPU loads
- [x] `gpu-full` green after STRONG_GPU decode loads (parity, sampling seed42, chat)
- [ ] (Later) self-hosted runner on gx10 running `gpu-smoke` on `spark-gb10`
- [x] Chase rare remaining decode flake (~token 8 / seed42) — STRONG_GPU on state/hist/qkv