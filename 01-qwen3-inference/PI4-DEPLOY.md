# Raspberry Pi 4 deployment (llm.asm ARM64 pure-asm engine)

The engine is a **single static ELF**: zero libc, zero runtime, zero dependencies. Deploy = copy files.

## 1. Prerequisites
- Raspberry Pi OS 64-bit (Bookworm; 32-bit cannot run aarch64). Every Pi 4 model (1-8 GB,
  Cortex-A72 x4, ARMv8.0) is ISA-compatible with this port's baseline (ARMv8.0+NEON, no LSE/DotProd/SVE).
- Memory: weights 614 MB (MAP_PRIVATE read-only mmap) + KV/activation arena ~120 MB -> a 1 GB board runs it.

## 2. Build (dev machine, once)
```sh
make -C 01-qwen3-inference/arm64 all        # WSL2: aarch64-linux-gnu-as/ld
```

## 3. Transfer (two files, ~615 MB total; the model is transferred once)
```sh
ssh pi@<IP> 'mkdir -p ~/llm-a64'
scp 01-qwen3-inference/pi_run.sh               pi@<IP>:~/llm-a64/   # 4 KB
scp 01-qwen3-inference/arm64/asm-llm-a64       pi@<IP>:~/llm-a64/   # 54 KB, engine
scp llm.asm/models/qwen3-0.6b-q8_0.asmbin      pi@<IP>:~/llm-a64/   # 614 MB, model (verify md5)
```
Personal sync script: `01-qwen3-inference/arm64/sync_pi.sh` (local, not in the repo -- hardcoded IP/key path; incremental, pushes engine + script only).

## 4. Run
```sh
cd ~/llm-a64 && ./pi_run.sh 4     # interactive chat (-t 4 thread pool); argument = thread count
./asm-llm-a64 -m qwen3-0.6b-q8_0.asmbin -p 'The capital of France is' -n 16 -t 1  # one-shot
```
Desktop shortcut: `~/Desktop/LLM-ARM64.desktop` (right-click -> Allow Launch), opens the chat in lxterminal.

## 5. Measured throughput (Pi 4B Rev1.2 3 GB @1500 MHz, recorded on-board, all ISA=v80 default build)
| config | prefill | decode | notes |
|---|---|---|---|
| -t 1 | 2.29 tok/s | 1.55 tok/s | single-thread baseline path |
| -t 1 (after PRFM tuning) | 2.37 tok/s | 1.62 tok/s | block-loop w prefetch 64B->128B, xq 64B->32B; token stream unchanged (all unit/e2e parity pass) |
| -t 2 | 3.46 tok/s | 2.44 tok/s | dual thread |
| -t 4 | 4.62 tok/s | 3.25 tok/s | thread pool (median of 3 runs: 4.57/4.62/4.71 + 3.05/3.25/3.29; token stream bit-identical to -t 1 and to the x86 reference, re-measured 2026-12-03) |
| -t 8 | 4.32 tok/s | 3.10 tok/s | eight threads (saturation point, slightly slower than -t 4) |

Decode bandwidth accounting: at -t 4, 3.25 tok/s x the full 614 MB weight stream ~= **2.0 GB/s**, at the Pi 4 (LPDDR4-3200 single-channel) measured usable-bandwidth ceiling -- the decode path is DRAM-bound; loop-level SIMD micro-tweaks gain little; the remaining headroom is in weight residency / fewer-byte quantization, not kernel instruction count.

Negative-result note (2026-12-03, same board): hoisting the fp16->fp32 weight-scale conversion out of the block loop to the row head (inline conversion + stack scratch, removing the bl/flag branch from the hot loop) made decode ~30% SLOWER (1.54 vs 1.62, worst at t4) -- on A72 the conversion instructions were originally hidden in the shadow of the weight-stream load latency (free inside the OOO window); serial hoisting instead stalled the row-head load issue. Prefetch distances (PLD family) do not change semantics and measured a small positive gain, so they stay; the hoist was rolled back. The lesson matches quick-ref 05-perf-tuning.md §3.6/§3.15: in an A72 bandwidth-dominated loop, "fewer instructions in the loop body" loses to "keeping the loop body hiding load latency".

(qemu cortex-a72 dev-machine reference: -t 1 = 0.44, -t 4 = 1.22 tok/s decode. Engine md5 is printed in the pi_run.sh startup banner.)

## 6. Troubleshooting
- Hangs / no output: verify with `./asm-llm-a64 ... -t 1` first; `dmesg | tail` for OOM (close other processes on a 1 GB board).
- Engine prints `qemu:` = accidentally running under emulation; on-board it should run natively.