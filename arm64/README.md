# llm.asm arm64 — Cortex-A72 / NEON port (Phase 1, pure assembly)

Zero-libc, static AArch64 ELF (ARMv8.0 baseline + NEON; no LSE/DotProd/SVE — runs on
Raspberry Pi 4's Cortex-A72). Zero runtime deps: raw Linux syscalls only (openat/fstat/mmap/
read/write/clone/futex). Build here with the cross binutils; run on a Pi 4 with two files (see PI4-DEPLOY.md).

## Build (WSL2 Ubuntu or any Linux with binutils-aarch64-linux-gnu)

```sh
make -C arm64 all        # -> asm-llm-a64 (~54 KB), test_math-a64
```

## Verify on the dev box (qemu TCG emulating cortex-a72)

```sh
bash tests/selftest.sh                       # the whole acceptance suite in one go
python3 ../scripts/test_math.py ./run-a64.sh   # 8/8 kernels PASS
./e2e.sh 1 16        # token-identical to x86: 'The capital of France is **Paris**.'
./e2e.sh 4 16        # thread pool: same tokens, ~2.8x faster than -t 1 even under MTTCG
```

## Run on real hardware

See `PI4-DEPLOY.md` (two-file scp + desktop chat launcher + measured tok/s).

## What is in here

- `main.S` syscalls.S — entry, CLI, mmap arena, error paths (raw svc wrappers)
- `math.S` / `matmul.S` — NEON kernels: RMSNorm, RoPE, softmax/attention range,
  Q8_0 dequant-dot matmul (`matmul_q8_0_range`), `quantize_x_q8_0`
- `tokenizer.S` — BPE greedy tokenizer + chat template
- `transformer.S` — layer orchestration (qkv/attn/mlp) calling the kernels
- `threads.S` — futex thread pool (`tp_init/tp_matmul_q8_0/tp_gqa_attn/tp_shutdown`)
- `constants.inc` — model dims, syscall/futex numbers, spin budgets
- `tests/` — selftest.sh (kernels + `t4repro.S` pool microtest + `svc_abi_probe.S`
  qemu-user ABI witness + e2e parity vs `oracle.txt`), `a64tool.py` logits A/B tool
- `dev/` — local-only debugging scratch (gitignored)

## Thread pool design (why it looks unusual)

TCG (qemu-user MTTCG) caches guest memory in translated blocks: a *plain* load in a
hint-free loop may never observe a sibling's store, and LL/SC (`ldxr/stlxr`) is
globally serialized — an unbounded retry loop livelocks. Rules the pool follows:

- every pool variable has a **single writer**; publication is plain `str` +
  `dmb ish` (no LL/SC anywhere on the hot path);
- freshness comes from **svc boundaries**: worker spin polls `tp_gen` with plain
  `ldr` separated by `sched_yield` (small budget), then parks untimed on
  `futex(FUTEX_WAIT, tp_gen, my_gen)` — the kernel's value re-check makes lost
  wakeups impossible (kick = bump gen, `dmb ish`, clear done barrier, `WAKE ALL`);
- per-worker completion slots (64 B apart) are plain stores + `WAKE(tp_done)`;
  main does the **first slice of every job itself**, then scans slots with a bounded
  spin + 500 µs timed poll-`WAIT` (self-healing restart from tid 1);
- **qemu-user's svc handler clobbers x0–x18 *and* x28, x29, x30** (microtested) —
  anything live across an inline svc must live above x18 or be spilled;
- `.tp_core` runs in its caller's 80 B frame and saves x30 at `[sp,#64]` —
  `bl .tp_kick/.tp_wait` otherwise overwrite the return address and the final
  `ret` loops onto itself (one svc-free core pinned at 100%, all else parked).

Measured (this build): qemu cortex-a72 decode 0.44 → 1.22 tok/s (`-t 1` → `-t 4`);
Pi 4B: 1.46 → 3.57 tok/s decode, 2.15 → 4.29 tok/s prefill, tokens identical to the
x86 reference at `-t 1/2/4/8`.
