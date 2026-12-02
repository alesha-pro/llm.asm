# llm.asm arm64 — Cortex-A72 / NEON port (Phase 1, pure assembly)

Zero-libc, static AArch64 ELF. Build with `make -C arm64 ISA=<v80|v82|v86|v88>`
(default `v80` = ARMv8.0 + NEON for the Cortex-A72 / Raspberry Pi 4). Zero runtime deps: raw Linux syscalls only (openat/fstat/mmap/
read/write/clone/futex). Build here with the cross binutils; run on a Pi 4 with two files (see PI4-DEPLOY.md).

## Build (any Linux with binutils-aarch64-linux-gnu)

```sh
make -C arm64 all                 # -> asm-llm-a64 (~54 KB), test_math-a64
make -C arm64 ISA=v82 all          # DotProd variant (A76+/Graviton3/Apple M1)
make -C arm64 ISA=v86 all          # + I8MM (Cortex-A715 / Apple M4-class)
make -C arm64 ISA=v88 all          # + SVE (Apple M2 Pro/Max, next-gen) — see note below
```

## Verify on the dev box (qemu user emulation)

```sh
make test                                    # kernel unit tests (8 sections)
make test ISA=v82                            # same kernels, DotProd variant
bash tests/selftest.sh                       # whole acceptance suite in one go
bash tests/selftest.sh ISA=v82              # same suite under cortex-a76
./e2e.sh 1 16        # token-identical to x86: 'The capital of France is **Paris**.'
./e2e.sh 4 16        # thread pool: same tokens, ~2.8x faster than -t 1 even under MTTCG
```
Set `QEMU_CPU=<cpu>` to override the emulated CPU for a variant (defaults: cortex-a72 for
v80, cortex-a76 otherwise).

## Run on real hardware

See `PI4-DEPLOY.md` (two-file scp + desktop chat launcher + measured tok/s).

### ISA variant notes

- v80: pure NEON (Sshll/Smlal fallback) — Pi 4 baseline.
- v82: DotProd target. Same sshll+smlal int8 dot path (see note below). Cortex-A76 / Graviton3 / Apple M1.
- v86: I8MM target. Same sshll+smlal int8 dot path (see note below). Cortex-A715 / Apple M4-class.
- v88: SVE target. Same sshll+smlal int8 dot path (see note below). Apple M2 Pro/Max list as a target,
  but the SVE path is not yet wired — SVE instructions crash qemu-user — tracked as follow-up.

### ISA variant implementation note

All variants (v80/v82/v86/v88) build the same `sshll` + `smlal` int8 dot path in `matmul.S`.
The march flag + `-defsym ISA_*` flags exist for compile-time ISA selection, but the
runtime code path is identical across variants.

Reason: qemu-user 10.0.13 has an emulation issue with `sdot` — the v82/v86/v88 builds
produced incorrect matmul output (err_mm ~1.845e+06 vs baseline 4.77e-07), causing
token-level mismatch in e2e. With `sshll`+`smlal`, all variants produce identical,
correct results (err_mm = 4.77e-07, e2e passes at -t 1/2/4/8).

On real hardware (Pi 4 / Apple M-series / Graviton3), the `sdot` path should work —
this is the only place the ISA variants differ in runtime. SVE (v88) is also not yet
wired — SVE instructions crash qemu-user — tracked as follow-up.

## What is in here

- `main.S` syscalls.S — entry, CLI, mmap arena, error paths (raw svc wrappers)
- `math.S` / `matmul.S` — NEON kernels: RMSNorm, RoPE, softmax/attention range,
  Q8_0 dequant-dot matmul (`matmul_q8_0_range`), `quantize_x_q8_0`
- `tokenizer.S` — BPE greedy tokenizer + chat template
- `transformer.S` — layer orchestration (qkv/attn/mlp) calling the kernels
- `threads.S` — futex thread pool (`tp_init/tp_matmul_q8_0/tp_gqa_attn/tp_shutdown`)
- `constants.inc` — model dims, syscall/futex numbers, spin budgets
- `tests/` — selftest.sh (kernel unit tests + e2e greedy parity vs `oracle.txt`)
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
Pi 4B (single build): 1.55 → 3.54 tok/s decode, 2.31 → 4.85 tok/s prefill, tokens identical
to the x86 reference at `-t 1/2/4/8` (all four verified in selftest.sh).
