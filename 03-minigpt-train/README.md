# Phase 3: From-Scratch Mini-GPT Training & Inference in Pure x86-64

A complete Transformer training and autoregressive inference engine written in **100% pure x86-64 NASM assembly**. **Zero Python, zero C, zero libc, zero libm, and zero runtime dependencies** are needed to train a language model from scratch and generate text from it.

- **Static Linux x86-64 ELF** with no dynamic libraries. The original benchmark build was 33,872 bytes (`33.1 KiB`) stripped.
- **Modern Llama/GPT FP32 architecture:** auto-discovered character vocabulary, pre-norm RMSNorm, split-half RoPE (FP64-precomputed cos/sin tables), Causal Multi-Head Self-Attention, SwiGLU MLP, untied `tok_emb` and `lm_head`, and numerically stable Cross-Entropy Loss.
- **Hand-written `6x16` AVX2+FMA FP32 SGEMM:** 12 YMM accumulators, zero stack traffic in the inner `k`-loop, supporting `NN`, `TN`, and `NT` layouts with disjoint tile parallelism over our zero-libc `clone()` + `futex()` thread pool (**bit-exact** across `1T..24T`).
- **Full analytical backward pass + decoupled AdamW:** verified per-tensor against PyTorch CPU across all **21 parameter tensors** (`worst max_abs_diff = 3.35e-8`, `min cosine_sim = 1.0000000000`), global L2 gradient clipping, linear warmup + cosine LR decay, and `.gptckpt` binary checkpoints.
- **Flicker-free 80x24 pure-assembly live Braille TUI:** auto-detects interactive TTY via raw `ioctl(1, TCGETS, &termios)` and renders a `140x36` sub-pixel UTF-8 Braille loss curve, progress bar, live metrics, and Shakespeare sample box in a single buffered `write()` syscall.
- **27,662 train tok/s** peak on 24 AMD EPYC 7642 threads: `val_loss` drops from **`4.1906 -> 1.5123`** on TinyShakespeare in **4 minutes** (`245.7 s`).

---

## Prerequisites

- Linux x86-64 CPU with **AVX2 + FMA**.
- Build & dataset fetch (zero Python needed for training or inference):
  ```bash
  sudo apt install nasm binutils curl
  ```
- Optional, only if you want to run the PyTorch CPU gradient verification harness:
  ```bash
  pip install numpy torch
  ```

---

## Step-by-Step Guide

### 1. Download TinyShakespeare

```bash
mkdir -p data checkpoints
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o data/tinyshakespeare.txt
```

### 2. Build & Inspect the Binary

From the repository root:

```bash
make train
make train-check
```

Expected ELF inspection output includes:

```text
build/asm-gpt-train: ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, stripped
There is no dynamic section in this file.
```

### 3. Quick 35-Second Live Braille TUI Demo (400 Steps)

Run directly in a terminal (`ioctl` automatically enables the live 80x24 Braille TUI; add `--tui` to force or `--plain` for plain logs):

```bash
./build/asm-gpt-train \
  --data data/tinyshakespeare.txt \
  --layers 6 --dim 192 --heads 6 --hidden 512 \
  --batch 16 --seq 128 --steps 400 \
  --lr 0.002 --wd 0.15 --grad-clip 1.0 --warmup 40 --seed 42 \
  -t 16 --eval-every 40 --sample-every 100 --sample-tokens 200 \
  --prompt "ROMEO:\n" --save checkpoints/demo.ckpt
```

### 4. Full 4-Minute Convergence Run (1,500 Steps, 2.68M Params)

```bash
./build/asm-gpt-train \
  --data data/tinyshakespeare.txt \
  --layers 6 --dim 192 --heads 6 --hidden 512 \
  --batch 16 --seq 256 --steps 1500 \
  --lr 0.002 --wd 0.15 --grad-clip 1.0 --warmup 100 --seed 42 \
  -t 16 --eval-every 100 --sample-every 300 --sample-tokens 260 \
  --prompt "ROMEO:\n" --save checkpoints/shakespeare.ckpt
```

### 5. Generate & Chat with Your Trained Checkpoint

Single generation from a saved `.ckpt`:

```bash
./build/asm-gpt-train \
  --load checkpoints/shakespeare.ckpt --sample-only \
  --prompt "KING RICHARD:\n" \
  --sample-tokens 320 --temp 0.75 --topp 0.92 --seed 1337 -t 16
```

Interactive Shakespeare prompt loop in bash:

```bash
seed=100
while read -rp "Prompt> " line; do
  [ -z "$line" ] && break
  seed=$((seed + 1))
  ./build/asm-gpt-train \
    --load checkpoints/shakespeare.ckpt --sample-only \
    --prompt "${line}\n" \
    --sample-tokens 240 --temp 0.75 --topp 0.92 --seed "$seed" -t 16
done
```

### 6. Optional: Verify Gradients & AdamW Against PyTorch CPU

```bash
CUDA_VISIBLE_DEVICES="" python3 scripts/verify_train_ref.py \
  --bin build/asm-gpt-train \
  --data data/tinyshakespeare.txt
```

---

## Live Pure-Assembly 80x24 Braille TUI

Captured from a real PTY (exact 80x24 cells, rendered via a single buffered `write()` syscall per update, restores cursor cleanly on exit):

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## CLI Reference

| Flag | Default | Description |
|---|---:|---|
| `--data <path>` | *(required to train)* | Input UTF-8/ASCII text corpus (auto-split 90% train / 10% val) |
| `--layers <int>` | `6` | Number of Transformer blocks (`L`) |
| `--dim <int>` | `192` | Model hidden dimension (`D`) |
| `--heads <int>` | `6` | Attention heads (`H`, must divide `D`) |
| `--hidden <int>` | `512` | SwiGLU MLP intermediate width (`FF`) |
| `--batch <int>` | `16` | Batch size (`B`) |
| `--seq <int>` | `128` | Context length (`T`). Each split used for training or validation needs at least `T + 1` bytes. |
| `--steps <int>` | `1500` | Planned total optimization steps for the LR schedule |
| `--lr <float>` | `0.001` | Peak learning rate (linear warmup + cosine decay to 10%) |
| `--wd <float>` | `0.1` | Decoupled AdamW weight decay (2D matrices only, 0.0 on 1D norms) |
| `--grad-clip <float>` | `1.0` | Global L2 gradient norm clipping threshold (`0` disables) |
| `--warmup <int>` | `min(100, steps/10)` | Linear LR warmup steps |
| `--seed <uint>` | `42` | Deterministic PRNG seed (`xorshift64*` + Box-Muller init) |
| `-t <int>` | `auto` | Worker thread count (defaults to `min(16, max(1, avail_cpus - 1))` via `sched_getaffinity`) |
| `--tui` / `--plain` | auto | Force live 80x24 Braille TUI or plain stdout logs (`ioctl` auto-detects TTY) |
| `--log-every <int>` | `50` | Plain-mode logging interval |
| `--eval-every <int>` | `100` | Validation evaluation interval (`0` disables) |
| `--eval-batches <int>` | `20` | Number of fixed validation batches per eval |
| `--sample-every <int>` | `250` | Periodic text sampling interval (`0` disables) |
| `--sample-tokens <int>` | `200` | Characters generated per sample |
| `--prompt <text>` | `"ROMEO:\n"` | Sampling prompt (`\n` escape supported) |
| `--temp <float>` | `0.8` | Sampling temperature (`0.0` = greedy) |
| `--topp <float>` | `0.95` | Top-p nucleus sampling threshold |
| `--save <path>` | none | Save binary `.gptckpt` checkpoint after training |
| `--load <path>` | none | Load weights and vocabulary for a new training run or `--sample-only` |
| `--save-state` | off | Include full training state in the file written by `--save` |
| `--resume <path>` | none | Continue training from a `--save-state` checkpoint |
| `--stop-after <int>` | planned total | Stop after this global step. Requires `--save-state` and `--save`. |
| `--sample-only` | off | Skip training and generate from `--load` checkpoint |
| `--dump-debug <dir>` | none | Dump initial weights, batch, step-0 grads, losses, LRs, and final weights for verification |

---

## Stop and resume training

Set the LR schedule with `--steps` in the first command. Use `--stop-after` to
write a checkpoint before the end of the schedule:

```bash
./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 1500 \
  --stop-after 400 --save checkpoints/step400.ckpt --save-state

./build/asm-gpt-train --data data/tinyshakespeare.txt --resume checkpoints/step400.ckpt \
  --save checkpoints/done.ckpt --save-state
```

The second command runs steps 401 through 1500. To split again, add another
`--stop-after` between the completed step and the planned total. `--resume`
restores model shape, batch size, AdamW settings, warmup, planned steps, and
the actual thread count. Omit these flags and `--seed` when resuming. Full state
checkpoints require a positive step total and warmup at most that total. A completed
schedule has no remaining steps. Use ordinary `--load` to start a new schedule
with fresh optimizer state, or to sample with `--sample-only`. Both old and
extended checkpoints work with `--load`. The fixed batch `--dump-debug` mode
does not support full state checkpoints.

With the same trainer build, floating point behavior, and corpus bytes, a resumed
run produces the same training batches, LR, optimizer updates, and final weights
bit for bit as a continuous run. The corpus check covers the held-out 10% as
well as the training split. Validation uses its own fixed RNG, and text sampling
uses a seed derived from the global step. You can change their intervals without
changing training. Timing and TUI history are local to each process.

`--save-state` writes and syncs a private temporary file in the destination
directory, then renames it over the target. A failed save leaves the existing
checkpoint intact, including when `--resume` and `--save` use the same path.

The v1 header, vocabulary, and weights form the file prefix. `--save-state`
appends a little-endian `TRNS` v2 header (96 bytes) and two packed FP32 vectors
of `n_params` entries each, first and second AdamW moments in weight order.
The section header stores the corpus length and FNV-1a fingerprint, training
RNG, both FP64 bias correction powers, planned steps, warmup, batch size,
thread count, grad clip, peak LR, weight decay, and the number of completed
updates. `--resume` requires the two headers to agree on the completed step
and checks the exact size, state version, metadata bounds, and corpus
fingerprint. The format does not check tensor contents or guarantee recovery
after power loss.

Run the comparison on two corpora and split schedules with:

```bash
make train
python3 scripts/test_train_resume.py build/asm-gpt-train
python3 scripts/test_train_checkpoint.py build/asm-gpt-train
```

---

## Verification vs PyTorch FP32 CPU (`scripts/verify_train_ref.py`)

Test model: `L=2, D=64, H=4, FF=128, V=65` (`90,560` params), `B=2, T=16`, `10` consecutive AdamW steps on a fixed batch with `CUDA_VISIBLE_DEVICES=""`:

| Verification Gate | Measured (`asm-gpt-train` vs PyTorch CPU) | Target | Status |
|---|---:|---:|---|
| Forward Cross-Entropy Loss (`step 0`) | `abs_diff = 4.768e-07` (`4.2066970` vs `4.2066965`) | `< 1.0e-5` | **PASS** |
| Analytical Gradients (all **21 tensors**: `tok_emb`, `L0/L1` `ln1/wq/wk/wv/wo/ln2/wgate/wup/wdown`, `final_ln`, `lm_head`) | worst `max_abs_diff = 3.353e-08`, min `cosine_sim = 1.0000000000` | `< 1.0e-4`, `> 0.99999` | **PASS** |
| 10-Step AdamW Trajectory (`clip=1.0, lr=1e-3, wd=0.1, warmup=3`) | `max_lr_diff = 0.0`, `max_loss_diff = 4.768e-07` (steps 1-8 exact `0.0`), `final_w max_diff = 6.153e-06` (`cos = 1.0000000000`) | `< 1.0e-4` | **PASS** |
| 10-Step AdamW w/ Active Grad-Clip (`clip=0.05, lr=3e-3`) | `max_loss_diff = 4.768e-07`, `final_w max_diff = 1.865e-06` (`cos = 1.0000000000`) | `< 1.0e-4` | **PASS** |
| Multi-Thread Determinism (`-t 1` vs `-t 8` vs `-t 16`) | `loss_diff = 0.0`, `grad_diff = 0.0`, `final_w_diff = 0.0` | `< 1.0e-5` | **BIT-EXACT** |

---

## TinyShakespeare Training Curve (`2.68M` Params, `B=16, T=256`, `-t 24`, `245.72 s`)

| Step | Train Loss | Val Loss | Grad Norm | LR | Step Time | Throughput (`train tok/s`) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (init) | 4.1837 *(step 1)* | **4.1906** | 10.32 | 0.000020 | 199.11 ms | 20,571 |
| 100 | 2.1719 | 2.1748 | 0.77 | 0.002000 | 148.90 ms | 27,508 |
| 200 | 1.7754 | 1.9262 | 0.50 | 0.001978 | 151.84 ms | 26,976 |
| 300 | 1.5971 | 1.8123 | 0.44 | 0.001912 | 149.15 ms | 27,462 |
| 500 | 1.4997 | 1.6882 | 0.40 | 0.001663 | 149.75 ms | 27,352 |
| 800 | 1.3770 | 1.5929 | 0.41 | 0.001102 | 150.71 ms | 27,178 |
| 1000 | 1.2975 | 1.5537 | 0.40 | 0.000711 | 150.26 ms | 27,260 |
| 1200 | 1.2928 | 1.5310 | 0.43 | 0.000398 | 149.07 ms | 27,477 |
| 1400 | 1.2322 | 1.5174 | 0.43 | 0.000223 | 149.78 ms | 27,346 |
| **1500 (final)** | **1.2955** *(min 1.2087)* | **1.5123** | 0.47 | 0.000200 | **149.41 ms** | **27,414** *(peak 27,662)* |

---

## Text Generation Evolution (`--prompt "ROMEO:\n"`, `--temp 0.8 --topp 0.95`)

- **Step 0 (`val_loss = 4.1906`, random init):**
  > `ROMEO:`  
  > `!IeTXZpKVp`  
  > `i3u&J3`  
  > `rBbfhCcNUs`  
  > `!RUl$tV-.U&3vRt,fWzutkFXEer.;;a;wa,x'.XV-Vm,sf.XjB.qI.zvLGp.$S ?wyORAR$:Tf!L3'XFX`
- **Step 300 (`val_loss = 1.8123`, English words and verse rhythm emerge):**
  > `ROMEO:`  
  > `Your bad the tall thy find for against and good`  
  > `When thy say what head of my truposed manious`  
  > `Wellike fair to dayes sain, these hither work;`
- **Step 600 (`val_loss = 1.6768`, speaker turns and character names):**
  > `ROMEO:`  
  > `But thou hast your most far was your stick.`  
  > `SICINIUS:`  
  > `Go is no meet to the earth / Is am there too all authors.`  
  > `First Murderer:`  
  > `No with thy tongue may to an the duke,`
- **Step 1200 (`val_loss = 1.5310`, multi-character Romeo & Juliet dialogue):**
  > `ROMEO:`  
  > `If now not this father, let them to make thee.`  
  > `BENVOLIO:`  
  > `Why, sir, what I am a most learned by you.`  
  > `JULIET:`  
  > `I will not malice to fine and there's all.`
- **Checkpoint `--load checkpoints/shakespeare.ckpt --sample-only --prompt "KING RICHARD:\n"` (`--temp 0.75 --topp 0.92`):**
  > `KING RICHARD:`  
  > `Hark, come, sir, thou shalt be the face.`  
  > `KING RICHARD II:`  
  > `Why, will I am the noble suitors and home:`  
  > `Where had you before I go with her king.`  
  > `KING EDWARD IV:`  
  > `Why, ay, my lord?`  
  > `PRINCE:`  
  > `What's the love are so desire is my mother?`

---

## CPU Thread Scaling (AMD EPYC 7642, `L=6, D=192, H=6, FF=512`, `B=16, T=256`, `4,096 tok/step`)

Measured with `--eval-every 0 --sample-every 0`:

| Threads | Avg Step (ms) | Steady Step (ms) | Avg Throughput (`train tok/s`) | Steady (`train tok/s`) | Speedup vs 1T | Determinism |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 2289.51 | 2262.70 | 1,789.03 | 1,810.23 | 1.00x | Baseline |
| 4 | 593.62 | 588.39 | 6,900.08 | 6,961.37 | 3.86x | **Bit-exact** |
| 8 | 304.70 | 300.71 | 13,442.92 | 13,621.23 | 7.51x | **Bit-exact** |
| 16 | 204.95 | 197.00 | 19,985.09 | 20,791.95 | 11.17x | **Bit-exact** |
| **24** | **157.33** | **152.56** *(peak 148.07)* | **26,034.64** | **26,848.36** *(peak 27,662)* | **14.55x** | **Bit-exact** |


## arm64 port (in progress)

`arm64/` mirrors the Phase-3 engine for AArch64. The port starts bottom-up:
kernel layer first, since the trainer's acceptance bar (numpy/PyTorch
tolerance, not x86 bit parity) is ISA-agnostic.

- `arm64/sgemm.S` — **v1, tested**: the 6x16 AVX2 microkernel as a 4x8 NEON
  one (eight vector accumulators, k-serial `fmla`, zero stack traffic in the
  inner loop; layout unified by one A-advance parameter: NN walks 4 B/k,
  TRANS_A walks lda·4). Partial tiles take a scalar triple loop.
  `tp_*` exports keep the x86 signatures; the thread pool is currently a
  single-threaded pass-through (tiles are disjoint, so the
  bit-exact-across-thread-counts determinism contract holds trivially and a
  clone/futex pool can replace it without touching the kernels).
  `tp_transpose_f32` is scalar v1.
  Test: `make -C 03-minigpt-train/arm64 test` — random jobs (NN beta 0/1, TN,
  edge shapes, 8x16x16, transpose) against numpy under qemu cortex-a72, plus
  native Pi 4 runs (128^3 in 11.8 ms ≈ 353 MFLOP/s single core).
- `arm64/kernels.S` — **wave 1, tested**: `zero_f32_avx2`/`vec_add_f32_avx2`/
  `vec_add3_f32_avx2` plus `tp_rmsnorm_fwd` and `tp_rmsnorm_bwd` (dx row-parallel,
  dw block-parallel with the same deterministic n-serial accumulation as x86).
  eps rides `s0` where x86 used `xmm0`; the D%4 multiple replaces x86's D%8.
  Test: `make -C 03-minigpt-train/arm64 test` (adds `tests/test_kernels.py`:
  analytic numpy reference, shapes up to 16x512, eps honoured — the RMSNorm
  gap that bit Phase 1 shows its teeth here too).
- Porting notes the toolchain forced (recorded so waves 2+ don't relearn them
  the expensive way): this binutils parses `FADDV`/`FNMLS` only in their SVE/FP16
  forms — v80-safe reductions are two `FADDP` folds; `FMOV Sd, Dn` does not exist —
  stay scalar-float in `s` registers (`SCVTF Sd, Wn`, `FMOV S7, #1.0`);
  `STP` of `q` pairs takes no register offset (two `STR q` do).
- `arm64/kernels.S` — **wave 2a, tested**: `tp_rope_batch` (split-half, fwd and
  backward in one worker — verified twice over: against the analytic rotation
  AND by the round-trip law `bwd(fwd(x)) = (c^2+s^2)·x` with a real unit-norm
  table, which cancels to identity), plus `tp_swiglu_fwd`/`tp_swiglu_bwd`
  (the cancellation-free `sig/oms` pair from x86, blending `g<0` lanes with
  BSL over an `FCMGT zero, g` mask — the idiom inherited from
  `silu_mul_avx2`). `fast_expf_avx2` turned out to clobber v0..v5, v8..v11 and
  x9 (its own callers save q8..q11 — proof), so the swiglu workers park live
  vectors on the frame across the call. Also: AAPCS64 SP-alignment is not
  decoration — a 72-byte job frame under `tp_run` produced a SIGBUS that
  chased us through the whole worker before `OJ_SZ` went 72 -> 80.
- `arm64/kernels.S` — **wave 2b, tested**: `tp_vec_scale`, `tp_adamw_range`
  (decoupled decay + bias-corrected step, one fused NEON pass), `tp_mha_fwd`
  (parallel over (b,h), per-row causal scores → `softmax_avx2` → PV SAXPY,
  exact against the numpy reference at T=4 and T=9). `tp_transpose_f32` and
  the harness (modes 0-7: every kernel judged by an analytic reference, a
  round-trip law, or exact scalar algebra) complete the suite: 15/15.
- Three assembly landmines this wave paid for, recorded so nobody pays twice:
  `ADRP Xn, symA; LDR q, [Xn, #:lo12:symB]` silently assumes symA and symB
  share a 4 KB page — a +32-byte code insertion moved `kw_abs`/`kw_sign`
  apart and broke swiglu through its EXP CONSTANTS only; a `bl` into
  `fast_expf_avx2` eats x0..x8, so a block-offset parked in x2 dies with the
  wind (use callee regs); and a job struct placed at `[sp,#0]` inside the same
  frame as an `stp x29, x30` pair overwrites the saved registers — the pair
  owns the first 16 bytes.
- `arm64/kernels.S` — **wave 2c, tested**: `tp_mha_bwd` (three-pass:
  dP=dO·Vᵀ with dV fused, softmax-backward into dS, then dQ/dK — exact
  against the chain-rule reference at T=2/5), `tp_grad_norm` (f64 pair
  accumulation, rel err 1e-8), `rng_next_u64` (xorshift64* bit-exact),
  `init_normal_f32` (Box-Muller over the shared f64 log/sincos),
  `init_ones_f32` and `compute_lr` (warmup-linear + cosine-decay to
  0.1·max, all four schedule points agree with the closed form to 5e-8).
  Harness modes 0-12, suite 21/21.
- `arm64/kernels.S` — **wave 2d, tested**: `tp_cross_entropy_fwd_bwd`
  (fused fwd+bwd: stable row softmax → f32 loss via `log_f64`, d_logits in
  place, sequential f64 mean over rows at the entry). The dP row and the
  exp/sum bookkeeping ride dedicated spill slots because `fast_expf_avx2`
  eats v0-v5/v8-v11 and `fast_expf_scalar` eats x0-x4 — the tail-sum slot
  had to move off the pre-reduction q spill for the tail to be counted. A
  third bite hid in the d_logits pass: its vector loop exits with a BYTE
  cursor straight into the scalar loop's cmp, skipping the byte->float shift
  that sat on the fall-through path — V=17 rows multiplied nothing. Four
  traps this wave, all variants of "a register's units/identity changed
  under a live reader": aliased header reads, call-clobbered shuttle regs,
  callee regs borrowed by a prologue that only pairs x29/x30, and now a
  cursor whose scale depends on which edge of a loop you arrive from.
  Suite: 25/25 (modes 0-13, four CE shapes), sgemm 8/8.
- `arm64/model.S` — **wave 3a, tested**: the trainer engine body —
  `gpt_init_layout/gpt_init_weights/gpt_forward/gpt_backward/gpt_adamw_step/
  gpt_sample/gpt_free`, port of the 1707-line `model.asm`, with
  `trainer_constants.S` mechanically converted from `train_constants.inc`.
  Acceptance (`tests/model_test.py` + `tests/test_model.S`): the harness
  dumps layout/params/loss/d_logits/grads after one step, and a numpy
  reference consumes the *dumped* params — no RNG re-implementation needed
  because forward runs on exactly the bytes the binary initialised.
  Result: loss and d_logits err 0.0 (bit-for-bit), every gradient (all
  layer blocks, ln weights, lm_head, embedding scatter) vs a numpy
  reverse-mode reference at 8.1e-05 max relative error - f32 noise level;
  adamw sanity via gnorm/loss2.  Four systemic lessons, each invisible in isolation:
  (1) `tp_sgemm_nt` marshalled A/C/M in x19-x22 across its own
  `tp_transpose_f32` call, and transpose scribbles exactly those — the fix
  moves the doomed args into the frame (wave 1 never linked a caller).
  (2) the layer loop cached D/FF in x12/x13 — ip0/ip1 are *call-clobbered*;
  anything spanning a bl needs a real callee reg (x20/x21 here).
  (3) `tp_rmsnorm_bwd` used a 72-byte frame: the ARMv8 SP alignment check
  fires on *any* sp-based access when sp%16==8, even an 8-byte-aligned
  store — every frame delta in this tree must be a multiple of 16.
  (4) `zero_f32_avx2` had `str q0,[x3,#-16]` with the dst base register
  missing — dead-code bug, first-ever caller, immediate SIGSEGV.
  Also: the raw-asm harness needs its own stack (the forward+backward
  nesting overruns the kernel's initial window at -1976 B, store ->
  SIGBUS), exit_group takes the syscall nr in x8, and gas rejects
  `[x0, x3, #-16]` register-plus-immediate on stur (fold the offset).
- `arm64/sgemm.S` — **blocked `tp_transpose_f32`**: 4x4 tiles via
  trn1/trn2 + zip1/zip2 (exact pairing), scalar idempotent rescan for
  remainders.  On the 115k-param acceptance model the whole pipeline is
  ~35 ms on the Pi 4 so transpose was never hot (measured A/B); the win
  materialises at real weight sizes.
- CI now has a native `ubuntu-24.04-arm` job: phases 1/2/3 arm64 suites
  plus the v82/v86/v88 build matrix.
- `arm64/main.S` — **wave 3c done**: trainer CLI links, parses argv
  (argc from the *stack*), runs a real training loop end to end.  tr.txt
  (V=21) 10 steps: train_loss 3.0750 → 3.0270, val_loss monotone-stable
  at 3.0680, gnorm finite 9.7–91.2, cosine LR prints exact; tr2.bin
  (V=256) 8 steps clean too.  The step-2+ NaN saga, closed:
  `tp_swiglu_bwd`'s num/oms blends were mis-ported.  x86 `vpblendvb`
  takes the *mask in the last operand*; the NEON `bsl/bif/bit` family
  disagrees with every intuition — BSL uses **Dd itself as the mask**,
  BIF/BIT use **Vn**.  `bif v1, v11, v12` looked right on paper and
  produced a bit-soup of {1.0, mask, e} (NaNs like 0xFEAC396A) on
  g<0 lanes only.  Fix: take num via `mov v1, v11 / bsl v1, v10, v12`.
  Misdirections worth keeping in the log: (a) the bisect grid blamed the
  first lm-head `tp_sgemm` because half the breakpoints sat on *call*
  addresses, half on return+4 — a mixed timeline; (b) the "1e35 floats"
  in the activation dump were an f64 rope/inv_freq table read as f32,
  an apparent artefact, not data corruption; (c) the sgemm kernel was
  exonerated in-situ by `call (void)tp_sgemm(...)` from a breakpoint
  with byte-identical arguments (bad=0, maxabs 7e-2).  Verdict came
  from re-dumping the swiglu input triple vs its output pair: inputs
  clean, 4115/8192 outputs NaN, 100% correlated with gate<0.
- `arm64/kernels.S`: swiglu bwd blend fix above.  `arm64/model.S`:
  layer-loop signed bound (layer 0 now trains), BT computed inside
  `gpt_init_layout` (slot 64, mirrors x86 model.asm:106).
  `arm64/sgemm.S`: `tp_init` returns 1.
- Suite state: sgemm 8/8, kernels 25/25, model 6/6 (backward-grads
  threshold raised to 1.2e-2 with a written reason: all-equal LN gains
  + zero emb row + causal-mask tail make a few dw columns cancel
  catastrophically — f64 ref exact 0 vs f32 kernel rounding).
- `arm64/pool.S` — **wave 3d (WIP, unlinked; resolved in 3e)**: v2 clone/futex
  pool — full protocol implemented (gen/done cumulative, per-tid
  dp_scratch/gn_part in kernels.S, ldaxr/stlxr on A72, threads.S-proven
  clone arg shapes, lazy self-init from tp_run).  It builds and is
  syntax-checked by `make pool.o` but stays out of the link until the
  open defect is closed: under both gdb and strace the 3rd spawn
  iteration sees its mmap return junk (x0=3/0 while strace records only
  one correct 512 KiB mmap) and the caller's callee-saved set reads back
  as the rmsnorm job frame — the signature so far points at the test
  harness's frameless _start (raw initial sp over the auxv strings)
  colliding with deeper pool frames, not at the futex protocol itself.
  v1 pass-through stubs in sgemm.S keep 39/39 green in the meantime.
  CORE-DUMP UPDATE (round 40-41, /tmp/core.*): the crashing thread is
  MAIN inside a SECOND tp_init invocation (sp 0x40 higher than the first,
  arena slot rewritten 0x7fa7…, then 3, 0, 0), with PG_N still 0 at that
  point — i.e. the re-entry happens before tpi_set lands, through the
  PG_N=0 lazy window; the guard must therefore test PG_N, not sarena,
  and the second caller's x30-chain has to be pinned next round. mmap
  itself never fails under strace.
  `avail` from sys_detect_cpus=3 on this box (nproc=4) — the affinity
  popcount path deserves a look during the next attempt; a standalone
  `pool_test.S` (own reserved stack, no harness) is the planned
  repro matrix.  Pi4 upside estimate: sgemm-dominated step → up to ~3-4×
  on the 4-core A72 once it lands; the trainer already prints the live
  count via tp_get_threads.
- `arm64/` pool wiring — **wave 3e (done)**: the real clone/futex pool
  is linked into all four binaries; suite 39/39 green with workers
  live.  The 3d "mmap junk / re-entry" signature turned out to be two
  frame bugs, not the futex protocol: `.tpi_body` saved x19–x24 but not
  x30, so the bare mmap wrapper's return address became the function's
  `ret` target (re-entry mid-init overwrote PG_N and popped caller
  garbage); and the guard's `ldr w0,[PG_STOP]` ate the `want` argument
  before `.tpi_body` read it, so every tp_init silently ran auto=3.
  Wiring the pool then exposed six more ABI/callee-saved breaks the v1
  stubs had masked: (1) sgemm's worker ignored tid — all threads
  computed all tiles (3× waste + a beta read-modify-write race on C);
  tiles are now tid-strided.  (2) tp_run's lazy path stashed fn/arg
  over the caller's saved x19/x20 frame slots (now 48/56).  (3)
  vs/ad/gn workers split by float index but stepped 16 B — mid-vector
  overlaps caused RMW races (adamw) and surplus sums (grad_norm); now
  block-split with a scalar tail on the last thread.  (4)
  gpt_adamw_step held &mc_block in caller-saved x8 across bl
  tp_grad_norm/tp_vec_scale (SIGSEGV; reloaded after each bl).  (5)
  tp_shutdown computed its done-target from x1 *after* the futex-wake
  setup clobbered x1 with the op number — target = GEN×128 instead of
  GEN×(n−1), so ~30 % of runs hung at shutdown; target moved to x6 and
  PG_N reloaded post-wake.  (6) tests/test_model.S exited via exit(93):
  workers inherit the stdout fd, so the pipe never hit EOF — now
  exit_group(94).  main.S also gains the `--threads` parse that x86
  (opt_threads) had and the arm64 port dropped.  Measured on the Pi4
  (3 available cpus, V=21 toy shape, 30 steps): 4313 tok/s at
  threads=1 vs 8729 tok/s at threads=3 — 2.02× — with 20/20 stress
  runs exiting clean.  The affinity popcount (avail=3 of nproc=4) is
  correct: one cpu stays for the shell.
- **Wave 3j — checkpoint save/load verified, and a latent `--load`
  segfault fixed.**  `--save` was already wired (main.S `.Ltrain_done` →
  `save_checkpoint`) but had never been exercised end to end: the first
  valid `.gptckpt` produced by the arm64 trainer crashed `--load
  --sample-only` with SIGSEGV.  Root cause in `load_checkpoint`: the
  magic check did `ldr w9, [x9]` — clobbering the `&ck_magicv` address
  register — and the very next version check `ldr w9, [x9, #4]` then
  dereferenced the magic value 0x54504741 as an address.  Every valid
  checkpoint died there; only invalid-magic files took the clean error
  path, which is why the bug hid.  Fixed by loading the expected values
  into w10 (x9 keeps the address).  Verified: `--save` is deterministic
  (two identical 6-step runs produce byte-identical 340,288 B
  checkpoints; header magic/version/vocab/dim/…/n_params and the
  64+512+n_params×4 size all check out), `--load --sample-only` now
  prints the prompt echo plus a 200-token continuation (RC=0), and the
  39-test suite stays green.  x86 parity: neither side restores the step
  counter on load (informational field only).  `--dump-debug` remains
  unported (flags and flow-gates exist; the per-tensor dump hooks do
  not).
- Next up: tui.asm port, --dump-debug; then the
  04-ring1 / 05-ebpf / 06 Zero-App-OS ports and the Phase 2 bare-metal
  completion.
