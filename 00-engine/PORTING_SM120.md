# NVIDIA Blackwell (`sm120` / RTX 5090, PCI `10de:2b85`) Linux-Static Port

Validated on an NVIDIA GeForce RTX 5090 (`GB202`, 32 GB, driver `620.73.04` open kernel module, Ubuntu 26.04 kernel `7.0.0-30`) with zero `libc`, zero `libcuda.so`, zero `nvcc` and zero `ptxas` at build or run time. `nvdisasm` and `ptxas` from CUDA `13.1` were used offline only, to check encodings and to read reference schedules.

Scope: `bin/asm-llm-gpu` (dense Qwen3 engine, Q8_0 and Q4_K_M) and the `q4k/test_q4k_bench` kernel suite. `qwen35`, `multi-arch` and the bare-metal UEFI driver are not ported.

Unlike Ada, Blackwell is not binary compatible with the SM86 pack. The pack keeps one source and is re-encoded at build time:

```sh
make TARGET=nvidia-gb20x          # passes SASS_DEFINES=-DSASS_SM120 to kernels/sm86/dense
```

A build for one ISA refuses to run on the other: `gpu_model_init` returns `-9` and `test_hello` prints the `make` line to use.

---

## 1. Hardware & Driver Delta (`sm86` -> `sm120`)

| Component | Ampere (`sm86` / GA10x) | Blackwell (`sm120` / GB20x) | Where |
|---|---|---|---|
| Compute class | `0xC7C0` `AMPERE_COMPUTE_B` | **`0xCEC0` `BLACKWELL_COMPUTE_B`** (`0xCD97` is the 3D class; `0xCDC0` is GB10x) | `nvrm.asm` probes `0xCEC0`, `0xC9C0`, `0xC7C0` |
| Copy class | `0xC7B5` | **`0xCAB5` `BLACKWELL_DMA_COPY_B`** | `nvrm.asm` |
| GPFIFO / usermode class | `0xC56F` / `0xC461` | unchanged (RM still accepts them on GB202) | - |
| QMD | v03_00, 256 B | **v05_00, 384 B** (every field moved; several shifted) | `gpu_qmd_to_v5` |
| QMD `SASS_VERSION` | `0x86` | **`0xA4`** (RM `sm_version` `0xa04`) | `nvrm_consts.inc` |
| Per-thread register reserve | 0 | **2** (see §3.3) | `gpu_qmd_to_v5` |
| SASS encoding | SM86 | Re-encoded by `-DSASS_SM120` (§2) | `sass_sm86.inc` |

---

## 2. SASS Encoding Delta (`-DSASS_SM120`)

Every macro keeps its SM86 operands, so no kernel source changes for encoding. `nvdisasm -b SM120` decodes the whole pack (16,848 slots, 269,568 B) with 0 errors.

| Instruction / field | SM86 | SM120 |
|---|---|---|
| Uniform register field (LDG/STG `desc[UR]`) | 6 bits, `URZ` = `0x3f` | 8 bits, `URZ` = `0xff` (`S_URZ`) |
| `BRA` offset | byte offset, `lo[63:32]` + `hi[17:0]` | 4-byte units, `lo[23:16]` + `[81:34]` |
| `S_END_KERNEL` self-branch | `0xfffffff000007947` | `0xfffffffc00fc7947` |
| `MOV Rd, c[0x0][off]` | ALU op with `c[]` operand | no `c[]` form: `LDC` on scoreboard 5 + `NOP` waiting on it, so callers keep fixed latency |
| `IMNMX` (`S_IMIN/IMAX_S32_I`) | opcode `0x817` | `VIMNMX.S32`, opcode `0x848` |
| `I2IP.S8.S32.SAT` | `.SAT` at `hi[12]` | `.SAT` at `hi[10]` |

---

## 3. Scheduling Delta

The pack is hand scheduled for SM86, so each SM120 latency change shows up as a wrong result, not as a fault. The two below produced run-to-run nondeterminism in batched prefill before they were fixed.

### 3.1 Scoreboard set needs stall >= 2

An instruction that sets a read or write scoreboard must stall at least 2 cycles before a later instruction may wait on it. `SASS_STALL` raises the stall of any scoreboard-setting instruction to 2 on SM120. SM86 bytes are unchanged.

### 3.2 ALU-pipe dependent-issue latency is 5

Read from `ptxas 13.1 -arch=sm_120` schedules of dependent chains (ptxas packs a chain at its minimum legal distance):

| Producer -> consumer | `sm_86` | `sm_120` |
|---|---|---|
| FMA pipe -> FMA pipe (`FFMA`, `FMUL`, `FADD`, `IMAD`, `HFMA2`, ...) | 4 | 4 |
| FMA pipe <-> ALU pipe | 5 | 5 |
| ALU pipe -> ALU pipe (`IADD3`, `LOP3`, `SHF`, `ISETP`, `FMNMX`, `VIMNMX`, `F2FP`, `LEA`, ...) | 4 | **5** |
| `IMAD.WIDE` -> `LDG`/`STG` address | - | 5 |

The SM86 pack places a few dependent pairs closer than SM120 allows. `PAD120(st, n)` adds `n` stall cycles to the producer on SM120 only:

| Site | Pair | Pad |
|---|---|---|
| `kernels_prefill_sm86.asm` `k_causal_gqa_batch*` (vec4 loop, all four variants) | `FMUL R7` -> `FMNMX` (online-softmax max) | +1 |
| `kernels_prefill_sm86.asm` outf16 epilogue | `FMUL R23` -> `F2FP` | +1 |
| `kernels_prefill_sm86.asm` `k_rmsnorm_batch_outf16` | `IMAD.WIDE R22` -> `LDG` address | +3 |
| `q4k/kernels_q4k_sm86.asm` (10 sites) | `SHF`/`LOP3`/`IADD3`/`FFMA` -> ALU consumer | +1 |
| `q4k/kernels_q4k_dp4a_sm86.asm` (4 sites) | `IADD3` loop counters | +1 |

The softmax pair was the root cause of nondeterminism: when `FMNMX` read the stale `R7`, the running max `m` changed, and the output moved by 1 ulp depending on timing. After padding, all 28 per-layer K/V cache hashes are bit-identical over 8 runs.

The sites came from a scratch checker that walks every fixed-latency RAW pair in `nvdisasm -b SM120` output, including branch edges, against the table above. The last 10 flags it reports are `IMAD.WIDE` pairs under mutually exclusive predicates (`P2`/`P3`, `P5`/`!P5`), which are false positives.

### 3.3 Two registers per thread are reserved

A kernel that uses `R0..R(n-1)` needs `REGISTER_COUNT >= n + 2` on SM120, or its top two registers read as zero. ptxas agrees: the `hello` kernel uses up to `R7` and ptxas sets `REG:10`. `gpu_qmd_to_v5` adds 2 to every v05 `REGISTER_COUNT` (capped at 255), so kernel sources keep their SM86 register counts.

---

## 4. QMD v05_00 Design

- `tools/qmd/gen_qmd_v5_table.py` generates `qmd_v5_table.inc` from NVIDIA `open-gpu-doc` `clc6c0qmd.h` (v03_00) and `clcec0qmd.h` (v05_00). Each row moves one field, with its shift (program address `>>4`, cbuf address `>>6`, shared memory `>>7`, local memory `>>4`).
- Callers keep authoring v03_00. `gpu_qmd_to_v5(src, dst, delta)` writes a 384 B v05 shadow, sets `QMD_MAJOR_VERSION=5`, `QMD_TYPE=GRID_CTA` and the register reserve. It adds `delta` to `DEPENDENT_QMD0_POINTER` so a v03 chain maps onto a shadow chain.
- `gpu_model.asm` keeps a v05 shadow of every packed chain at a 512 B stride (`GMOD_CHAIN5_VA`). `chain_to_v5` rewrites it after each bake, and `build_pushbuf*` launch the shadow root. Off Blackwell both are no-ops.
- `test_hello` and `q4k/test_q4k_bench` convert their own launches the same way.
- Dependent-QMD chaining matches tinygrad's Blackwell path (`DEPENDENT_QMD0` with `SCHEDULE` + prefetch). The `CWD_MEMBAR` enums are identical in v03 and v05.

---

## 5. Build & Verification Commands

```sh
cd 00-engine
make TARGET=nvidia-gb20x                      # asm-llm-gpu-os fails on NASM 3.01, see below
make -C kernels/sm86/dense test-hello SASS_DEFINES=-DSASS_SM120
make -C kernels/sm86/dense/q4k SASS_DEFINES=-DSASS_SM120
kernels/sm86/dense/q4k/build/test_q4k_bench --gpu 0 --test-only --gguf Qwen3-4B-Q4_K_M.gguf
cd kernels/sm86/dense
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --long
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only sampling
python3 verify_gguf.py Qwen3-0.6B-Q8_0.gguf <llama.cpp>/build/bin --engine ../../../bin/asm-llm-gpu --only warp
objcopy -O binary --only-section=.rodata build/kernels_sm86.o /tmp/pack.bin
nvdisasm -b SM120 -raw /tmp/pack.bin > /dev/null
```

`verify_gguf.py` now accepts both one and two newlines after the echoed `llama-cli` prompt. llama.cpp `45b8962` prints one, and the old split raised `IndexError`.

### Live RTX 5090 Results

- **Static binaries:** `asm-llm-gpu`, `asm-llm-server`, `llm-asm`, `multi-arch`, `qwen35`: no `INTERP`, `GNU_STACK` `RW`. `asm-llm-gpu-os` does not build on NASM 3.01 (`pid1_gpu_os.asm:2398: indirect address displacements cannot be RIP-relative`), the same error `PORTING_SM89.md` records on NASM 2.16. Not caused by this port.
- **`nvdisasm -b SM120`:** 0 errors over the dense pack (16,848 slots). `tools/sass-toolchain/sass.py` does not know SM120 yet, so `make verify-sass TARGET=nvidia-gb20x` is not available.
- **`test_hello`:** 256/256 threads and the DMA roundtrip pass.
- **`q4k/test_q4k_bench --test-only`:** 33/33 pass against the FP64 CPU reference (25 synthetic, 8 real `Qwen3-4B-Q4_K_M` tensors). Decode GEMV errors match the RTX 3090 table in `q4k/README.md` (for example `k_matvec_q4_k` `max_abs` `0.000019` / `0.000031`).
- **`verify_gguf.py` on `Qwen3-0.6B-Q8_0`** (llama.cpp `45b8962` CPU build as reference): token parity with `llama-tokenize` (7 prompts); `"The capital of France is **Paris**."` token-identical to `llama-cli` in all four modes (`--kv-fp16`/`--kv-fp32`, batched/`--pp-serial`); incremental chat 3/3; needle at 4,115 and 8,210 tokens; seeded sampling; warp greedy prefix 32/32. 0 Xid.
- **`verify_gguf.py` on Q4_K_M:** `Qwen3-0.6B-Q4_K_M` passes parity, incremental, both needles and sampling. Its warp check stops at a greedy prefix below 32. `Qwen3-4B-Q4_K_M` passes sampling, and its batched parity check fails at token 5 (`Paris.` vs `**Paris**.`; `--pp-serial` matches). Across the five Q4_K splits from `llama-cli` (parity and warp prompts, batched and serial), the engine's token is llama.cpp's top-1 or top-2, with the top two 0.10 to 0.69 nats apart. In 4 of the 5 the engine picks `llama-server`'s top-1, which there disagrees with `llama-cli`: llama.cpp's batched and token-by-token paths split at the same token.
- **Determinism:** greedy token IDs over 64 tokens, `--kv-fp16`, on four prompts: the short and primes prompts from `kernels/sm86/dense/README.md`, a 41-token CPU-pipeline prompt, and a 779-token prompt (55 sentences; prefill chunks of 512 + 267). 10/10 batched + 2/2 `--pp-serial` runs identical (Q8_0). 8/8 + 2/2 on `Qwen3-0.6B-Q4_K_M` and `Qwen3-4B-Q4_K_M`.
- **Batched vs `--pp-serial`:** on 3 of those 4 prompts the greedy streams split at token 21, 0 and 26. At each split, llama.cpp's own top two candidates are 0.13, 0.03 and 0.02 nats apart, and batched picks llama's top-1 in 2 of 3. At the token-21 split, llama.cpp's CPU backend picks the batched token and its CUDA backend picks the serial one. These are near-ties between Q8 activations and FP32, not an SM120 fault. Not checked on an RTX 3090.
- **Against llama.cpp CUDA:** the `verify_gguf.py` parity and warp checks also pass with the `build-cuda` llama.cpp tools.

### Benchmarks

`asm-llm-gpu --kv-fp16 --bench-pp 512 --bench-tg 128`, two runs each (within 4%). Reference: llama.cpp `45b8962` CUDA build (`-DCMAKE_CUDA_ARCHITECTURES=120`), `llama-bench -ngl 99 -p 512 -n 128 -r 3`, same GPU.

| Model | `asm-llm-gpu` pp512 | llama.cpp pp512 | `asm-llm-gpu` tg128 | llama.cpp tg128 |
|---|---|---|---|---|
| `Qwen3-0.6B-Q8_0` | 21,055 / 21,818 | 68,518 ± 5,263 | 594.2 / 593.7 | 947.0 ± 2.2 |
| `Qwen3-0.6B-Q4_K_M` | 20,076 / 20,056 | 66,159 ± 5,882 | 487.0 / 487.0 | 1,024.0 ± 2.7 |
| `Qwen3-4B-Q4_K_M` | 10,122 / 10,125 | 22,785 ± 673 | 258.9 / 259.0 | 391.5 ± 0.5 |

On the RTX 3090 this engine beats llama.cpp CUDA. On the 5090 it is correct but slower: 30-44% of llama.cpp on pp512 and 48-66% on tg128. This port does not tune anything. Tile selectors and grid sizes still target 82 SMs (GB202 has 170), and the schedules are SM86 schedules with only the pads they need to be correct. The perf banner still reads "RTX 3090, pure SM86 SASS".

---

## 6. Remaining Work

1. `sass.py`: SM120 forms (URZ width, `BRA`, `VIMNMX`, `LDC`) and an SM120 latency model in `hazards.py`, so `make verify-sass TARGET=nvidia-gb20x` works.
2. `qwen35-moe` and `multi-arch` packs: same `SASS_DEFINES` route plus a latency audit.
3. Performance: retune tile selection and grids for 170 SMs, then profile decode against llama.cpp.
4. Bare-metal `baremetal/drivers/nvidia_gb20x/`: GSP-FMC boot, `0xCEC0`/`0xCAB5`, QMD v05_00.
