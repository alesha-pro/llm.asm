# Qwen4-35B-A3B on AArch64 Linux

This single-sequence decoder reads the GSQ-RCO IQ3_XXS GGUF and its Q8_0
per-layer embedding (PLE) table. Use the matching pair below. The ngram file
is split 1 of 2 (zero-based). It supplies the last of 912 tensors.

## Build and check the input

Run these commands in this directory with GNU binutils, make and Python 3.
Set `MODEL_DIR` to the directory containing the first split and `ngram/`.

```sh
MAIN="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$MODEL_DIR/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
printf '%s  %s\n' \
  6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 "$MAIN" \
  537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e "$PLE" | sha256sum -c -
make MAIN="$MAIN" PLE="$PLE"
readelf -d build/qwen4
readelf -lW build/qwen4
```

Proceed only if both hashes match. The build reads the GGUF indices and
emits tensor descriptors. The static executable checks file sizes and
metadata fingerprints and maps both files read-only. Those checks cover
the layout. Use SHA-256 above to check the payload. Keep the files unchanged
while the process runs.

## Generate token IDs

Supply a positive output limit followed by decimal prompt IDs. The total
budget is 64 tokens including the prompt. The program writes one greedy ID
per line and stops after emitting an end token or reaching the limit.
Supply all template tokens explicitly. There is no automatic BOS.

```sh
# "The capital of France is" as raw text
./build/qwen4 "$MAIN" "$PLE" 1 760 6511 314 9338 369

# "27 + 15 = ? Answer with just the number." with reasoning effort off
./build/qwen4 "$MAIN" "$PLE" 8 \
  248045 8678 198 24342 286 4879 369 716 310 974 13 248046 198 \
  248045 846 198 17 22 478 220 16 20 283 907 21134 440 1066 279 1324 13 \
  248046 198 248045 74455 198 248068 248069
```

The first command emits 11751 (Paris). The chat command emits 19, 17 and
248046 (42 and end of message). The two answers check short prompts only.
Free continuations can diverge from llama.cpp. For example the raw prefix
`27 + 15 =` (17 22 478 220 16 20 283) produced 907 here and 220 with
llama.cpp b13171 on GB10.

## Use the GB10 output projection

The opt-in build targets PCI 10de:2e12. I tested it on Linux AArch64 with
4 KiB pages, NVIDIA open kernel module 580.178.04 and compute capability
12.1. Other driver ABIs and GPUs are untested. Run it as a regular user
with access to the NVIDIA device nodes. Add NASM to the build tools.

```sh
make GB10=1 MAIN="$MAIN" PLE="$PLE"
readelf -d build/qwen4-gb10
./build/qwen4-gb10 "$MAIN" "$PLE" 4 760
```

The four IDs are 2614, 1898, 4774 and 279. The backbone runs on one CPU
thread. The GPU computes all 248320 output logits. The CPU selects the
maximum from those scores. A device or submission failure stops decoding.

The build extracts the original `k_gemv_q6k_1w` from the SM120 assembly
pack. It leaves the upstream SM86-only GSQ host guard in place. The GB10
device reported compute class 0xCEC0, usermode class 0xC661 and RM SM
version 0x0A04. The launcher uses QMD v5 with SASS version 0xA4. A single
compute channel reads the input vector and unmodified Q6_K rows in chunks
of up to 1024 rows. It writes one score per row, then signals completion
before the CPU reuses the buffer.

This path allocates 1 MiB for the queue and USERD, 4 MiB for the error
notifier and 4 MiB for staging in shared system memory. These sizes omit
driver-managed storage. Each process owns its channel and exits after one
sequence. The code does not request a clock boost or change driver settings.

## Scope

The 40 backbone layers follow
[the upstream Qwen4 reference](../../kernels/gfx1032/tools/qwen4_ref.py).
The model uses four residual streams, PLE in block 1, 30 recurrent layers,
10 attention layers and eight routed experts plus a shared expert per layer.
All positions fit inside the 2048-token sparse attention selection limit.
This path skips the indexer and the optional next-token prediction block.
It has no server, batching, multimodal input or persistent session.

The CPU build uses FP32 activations and decodes the original mixed-quant
blocks as it computes each dot product. It links the existing ARM64 math,
attention and Linux syscall routines. The executable needs no shared
libraries. The IQ codebook license appears in `quant.inc`.

## Tests

```sh
python3 -B tests/test_loader.py "$MAIN" "$PLE"
python3 -B tests/test_ple.py
python3 -B tests/test_quant.py
make DUMP_LOGITS=1 MAIN="$MAIN" PLE="$PLE"
./build/qwen4-logits "$MAIN" "$PLE" 1 760 6511 314 9338 369 2>build/first.f32
test "$(wc -c <build/first.f32)" -eq 993280
```

The PLE test uses NumPy. The logits build writes all 248320 first-step
scores as little-endian float32 to standard error. To compare real weight
rows, set `GGML_BASE` to a local b13171 libggml-base.so for this test only.

```sh
python3 -B tests/test_quant.py --gguf "$MAIN" --oracle "$GGML_BASE"
```

On GB10, compare every first-step score for the same prefix. The largest
absolute difference from the ARM64 head was below 0.000005 across five
tested prompts. This test uses a tolerance of 0.0001 for the projection.

```sh
make GB10=1 DUMP_LOGITS=1 MAIN="$MAIN" PLE="$PLE"
./build/qwen4-gb10-logits "$MAIN" "$PLE" 1 760 6511 314 9338 369 2>build/gpu.f32
python3 - <<'PY'
import numpy as np
a, b = (np.fromfile("build/" + f + ".f32", "<f4") for f in ("first", "gpu"))
assert a.size == b.size == 248320
assert np.isfinite(a).all() and np.isfinite(b).all()
assert a.argmax() == b.argmax() == 11751
assert np.max(np.abs(a - b)) < 1e-4
PY
```

For a negative check, use strace on the test process. Its first two opens
map the model pair. Fail the third open (`/dev/nvidiactl`) and check that the
process emits no IDs.

```sh
rc=0
strace -o build/open.log -e trace=openat -e inject=openat:error=ENOENT:when=3 \
    ./build/qwen4-gb10 "$MAIN" "$PLE" 1 760 >build/rejected.ids || rc=$?
test "$rc" -eq 1 && test ! -s build/rejected.ids
grep '/dev/nvidiactl.*INJECTED' build/open.log
```
