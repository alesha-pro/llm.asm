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
Free continuations can diverge from llama.cpp. The raw prefix
`27 + 15 =` (17 22 478 220 16 20 283) produced 907 with FP32 inputs.
The optional DP4A build and llama.cpp b13171 on GB10 both produced 220.

## Run the backbone on GB10

The opt-in build targets PCI 10de:2e12. I tested it on Linux AArch64 with
4 KiB pages, NVIDIA open kernel module 580.178.04 and compute capability
12.1. Other driver ABIs and GPUs are untested. Run it as a regular user
with access to the NVIDIA device nodes. Add NASM to the build tools.

```sh
make GB10=1 MAIN="$MAIN" PLE="$PLE"
readelf -d build/qwen4-gb10
./build/qwen4-gb10 "$MAIN" "$PLE" 4 760
```

The four IDs are 2614, 1898, 4774 and 279. Use the same executable for
the chat command above. A device, allocation or submission failure stops
decoding, including during prompt processing.

All 40 blocks use the GB10. It runs the matrix-vector products for PLE,
the four residual streams, attention, the recurrent projections, routing,
the eight selected experts and the shared expert. It also updates the
30 recurrent states, computes the 10 gated attention outputs, and produces
all 248320 final logits. The ARM64 thread still performs token and PLE
lookups, convolution, normalization, RoPE, mixing, top-k selection, the
shared expert's scalar gate, pointwise operations and greedy selection.

The build reuses the SM120 SASS macros and kernels from qwen35-moe. The
default IQ kernels consume the original blocks and FP32 inputs. They use the
same fixed lookup tables as the ARM64 decoder. In the default build,
one launch computes the gate and up projections for all eight selected
experts. While the GPU works, the CPU stages their down weights. It waits
for completion before it reuses the input, output or address table.
The down projection uses a second launch and preserves expert order.

During prefill the GB10 build groups up to eight prompt positions at
a time. It runs each layer across the group and uses the second grid
dimension for the two Q8_0 projections that mix the residual streams.
Within each layer the convolution, recurrent and attention states
advance in token order. The final prompt position and each generated
token use the single-position path.

The upstream SM86 host guard stays in place. The GB10 reported compute
class 0xCEC0, usermode class 0xC661 and RM SM version 0x0A04. The launcher
uses QMD v5 and SASS version 0xA4 on a single compute channel.

The Linux process maps both input files read-only. By default it copies
each matrix or selected expert into coherent shared memory on first
use, preserving every quantized byte. Later steps reuse the copy. The cache
grows with expert coverage and has a 16 GiB allocation limit. Allow
additional space for the file mappings, state, the 9 MiB channel
buffers and driver allocations. The cache belongs to one sequence
and is released on exit. No clock or driver settings change.

## Optional DP4A build on GB10

Build this variant alongside the FP32-input decoder. They use separate
object directories and executables.

```sh
make GB10=1 RESIDENT=1 MAIN="$MAIN" PLE="$PLE"
python3 -B tests/test_gb10.py "$MAIN" "$PLE" --build build --resident
./build/qwen4-gb10-resident "$MAIN" "$PLE" 4 760
./build/qwen4-gb10-resident "$MAIN" "$PLE" 24 760

# Allow enough free unified memory to pin the entire main file.
./build/qwen4-gb10-resident --preload "$MAIN" "$PLE" 24 760
```

Without `--preload` the cache grows as the router selects experts.
With `--preload` the driver registers the read-only pages of the main
GGUF in chunks of at most 64 MiB. It maps them into a contiguous GPU
address range before the first step. This pins about 14.47 GiB for this
file and avoids a second copy of the weights. The CPU still reads the
separate PLE table on demand. Both modes preserve the original weight
bytes, limit the weight cache to 16 GiB and accept at most 64 tokens
including the prompt.

The mapping uses the NVIDIA R580 Linux OS descriptor and UVM interfaces
on a 4 KiB page system. Check available memory before running it. Keep
both files unchanged until the process exits. A failed registration stops
inference. Start a new process to retry or load another model after the
first weights have been cached.

For DP4A, each group of 32 activation values shares an FP32 scale equal
to its largest absolute value divided by 127. The kernels use signed
8-bit dot products and accumulate scaled results in FP32. The ARM64
thread packs inputs for Q8_0, IQ3_S and IQ4_XS. The GPU also packs the
results of the fused activation kernels consumed by Q8_0 and IQ3_S.

The resident launcher submits up to five kernels in order. Each kernel
has its own QMD and argument buffer. Only the last signals completion
to the CPU. The GPU reuses a 48 KiB buffer for intermediate results.

* One submission runs the routed experts' gate and up projections,
  SwiGLU with activation packing, and the down projection.
* Three kernels run the hyper-connection projections, SiLU, and weighted
  stream reduction for up to eight prompt positions. During decode the
  feed-forward block adds two kernels to the same submission. The first
  computes the shared gate and up projections and the router scores in
  one grid. The second computes the shared down projection.
* The mixer combines projections with common inputs, including attention
  Q, K, and V. During prefill, the GPU processes up to four independent
  input projections per submission. The mixer then updates the state in
  token order.

Rounding activations can change the selected experts, scores and output
IDs. Use the default build for FP32 inputs. The resident hardware test
rounds the CPU reference inputs for these dot products independently.
Its tolerance measures kernel arithmetic after rounding. For a whole
model comparison build with `GB10=1 RESIDENT=1 DUMP_LOGITS=1` and compare
the first-step scores from `build/qwen4-gb10-resident-logits` separately.
The score tolerance in Tests applies only to the default GB10 build.

## Scope

The 40 backbone layers follow
[the upstream Qwen4 reference](../../kernels/gfx1032/tools/qwen4_ref.py).
The model uses four residual streams, PLE in block 1, 30 recurrent layers,
10 attention layers and eight routed experts plus a shared expert per layer.
All positions fit inside the 2048-token sparse attention selection limit.
This path skips the indexer and the optional next-token prediction block.
It has no server, multi-sequence batching, multimodal input or persistent
session.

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

On GB10, first run the matrix checks. The test compares 64 real rows
per shape with ARM64 and repeats each matrix call. It checks all 13 weight
types and the eight-expert dispatch against individual expert calls for
all 40 layers. It compares the combined gate and up projections with
separate launches and checks batches of 2 to 8 positions against
single-position calls byte for byte. It also checks invalid parameters.
With `--resident`, the test compares mixer batches of one to four positions
against individual projections in all 40 layers. It compares the five-kernel
submission with separate groups of three and two kernels. It also checks
that invalid batches leave the output buffers untouched. This test uses GNU
`objcopy` to expose private symbols in a temporary copy of `graph.o`.

Next compare all first-step scores for the same prefix on both builds.
The tolerance below is specific to this short prompt and these two
assembly builds.

```sh
make GB10=1 MAIN="$MAIN" PLE="$PLE"
python3 -B tests/test_gb10.py "$MAIN" "$PLE" --build build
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
