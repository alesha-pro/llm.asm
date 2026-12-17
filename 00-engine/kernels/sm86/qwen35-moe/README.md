# Qwen3.5 on SM86

This directory builds a static x86-64 Linux inference executable for single-file Qwen3.5 dense and sparse MoE GGUF v3 text models. The host uses NASM and Linux syscalls. The GPU kernels use hand-assembled SM86 instructions. Phase 07 supplies the NVIDIA driver transport, instruction definitions and shared math kernels. The build and runtime require no CUDA compiler, CUDA runtime or C library.

```sh
make
make verify DISASM=/usr/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 1 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 1 --kv-fp16 --max-seq 65536 --chat
build/qwen35 -m "$MODEL" --gpu 1 -p "Invent a flower name." -n 20 \
  --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 --repeat-penalty 1.1
```

On one RTX 3090 the 35B model averaged 5,609.52 tok/s at pp512 and 224.55 tok/s at tg64, compared with 5,111 and 154 tok/s for the pinned CUDA build. The 0.8B model averaged 28,936 tok/s at pp512.

The GPU ordinal follows PCI bus order. On the test rig, GPU 1 is the RTX 3090 at `0000:41:00.0`. NASM, GNU ld and awk build the executable. The verification target also uses binutils, Python 3 and `nvdisasm`. The same-device throughput, per-stage timings and numerical results are in [REPORT.md](REPORT.md).

## Inference

The loader uploads the native GGUF blocks and builds an aligned signed-byte view of supported Q8 layer weights once. Prefill processes up to 512 tokens per chunk. Dense Q8 projections use `IMMA.16832.S8.S8` with per-block activation scales. The dispatcher chooses 64x128, 64x64 or 16x16 split-K tiles according to the available work. The scaled shared-expert residual and small batches can use FP16 HMMA or GEMV.

A three-pass GPU router groups selected tokens into compact expert descriptors. For Q4_K Gate and Up, two groups of four warps share an activation tile, accumulate both projections in FP32 and combine their results with SwiGLU in shared memory. The grouped Q5_K Down kernel applies router weights. A separate scatter adds the outputs in rank order. Expert tiles with up to 16 assigned tokens use a narrower HMMA path.

Gated DeltaNet prefill keeps eight state columns per warp in registers. Convolution and recurrent state remain FP32. Full attention stores FP16 K and V by default. The 256-channel FP16 attention kernel evaluates complete aligned 16-query tiles with causal HMMA and online softmax. The vector path handles offsets and tails outside that geometry. Both apply the model's partial RoPE and sigmoid gate. For a single query at position 1,024 or later, eight CTAs split the FP16 cache across 32 warps per head, then merge their online softmax results.

Decode reuses a persistent on-device graph with a single submission per token. Compatible Q8 projections, routed Q4_K Gate and Up, and the Q6_K output head consume per-block Q8 activations with signed DP4A. The router preserves lower expert IDs on ties.

## Options

| Option | Behavior |
| --- | --- |
| `--kv-fp16`, `--kv-fp32` | Select the precision of the attention cache. FP16 is the default. |
| `--max-seq N` | Allocate up to 65,536 positions. The default is 4,096. If the attention cache does not fit, the error names the largest `--max-seq` that fits in the free VRAM. |
| `--prefill-chunk N` | Set the maximum prompt chunk from 1 to 512 tokens. |
| `--prefill-imma`, `--prefill-hmma` | Select the default packed Q8 path or the original floating-point projection path. |
| `--no-kq-gemm` | SM86/SM89: run K-quant projections on the previous kernels, without the int8 GEMMs and GEMVs on the stored GGUF blocks, the combined alpha and beta projection, or the Q8_1 copy from general-width norms. For comparisons. |
| `--temp T` | Zero selects device greedy argmax. Positive values enable sampling. |
| `--top-k K`, `--top-p P` | Keep the highest K logits, then the shortest prefix whose mass reaches P. Defaults are 40 and 1. K=0 includes the entire vocabulary. |
| `--seed N` | Repeat a sampling stream with a seed from 0 to 4,294,967,295. The unseeded sampler uses Linux `getrandom`. |
| `--repeat-penalty R` | Apply a positive sign-aware penalty once per distinct ID in the last 64 committed tokens, including the prompt. The default is 1. |

Chat accepts one user message per line. `/stats` prints the position, capacity, layer counts and allocated state bytes. `/clear` resets the conversation and recurrent state. `/quit` exits. The default template opens a reasoning block. `--no-think` closes it before generation. `--raw` accepts preformatted text and Qwen control tokens.

## Repeat a raw serving prompt

Build with `make BUILD=build/replay SASS_DEFINES=-DSERVE_REPLAY` and use
`--serve-abi`. An identical, nonempty BEGIN reuses the last prompt's token
IDs after an exact byte comparison. Temperature and generation limits are
read on every request. This saves tokenization only: the model still runs
prefill and READY reports zero cached KV tokens.

The process retains up to 128 KiB of raw prompt data. Use one process per
trust boundary. Run `python3 -B tests/test_serve_replay.py` without a GPU
to compare prefill IDs, encoder calls and reply bytes with the default path.

## Optional SM120 DeltaNet tails

Build with `make BUILD=build/wy-tail SASS_DEFINES="-DSASS_SM120 -DWY_MASK_TAIL"`
to keep WY prefill for eligible batches of at least 64 tokens that end
between 32-token records. For batches of 64–127 tokens, C2 resumes from the
WY state for 1–6 leftover rows; for 128–255 tokens it takes 1–9 rows.
Otherwise the last WY record masks missing rows. These cutoffs were measured
on an RTX 5060 Ti. The default build still uses C2 for the entire partial batch.

Run `make test-wy-tail` with NumPy and nvdisasm to check the assembled kernels
against the reference recurrence and verify the paired gate projection without a GPU.

## Two-row Q6_K projection (SM86/89)

Build with `-DQ4_BATCH_HEAD` to assemble `k_gemm_q6_k_q8_1_b2`.
It uses the Q6_K matvec parameter layout with flags set to zero.
Pass two contiguous Q8_1 activation rows and their scales, a shared Q6_K
matrix, and space for two contiguous FP32 result rows. The input width
must be divisible by 256. This adds the kernel only; single-request
dispatch is unchanged.

Check the output bounds and compare both rows bit for bit against separate
matvec launches, including a zero input in either slot:

```sh
make BUILD=pair SASS_DEFINES="-DQ4_MIXED -DQ4_BATCH_HEAD" verify
nm -n pair/kernels.o > pair/syms
python3 -B tests/check_batch_head.py pair
```

## Diagnostics

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 1 --input-ids prompt.u32 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --input-ids response.u32 --detokenize
build/qwen35 -m "$MODEL" --gpu 1 --bench
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 1 --kv-fp16 --long-tokens 8192
python3 tests/test_sampling.py build/qwen35 "$MODEL" --gpu 1
make test-long-prefill MODEL="$MODEL" GPU=1 [PLE="$PLE"]
make SASS_DEFINES=-DSASS_SM120 test-mtp MODEL="$QWEN4" PLE="$PLE" GPU=1
```

`--tokenize` emits decimal IDs. Token-ID files use little-endian unsigned 32-bit integers. `--tokens` prints generated IDs and `--dump-logits` writes the final full-vocabulary FP32 vector. Tokenization and detokenization run on the host. `--bench` times prompt processing at 128 and 512 tokens and generation at 64 and 128 tokens after warmup. The report includes the commands for hardware timestamps and pinned CUDA reference checks.

## Qwen4 resident prompt checkpoint

Build with `make BUILD=build/prefix SASS_DEFINES=-DSERVE_PREFIX` and launch
`build/prefix/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --serve-abi`.
The last successful BEGIN owns one checkpoint. NEXT and CANCEL preserve it.
READY reports the reused token count. An identical prompt skips prefill;
an extension reuses the previous prompt only if it ended at a prefill chunk
boundary. Other inputs take the cold path to preserve reduction order.

The checkpoint keeps the original KV rows in place. It requires an extra
`nlinear * (conv_bytes + ssm_bytes) + 40 * hc_dim` bytes of VRAM before
allocator rounding for DeltaNet, PLE history and the final residual.
Allocation failure disables reuse. The engine still runs the head on a hit.
Use one process per trust boundary: timings and cached counts reveal reuse.

Run the controller test without a GPU:

```sh
mkdir -p build
nasm -Werror -felf64 -I./ tests/test_serve_prefix.asm -o build/prefix-test.o
ld -z noexecstack build/prefix-test.o -o build/prefix-test
build/prefix-test
```

For hardware verification, send the same greedy BEGIN twice in one process,
consuming NEXT through END each time. Check the second READY for a full hit
and compare every TOKEN frame with a stock cold run using identical MTP,
context and prefill options.

## Continuous batching for Qwen4

Build with `-DQ4_MIXED`. A trusted parent drives two private histories by
default. On SM86/89 choose `--slots 2`, `4`, `8` or `16` at startup.
SM120 and builds with `-DQ4_BATCH_HEAD` accept only two slots.
Slot mode disables MTP and requires greedy decoding.

```sh
make BUILD=multi SASS_DEFINES="-DQ4_MIXED -DQ4_HTTP" verify
multi/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16 \
  --max-seq 2048 --slot-stream --slots 16 -n 32 --slot-trace
```

Each STEP advances every decoding slot by one token and processes at
most --prefill-chunk prompt tokens in total (default 512). Whole prompt
chunks that do not fit wait until the next STEP, starting with the first
deferred slot. SM86/89 links consecutive decode graphs in scheduler order and
waits for the last argmax. Layers run in sequence and share scratch.
The model weights are shared. Each slot owns its recurrent state, KV,
PLE history, and decode graph. VRAM grows linearly with configured slots,
even when idle: full KV per slot costs 2 × attention layers × max-seq ×
KV width × bytes per element (2 for FP16, 4 for FP32), before alignment.
On the host the 16-slot build reserves 4 MiB of .bss for prompt IDs and
another 4 MiB with SERVE_REPLAY for raw prompts (8 MiB total).

`--slot-trace` writes one line to stderr after each STEP. For example,
`Q4_SLOTS completed slots=16 prefill=00 decode=16 chain=16` reports 16
completed decode rows in one submission. `chain` is the largest linked
group that completed in that STEP, or zero for unlinked work.

Add `-DSERVE_REPLAY` to skip tokenization and the ID copy when BEGIN
repeats the last admitted prompt byte for byte in the same slot. This
retains up to 256 KiB of raw bytes per slot. Use one process per trust
boundary. Context limits are rechecked and model state is reset even
on a hit. Run `make test-slot-replay` without a GPU to check cancellation,
slot reuse and context overflow through the slot HTTP protocol.

With the demand-backed KV implementation installed, add `-DPAGED_KV` to
map each slot independently as its context grows. Each slot retains its
own mappings on cancellation. When `kv_cover.inc` is present, `make test-slots`
also checks K and V addresses as 16 slots grow in different orders.

Write little-endian u32 triples (operation, zero-based slot, payload length).
Use a slot below the configured count for every command, including STEP.
BEGIN (1) admits a free slot with UTF-8 prompt bytes. STEP (2) runs
one scheduler round. CANCEL (3) releases one. Only BEGIN takes a payload.
Graph initialization caps max-seq at 65,536. Admission also checks the
65,536-ID slot capacity and requires prompt plus generation to fit max-seq.
A rejected command emits (0xfffffffe, requested slot) before the normal
live mask. The engine consumes the declared payload and keeps active
requests intact. Truncated frames and transport failures remain fatal.
Read (slot, token ID) u32 pairs through (0xffffffff, live mask) at startup
and after every command. Bit `i` marks slot `i` as live. Match tokens by slot
ID regardless of reply order. Drain each reply before sending another command.
Close stdin to exit.

Run `make test-slots` for the CPU fixture. For real weights run
`python3 tests/test_slot_stream.py multi/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 --no-think --kv-fp16`.

Add `-DQ4_HTTP` to enable a piece stream with per-request limits for
a local serving process. No HTTP server is required to use the protocol.

The parent supplies `--slot-http --no-think`. A custom parent can set
`--slots` as above. The bundled HTTP server drives two slots.
The separate `--slot-stream` protocol still returns token IDs.
Slot HTTP uses little-endian (operation, slot, byte count) u32 triples.
BEGIN (1) adds a u32 generation limit (1 to 2048) followed by the counted prompt.
STEP (2) runs one scheduler round; CANCEL (3) releases one. Both have
zero byte count. Replies reuse the 16-byte header from engine ABI v1:
TOKEN has the slot index as ID and one decoded piece as payload.
An ACK at startup and after each command carries the live bitmask as ID.
Only BEGIN ACK has a payload: u32 prompt tokens, zero for any rejected
BEGIN (including context overflow). Other invalid commands send an empty
ERROR with the requested slot as ID before ACK.
The parent waits for ACK before issuing another command.

### Batch the Qwen4 output head on SM86 and SM89

With the two-row Q6_K kernel installed, add `-DQ4_BATCH_HEAD` to `-DQ4_MIXED` for greedy slot streams with a Q6_K
output matrix, width divisible by 256, and default Q8_1 activation quantization.
Other heads and `--prefill-hmma` keep the original chained graphs.

Each slot runs its own layers and final hyper-connection read. Position, KV,
DeltaNet and PLE histories stay private. Two decode rows share one quantizer
launch and one projection. Each warp unpacks a weight block once for both
dot products. Separate argmax reductions write the two slot IDs. Single rows
and mixed prefill rounds use the original projection.

Compare IDs and live masks on a Linux GPU with a Q6_K head, such as
Qwen4-35B-A3B UD-IQ4_XS. The test also checks that stderr reports exactly
one completed batch. Omit `-DQ4_BATCH_TRACE` for timing runs.

```sh
make BUILD=pair SASS_DEFINES="-DQ4_MIXED -DQ4_BATCH_HEAD -DQ4_BATCH_TRACE"
make BUILD=mixed SASS_DEFINES=-DQ4_MIXED
python3 -B tests/test_slot_stream.py compare-heads mixed/qwen35 pair/qwen35 \
  -m main.gguf --ple-gguf ple.gguf --gpu 0 --no-think --kv-fp16
```

## Reusable KV blocks (SM86/89)

Build with `make BUILD=blocks SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS"`
and run `--slot-stream --slots 16 --kv-fp16 --no-think`. The allocator
uses the same slot limit as the scheduler. For single-request use,
disable MTP with `--no-mtp`. This allocator is exclusive with `PAGED_KV`.

Each 256-token block holds both planes of every attention layer. A stable
per-slot table allows the decode graph to follow noncontiguous blocks.
One-block prefill can still use flash attention. Longer prefill uses the
per-query kernel. A finished or canceled request returns all its blocks
to the process pool after the last fence. Live requests never share blocks.
Before reporting ready, the slot server allocates
`slots * ceil(max_seq / 256)` blocks. Set e.g. `-DQ4_POOL_BLOCKS=64` to
cap this pool below full capacity. Each block costs
`256 * 2 * kvwidth * attention_layers * bytes_per_element` bytes.
The default trades memory for guaranteed capacity. A mapping failure
exits at startup; no GPU allocation is attempted by block admission.
The pool retains the reserved blocks until process exit.

In slot mode BEGIN reserves enough blocks for prompt tokens plus the
generation limit minus one (the final output is never fed back). A failed
reservation rejects only that BEGIN before touching the table or free list:
the stream error or zero-count HTTP ACK leaves the live mask unchanged.
A generous limit can reserve more memory than an early stop needs.
Standalone inference still grows on demand and exits on allocation failure.

Run `make test-kv-blocks` for allocation, pool exhaustion, retry and peer isolation.
To exercise the same pressure on a Qwen4 GPU, cap the process at two blocks.
The test rejects a two-block peer while slot 0 is live, then admits and reuses
the remaining block for a smaller prompt.

```sh
make BUILD=cap SASS_DEFINES="-DQ4_MIXED -DQ4_BLOCKS -DQ4_POOL_BLOCKS=2"
python3 tests/test_slot_stream.py check-pool ./cap/qwen35 -m "$MODEL" \
  --ple-gguf "$PLE" --gpu 0 --kv-fp16 --no-think --slots 2 --max-seq 1024
```

For prefill cost compare `--bench --no-mtp --prefill-chunk 512` on the same
model and GPU with and without Q4_BLOCKS. The pp128 case fits in one block;
pp512 crosses the boundary and uses the per-query path.
For shuffled GPU addresses, build a default and an enabled directory with
`make verify`, save `nm -n kernels.o > syms` in each, then run
`python3 -B tests/test_blocks.py default blocks`.
