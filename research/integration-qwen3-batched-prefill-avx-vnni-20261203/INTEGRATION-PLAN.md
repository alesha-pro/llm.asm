# Integration plan: batched prefill (#98) + AVX-VNNI 256-bit (#99) on #107

Date: 2026-12-03

Target base: upstream main, commit 2e5203d79786854dc5388ff23b22050958cd31f4 (includes paged-KV PR #107).
Working branch: integration/qwen3-batched-prefill-avx-vnni-2026-12-03.

## Objective

Integrate useful changes from upstream PR #98 and our PR #99 without losing #107 paged/lazy KV-cache. Preserve AVX-512-VNNI where supported, 256-bit AVX-VNNI for CPUs such as Intel i7-12650H, and AVX2 fallback. Do not rewrite or close either source PR.

## Verified ancestry and scope

- #98 head c21ea304fca44a1926e48216f0fc6cdd695007b8: 5 commits ahead of merge base and 25 behind current main.
- #99 head 84518d9d677d013f4d551ad5aa9d21859202d0c7: 22 commits ahead of merge base and 25 behind current main.
- Both branches diverged from merge base cb3d23cc96f0e5e1274bc9c92691125b34b912f4.
- Current main includes #107 paged KV. Its kv_reserve allocates fresh blocks using lazy sys_mmap_anon; #98 instead calls sys_mmap_anon_populate for fresh blocks. Do not reintroduce the populate call.
- Current main already has a batched-prefill foundation in shared/transformer.asm, but lacks the #98 q8b_prep_slot path in shared/matmul.asm. Port missing optimizations, not the entire old transformer file.
- #98 changes 15 files; #99 changes 7 files. Direct overlap: Makefile, shared/matmul.asm, shared/threads.asm. shared/transformer.asm and shared/constants.inc require reconciliation with #107.

## File-by-file integration matrix

| File | Source | Integration decision |
|---|---|---|
| shared/transformer.asm | #98 + #107 | Port only missing batched-prefill and blocked-attention improvements. Keep #107 paged KV, lazy block allocation, block recycling and KV layout. Replace any #98 MAP_POPULATE use for KV or large scratch with lazy mappings where safe. |
| shared/constants.inc | #98 + #107 | Preserve current #107 KV block geometry and offsets. Add only missing batch/scratch constants; verify no offset collision and keep CTX_SIZE consistent. |
| shared/matmul.asm | #98 + #99 | Combine #98 batched activation quantization / AVX-512-VNNI kernel with #99 AVX-VNNI 256-bit kernel and detector. Use independent feature guards and deterministic dispatch; AVX2 remains fallback. |
| shared/threads.asm | #98 + #99 | Preserve #98 dynamic thread-pool scheduling. Initialize #99 CPU feature detection once before worker creation; preserve caller-saved registers. |
| Makefile | #98 + #99 | Keep AVX-512 and 256-bit AVX-VNNI build controls independent. Isolate test flags and put test build products under $(BUILD). |
| 02-baremetal-os/boot.asm | #98 | Guard CPUID leaf 0xD and AVX-512 state setup with max-leaf and AVX512F checks. |
| 02-baremetal-os/smp.asm | #98 | Port dynamic thread-pool behavior; ensure bare-metal initialization of both SIMD detectors. |
| tests/kernels/matmul_vnni.c | #98 | Correct stale N upper bound from 32 to PREFILL_BATCH_MAX (128), retaining input validation. |
| 01-qwen3-inference/test_math.asm, scripts/test_math.py | #99 | Retain AVX2/VNNI differential checks and require detector selection on capable hardware. |
| shared/isa.inc | #99 | Retain independent AVX_VNNI compile-time control. |
| .github/workflows/ci.yml | #99 | Retain AVX1 fallback and SSE2 bare-metal compatibility builds. |
| Documentation files | #98 + #99 | Port accurate descriptions after code and tests are settled. |

## Memory-safety requirements

1. Never restore #98's eager sys_mmap_anon_populate call for all KV blocks. Current #107 uses lazy sys_mmap_anon; keep it.
2. Review #98 attn_scrq and CTX_BB_SCR allocations. They currently use sys_mmap_anon_populate on Linux and scale with context length (and thread count for SCRQ). Prefer lazy anonymous mappings unless a measured correctness requirement proves otherwise.
3. Initialize every separately mapped CTX_BB_* pointer to zero before allocation.
4. Release separately mapped batch/scratch buffers in model_free, avoiding double-unmap of arena-backed allocations.
5. Size per-thread scratch from actual tp_n_threads, not MAX_THREADS.
6. Preserve #107 block table bounds, free-list semantics, and zero-before-reuse behavior.

## SIMD requirements

- AVX-512-VNNI requires CPUID max basic leaf >= 7, AVX512F, OSXSAVE, and XCR0 enabling XMM/YMM/opmask/ZMM state; query subleaf 0xD only when max leaf permits it.
- 256-bit AVX-VNNI requires CPUID max basic leaf >= 7, OSXSAVE, AVX, XCR0 XMM/YMM state, and CPUID.7.1:EAX[4].
- Keep the two kernels and feature flags distinct. A CPU without AVX-512 must still reach the 256-bit VEX AVX-VNNI kernel.
- The MSI i7-12650H supports AVX2 + AVX-VNNI, not AVX-512-VNNI; #99's 256-bit route is the relevant hardware path there.

## Validation gates

1. Static audit: no MAP_POPULATE for full-context KV or context-sized scratch; all separately mapped pointers initialized and freed exactly once.
2. Build matrix: default AVX2, AVX-VNNI enabled, AVX-VNNI disabled, AVX1 fallback, SSE2 bare-metal.
3. Unit tests: Q8 v1/v2 AVX2-vs-256-bit-VNNI differential; #98 VNNI kernel N values through 128; tails and odd batch sizes.
4. Runtime tests: batch prefill output parity; paged KV reserve/trim/reuse; contexts 512/4096/long context under constrained memory.
5. Hardware: MSI validates AVX-VNNI 256-bit selection and no AVX-512 instructions. A machine with AVX-512 is required to validate the #98 512-bit path at runtime.
6. Performance: report prefill and decode separately; compare batch prefill against current main and compare AVX2 vs AVX-VNNI 256-bit. Do not infer end-to-end speed from kernel microbenchmarks.

## Status

- [x] Created isolated integration branch from current upstream main commit.
- [x] Audited PR ancestry and changed-file overlap.
- [x] Confirmed current main already has lazy paged-KV allocation; #98 populate call must not be carried over.
- [ ] Port #98 batched quantization / attention improvements.
- [ ] Integrate #99 256-bit AVX-VNNI path with #98 dispatch.
- [ ] Resolve memory lifecycle and CPUID hardening.
- [ ] Run GitHub CI and request minimal MSI validation.