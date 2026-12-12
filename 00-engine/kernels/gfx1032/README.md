# AMD RDNA2 (`gfx1032`, RX 6600) — Linux-static engine

Pure x86-64 NASM driver over raw `amdkfd` ioctls plus hand-assembled RDNA2
kernels, and a dense Qwen3 inference engine on top of them. No libc,
libhsakmt, ROCr, or clang. `llvm-mc` is used only to check encodings.

```sh
make            # tests + build/asm-llm-rdna2 (static, ~65 KB), GPU only

make test-hello # queue smoke test on GPU 0 (./build/test_hello <index> for another)
make test-gemv  # Q8_0 GEMV: exact vs CPU, then bandwidth from VRAM and from RAM
make bench-bw   # GPU read bandwidth: VRAM vs GTT vs USERPTR
make verify-isa # hand-assembled bytes == llvm-mc -mcpu=gfx1032

build/asm-llm-rdna2 -m Qwen3-0.6B-Q8_0.gguf -p "The capital of France is" -n 32
```

## Engine

`asm-llm-rdna2` is the `sm86/dense` host (CLI, chat, GGUF loader, BPE
tokenizer) linked with this directory's `gpu_model.asm` in place of the
NVIDIA backend. One decode step is a pre-baked chain of `9 * layers + 5`
barrier-ordered AQL packets behind one doorbell write. The host writes only
`{token, pos, cos, sin}` to a GTT page per step and reads back the argmax.

Weights go to VRAM in a Q8_0 SoA layout (all quants, then all f16 scales).
GGUF's packed 34-byte blocks put half the blocks at `addr % 4 == 2`; dword
loads from there returned wrong data on this queue. The SoA copy also lets
each lane fetch a block with two 16-byte loads.

**VRAM budget.** Free VRAM is the smaller of KFD's `AVAILABLE_MEMORY` and
the card size minus the device-wide `mem_info_vram_used` (which includes the
desktop compositor), and 1 GiB of it is always left free. A model that does
not fit is refused with a message.

Kernels (`*_kernel.inc`, each checked byte-for-byte by `verify-isa`):

| Kernel | Work |
|---|---|
| `gemv_q8` | `y (+)= W x`, one wave per 4 rows, `v_cvt_f32_ubyte` + FMA, 218 GB/s on a 165 MB matrix |
| `embed` | token row from the SoA embedding |
| `rmsnorm` | one 256-thread group, LDS cross-wave sum |
| `qkrope` | per-head QK-RMSNorm, NeoX RoPE (host cos/sin), K/V append to the cache |
| `attn` | one q head per group: scores in LDS, softmax, `P·V` |
| `swiglu` | `silu(g) * u` with `v_exp_f32` / `v_rcp_f32` |
| `argmax` | two passes, lowest index wins ties |

### Verified (RX 6600, Qwen3-0.6B Q8_0, greedy)

- Token-for-token equal to a NumPy reference of the same GGUF: 8/8 tokens on
  "The capital of France is", 48/48 tokens after a 41-token prompt, 16/16
  after a 712-token prompt.
- 20/20 repeated runs identical.

| Placement | Decode | Prefill (serial) |
|---|---:|---:|
| all 28 layers on GPU | **225 tok/s** (short context), 155 tok/s at 712 tokens | 257 tok/s |

Verified on RX 6600 (`1002:73ff`, Navi 23, 28 CUs, 8 GiB), Linux 7.2, amdgpu/KFD 1.23:

```
[OK] KFD gpu_id=1955 gfx_target_version=100302 CUs=28 VRAM MiB=8176 AQL queue id=0
[PASS] M1: 256/256 work-items exact. out[0]=0x1000 out[last]=0x12fd
[PASS] M2: 65536/65536 work-items exact via VRAM. out[65535]=0x30ffd
```

No root is needed: `/dev/kfd` and `/dev/dri/renderD*` are world-accessible on Arch.


## Files

| File | Role |
|---|---|
| `kfd.asm` | Driver: topology scan, `ACQUIRE_VM`, shared CPU/GPU VA window, BO alloc/map, AQL queue, single dispatch or batched enqueue + one doorbell, signal wait |
| `gpu_model.asm` | Engine backend: GGUF → VRAM SoA upload, VRAM budget, decode chain, `gpu_forward` |
| `kfd_consts.inc` | `kfd_ioctl.h` ioctl numbers, struct offsets, AQL packet constants |
| `rdna2.inc` | NASM macros that emit RDNA2 machine code (SOPP/SOP1/SOP2/SMEM/VOP1/VOP2/VOPC/GLOBAL) and the 64-byte HSA kernel descriptor |
| `*_kernel.inc` / `*_kernel.s` | Hand-assembled kernels and their llvm-mc reference sources |
| `test_hello.asm` | M1 (GTT output) + M2 (VRAM output, GPU copy back) smoke test |
| `test_gemv.asm` | `gemv_q8` exactness (all rows of 4096×2048) + lm_head-shape bandwidth |
| `test_bw.asm` + `bw_kernel.inc` | Read bandwidth by placement: VRAM 219.7 GB/s, GTT/USERPTR 6.8 GB/s (PCIe 3.0 x8) |
| `MEMORY_PLAN.md` | llama.cpp-style RAM/VRAM placement plan built on the measured numbers |

## Queue bring-up notes (learned the hard way)

- Issue one amdgpu DRM ioctl on the render node (`AMDGPU_INFO`) **before** `ACQUIRE_VM`. DRM ioctls take a runtime-PM reference and wake the GPU; KFD's `ACQUIRE_VM`/`ALLOC`/`MAP` do not. Without it, a GPU that had autosuspended (or was left in a bad state by a process that died with a GPU fault) loses our first page-table updates, and the CP takes a "not present" fault (`CPF`, `PERMISSION_FAULTS 0x3`) on the rptr/wptr page as soon as the queue is mapped. ROCr gets this for free from libdrm's device init. Before the fix: 0–90 % pass depending on GPU state. After: 0 faults in 250+ runs, including runs right after a faulted ROCr process.
- `GET_PROCESS_APERTURES_NEW`: first pass `num_of_nodes = 0` to get the count. Any larger value returns `EINVAL`.
- The AQL ring and the EOP buffer must be mapped `EXECUTABLE`. The CP fetcher raises a no-execute fault (`PERMISSION_FAULTS 0x8`) otherwise.
- Fill `amd_queue_t` (the rptr/wptr page) like ROCr does. The CP microcode locates it from the rptr address through `read_dispatch_id_field_base_byte_offset` (+0x88). wptr sits at +0x38 and rptr at +0x80.
- Initialise every ring slot to an INVALID packet (header type 1). A zero header is a VENDOR_SPECIFIC packet.
- The CWSR area is `cwsr_size + ALIGN(CUs * 32 waves * 32 B, 64)`. The kernel checks the exact mapping size, `ctx_save_restore_size == cwsr_size` and `ctl_stack_size` against topology.
- The doorbell is the process's 8 KiB slice, mmapped from `/dev/kfd` at `doorbell_offset & ~8191`. Write the packet index to it after bumping `write_dispatch_id`.
- Keep the queue's rptr/wptr page (`amd_queue_t`) in a GTT BO, not USERPTR as ROCr does. Under memory pressure (an 8.7 GB GGUF in the page cache) the kernel moves or reclaims USERPTR pages, the mapping is dropped and the CP faults.
- **Never fill VRAM to the last few hundred MiB.** The desktop compositor (`kwin_wayland`) also submits work to this card even though the monitor hangs off the Intel iGPU. With 34–35 Qwen3-8B layers in VRAM (≈ 7.9 of 8 GiB), TTM evictions stalled kwin's gfx ring, the driver went through repeated ring and MODE1 resets ("VRAM is lost"), and our queue took CPF faults. Forcing evictions through debugfs (`amdgpu_evict_vram`) while a KFD queue ran froze the desktop entirely. The 1 GiB reserve and the device-wide usage check in the VRAM budget exist because of this.
- A USERPTR page that the GPU maps has to be write-faulted by the CPU first. Otherwise the GPU pins the shared zero page, and the first CPU store (COW) invalidates the mapping.

## Limits and next steps

- Greedy decoding only (`--temp 0`); the GPU top-k sampler is not ported yet.
- Q8_0 weights only; `gemv_q4_k` is next, then MoE with experts on the CPU (see `MEMORY_PLAN.md`).
- Prefill runs token by token; a batched GEMM would lift it well past 257 tok/s.
- Attention uses one workgroup per head, so long contexts lose speed (155 tok/s at 712 tokens). Splitting over positions is the fix.
- Bare-metal UEFI driver (PSP/SMU/MEC/SDMA firmware, GPUVM) behind `baremetal/hal/gpu_ops.inc`.
