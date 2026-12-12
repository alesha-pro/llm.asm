# `kernels/sm37/`: Kepler GK210 kernel pack (Tesla K80)

The GPU kernels for `TARGET=nvidia-gk210`, the Tesla K80.

**Status:** one kernel, `k_smoke` (`out[i] = i * 3 + base`), a smoke kernel for a first run on a K80. This target does not include inference kernels or a driver path. Nothing here has run on a K80.

| File | What it is |
| --- | --- |
| `sass_sm37.inc` | NASM macros that encode Kepler instructions, one per instruction form, plus the macros that lay out groups and control words |
| `kernels_sm37.asm` | The kernel pack: `sass_kernels_start`, one `k_*` symbol per kernel, `sass_kernels_end` |
| `test_sass_sm37.asm`, `test_sass_sm37.sass` | Every macro with edge-case operands, and the same code in the SASS toolchain's text format |
| `test_kernels_sm37.py` | The checks below |

## Build and check

Built with NASM only, like the SM86 pack. The checks run on the CPU and need no GPU:

```sh
make -C 00-engine TARGET=nvidia-gk210                      # the pack, and the host programs without AVX
make -C 00-engine TARGET=nvidia-gk210 verify-static verify-sse2
make -C 00-engine/kernels/sm37 test
make -C 00-engine TARGET=nvidia-gk210 verify-sass NVDISASM=/path/to/cuda-11.4/nvdisasm
```

The CPU-only helpers are `00-engine/bin/nvidia-gk210/asm-llm-server` and
`00-engine/bin/nvidia-gk210/llm-asm`. This profile does not build a GPU
engine or boot ISO. Its outputs and CLI object files are separate from
the default target.

- `make test` requires:
  - `k_smoke` to equal [`hello_sm37.sass`](../../tools/sass-toolchain/hello_sm37.sass), which the toolchain's tests hold to the bytes CUDA 11.4 `ptxas` emits;
  - the test source to assemble to the same bytes as its listing;
  - bad operands to stop NASM.
- `verify-sass` decodes the pack with [`tools/sass-toolchain`](../../tools/sass-toolchain) and reassembles it to the same bytes. With `NVDISASM` it also requires CUDA 11.4 `nvdisasm` to agree on every word.

## Writing kernels

Each instruction macro takes its operands, then the instruction's schedule byte, then an optional guard (`PRED_P0` to `PRED_PT`, `PRED_NP0` to `PRED_NP6`):

```nasm
k_example:
    K_MOV_C0   R1, 0x44, 0x30              ; MOV R1, c[0x0][0x44]
    K_S2R      R0, SR_TID_X, 0x28
    K_EXIT     0x2e, PRED_NP0              ; @!P0 EXIT
    K_END_KERNEL                           ; BRA to itself, then NOPs to the end of the group
```

- Code is in 64-byte groups: one control word, then seven instructions. The macros insert the control words; the source lists only instructions.
- A label at the start of a group names the group's address, which is how `ptxas` branches to a group's first instruction.
- End every kernel with `K_END_KERNEL`, and put `K_ALIGN 256` before each kernel after the first. `K_PACK_END` after `sass_kernels_end` stops the build if a group was left open.
- What the schedule bits mean has not been established (see the toolchain README). Until it has, copy the schedule bytes `ptxas` emits for equivalent code; `sm37_reference.ptx` in the toolchain is the place for such reference kernels.
- Add a macro for a new instruction form with its encoding from `kepler.py`. Add a line for it to both test files.
