# gfx1100 (RDNA3) ISA toolchain

Assemble and disassemble AMD RDNA3 (gfx1100) shader instructions in pure Python 3, with no external dependencies. The normative reference is AMD's *RDNA3 Shader Instruction Set Architecture* (February 2023); every field layout in `isa.py` was verified against its instruction-format tables and cross-checked against machine words captured from `llvm-mc -mcpu=gfx1100`.

## Use

Run these commands from this directory.

```sh
python3 -B -m unittest discover -s .          # golden-corpus round-trip tests
python3 -B isa.py golden.jsonl                # verify all 204 golden records
```

```python
import isa
isa.encode('v_add_f32_e64 v0, |v1|, -v2')   # -> little-endian bytes
isa.decode([0xd5030100, 0x42020501])        # -> 'v_add_f32_e64 v0, |v1|, -v2'
```

## Files

| File | Role |
| --- | --- |
| `isa.py` | Operand parser, encoder, and decoder for all 14 instruction formats (SOP1/SOP2/SOPC/SOPK/SOPP, SMEM, VOP1/VOP2/VOPC/VOP3/VOP3P, DS, MUBUF, FLAT). |
| `tables.py` | Opcode tables extracted from the ISA manual: mnemonic and operand specs per format. |
| `golden.jsonl` | 204-record verification corpus captured from `llvm-mc -mcpu=gfx1100`. Each record holds the canonical text, byte count, and the MSB-first hex machine word. |
| `test_toolchain.py` | Unit tests: full-corpus round-trip, format coverage, hand-verified machine words, literal-constant encoding. |

## Verification

Every golden record round-trips: decode the machine word to canonical text, re-encode, and require byte-identical output. The decoded text is also compared against the record's `canon`, the spelling `llvm-mc`/`llvm-objdump` prints. Checking only that `encode(decode(w)) == w` is not enough — a decoder and encoder that are wrong in the same way cancel out, and did: the FLAT store/load operand swap and a load destination read from `DATA` rather than `VDST` both survived until records with a non-zero destination register were added.

The corpus covers all 14 instruction formats, 64-bit register pairs, f16 half selectors, VOP3 `|abs|`/`-neg` modifiers, literal constants, WMMA register groups, and the llvm-mc alias spellings (`s_andn2`, `v_mul_legacy`, `buffer_load_sbyte`, ...).

FLAT global load and store spell their operands `vaddr, vdata`, but the roles swap between them and a load's destination is `VDST` (bits 63:56), not `DATA`:

```text
global_load_b64  v[8:9], v3, s[4:5]   -> VDST=8, ADDR=3, DATA=0
global_store_b64 v3, v[8:9], s[4:5]   -> ADDR=3, DATA=8, VDST=0
```

Stores also need opcodes 27/28/29 (`global_store_b64/b96/b128`); they were missing, which is why the corpus had no multi-register store to expose the swap.

## Instruction syntax

One instruction per line in llvm-mc gfx1100 syntax. Notable forms:

```text
s_mov_b32 s0, s1
s_load_b32 s0, s[2:3], 8            ; SMEM with immediate offset (or null / sN soffset)
v_add_f32_e64 v0, |v1|, -v2         ; VOP3 with abs/neg modifiers
v_cvt_f32_f16_e32 v0, v1.l          ; VOP1 f16 source: .l/.h selects the half from Src bit 7.
                                  ; Bare v1 is accepted and means .l (both encode Src0 = 1);
                                  ; .h encodes Src0 = 1 + 128. llvm-mc's own tolerance for
                                  ; the suffix varies by version - see kernels/gfx1032/verify_isa.sh
v_mov_b32_e32 v0, 0x12345678        ; literal constant (encoded in the following word)
buffer_load_b32 v0, off, s[4:7], s2 offset:8 slc
global_load_b64 v[0:1], v1, s[2:3]
ds_load_b32 v0, v1 offset:8
v_wmma_f32_16x16x16_f16 v[0:7], v[8:15], v[16:23], v[24:31]
s_waitcnt vmcnt(1) expcnt(7) lgkmcnt(1)
s_getreg_b32 s0, hwreg(HW_REG_MODE)
```