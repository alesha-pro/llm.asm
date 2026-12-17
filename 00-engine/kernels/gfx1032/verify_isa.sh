#!/usr/bin/env bash
# Check every hand-assembled RDNA kernel against llvm-mc: the code bytes that
# follow each kernel descriptor must equal llvm-mc's encoding of the .s source.
#
# One field is exempt on every target: src2 (bits 18-26 of the second dword) of
# two-source VOP3 opcodes (v_cmp*_e64 / v_cmpx*_e64, v_mul_f32_e64,
# v_readlane_b32). They have no third operand, so the hardware ignores it, and
# llvm-mc has changed what it writes there: LLVM 23 writes 0x80 (inline 0, what
# rdna2.inc emits), LLVM 18/21 write 0.
#
# Two more things depend on what the installed llvm-mc actually does, so both are
# probed at run time rather than assumed from the target or the version:
#   * src1 of v_cvt_f32_f16_e64 (so bits 9-26, not just 18-26). The opcode takes
#     one operand and so ignores both fields, and llvm-mc -mcpu=gfx1100 fills them
#     with 0x80 (inline 0) where rdna3.inc leaves 0. llvm-mc 18 and 20 write 0 on
#     every target, so there the exemption is never armed and RDNA2 and RDNA4 keep
#     checking exactly the bits they checked before.
#   * the f16 half selector of v_cvt_f32_f16, which RDNA3 and RDNA4 read from bit
#     7 of the Src field. llvm-mc 18 and 20 accept the bare RDNA2 spelling on all
#     three targets and reject ".l"; llvm-mc 23 is the exact opposite. Both
#     spellings encode the same bytes, so ../gfx1100/reference.awk runs only when
#     this llvm-mc refuses the bare spelling (see NEEDS_L below).
# Every other bit must match exactly, whatever the llvm-mc version.
set -euo pipefail
# Also used for gfx1100 and gfx1201 (see ../gfx1100/Makefile): KDIR = the directory with the .s references and the
# target's own .inc files, INC_DIR = where the .inc of kernels it shares with gfx1032 live, MACROS = the
# ISA macro file. The defaults check gfx1032 exactly as before. Tool names can be overridden (e.g. llvm-mc-18).
# SHARED_REFS = more kernels to check. One without a .s of its own in KDIR uses INC_DIR's .s: llvm-mc accepts the
# RDNA2 mnemonics for gfx1100.
cd "${KDIR:-$(dirname "$0")}"
MCPU=${MCPU:-gfx1032}
MACROS=${MACROS:-rdna2.inc}
INC_DIR=${INC_DIR:-}
NASM=${NASM:-nasm}
LLVM_MC=${LLVM_MC:-llvm-mc}
LLVM_OBJCOPY=${LLVM_OBJCOPY:-llvm-objcopy}
LLVM_OBJDUMP=${LLVM_OBJDUMP:-llvm-objdump}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0

# Does this llvm-mc insist on the explicit f16 half selector on a VGPR source?
# RDNA3/RDNA4 read it from bit 7 of the Src field, and some llvm-mc versions
# therefore refuse the bare RDNA2 spelling while others reject the suffix
# outright (llvm-mc 20 accepts bare on gfx1030/gfx1100/gfx1201 and rejects ".l";
# llvm-mc 23 is the exact opposite). Both spellings encode the same bytes, so
# probe the tool instead of guessing its version, and only rewrite the reference
# when the bare spelling actually fails.
printf '.text\nv_cvt_f32_f16 v77, v57\n' > "$tmp/probe.s"
if "$LLVM_MC" -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
        -filetype=obj -o "$tmp/probe.o" "$tmp/probe.s" 2>/dev/null; then
    NEEDS_L=0
else
    NEEDS_L=1
fi

# Does this llvm-mc fill the unused src1/src2 of the one-operand
# v_cvt_f32_f16_e64 with inline 0 (0x80) instead of 0? rdna3.inc leaves both 0,
# so when the tool writes 0x80 those two fields have to be exempted. llvm-mc 20
# writes 0 on every target; llvm-mc 23 writes 0x80 on gfx1100. Probe the bytes
# rather than the version so each target keeps checking every bit it can.
# Probe with whichever half spelling this llvm-mc accepts, for the same reason.
if [ "$NEEDS_L" = 1 ]; then
    printf '.text\nv_cvt_f32_f16_e64 v77, v57.l\n' > "$tmp/probe64.s"
else
    printf '.text\nv_cvt_f32_f16_e64 v77, v57\n' > "$tmp/probe64.s"
fi
MASK_CVTF16=0
if "$LLVM_MC" -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
        -filetype=obj -o "$tmp/probe64.o" "$tmp/probe64.s" 2>/dev/null \
   && "$LLVM_OBJCOPY" -O binary --only-section=.text "$tmp/probe64.o" "$tmp/probe64.bin"; then
    # dword 1 of the instruction, src1 = bits 9-17, src2 = bits 18-26.
    MASK_CVTF16=$(python3 -c '
import sys
b = open(sys.argv[1], "rb").read()[4:8]
w = int.from_bytes(b, "little")
print(1 if (w >> 9) & (0x1FF | 0x1FF << 9) else 0)' "$tmp/probe64.bin")
fi
# stdin: llvm-objdump -d of the reference; argv: nasm hex, llvm-mc hex, and
# MASK_CVTF16 - 1 to also exempt v_cvt_f32_f16_e64's src1, 0 to check it.
# Exit 0 if they are equal once the unused source fields listed above are cleared.
# In the second dword, src1 is bits 9-17 and src2 is bits 18-26.
masked_equal='
import re, sys
got, ref = bytearray.fromhex(sys.argv[1]), bytearray.fromhex(sys.argv[2])
cvtf16 = sys.argv[3] == "1"
if len(got) != len(ref):
    sys.exit(1)
SRC1, SRC2 = 0x1FF << 9, 0x1FF << 18
for line in sys.stdin:
    m = re.match(r"\s*(v_cmpx?_\w+_e64|v_mul_f32_e64|v_readlane_b32"
                 + (r"|v_cvt_f32_f16_e64" if cvtf16 else "") + r")\b"
                 r".*//\s*([0-9A-Fa-f]+):", line)
    if not m:
        continue
    # A one-source opcode ignores both src1 and src2; a two-source one ignores only src2.
    mask = SRC1 | SRC2 if m.group(1) == "v_cvt_f32_f16_e64" else SRC2
    o = int(m.group(2), 16) + 4
    for b in (got, ref):
        w = int.from_bytes(b[o:o + 4], "little") & ~mask & 0xFFFFFFFF
        b[o:o + 4] = w.to_bytes(4, "little")
sys.exit(got != ref)
'
incs=(*_kernel.inc)
if [ -n "$INC_DIR" ]; then
    for s in *_kernel.s; do [ -f "${s%.s}.inc" ] || incs+=("$INC_DIR/${s%.s}.inc"); done
    for k in ${SHARED_REFS:-}; do [ -f "$k.s" ] || incs+=("$INC_DIR/$k.inc"); done
fi
for inc in "${incs[@]}"; do
    base=$(basename "${inc%.inc}")
    ref="$base.s"
    [ -f "$ref" ] || ref="$INC_DIR/$base.s"
    [ -f "$ref" ] || { echo "[SKIP] $inc (no $base.s)"; continue; }
    printf 'bits 64\n%%include "%s"\n%%include "%s"\n' "$MACROS" "$inc" > "$tmp/w.asm"
    "$NASM" -f bin -I. -o "$tmp/w.bin" "$tmp/w.asm"
    if [ "$MCPU" = gfx1201 ]; then
        awk -f ../gfx1201/reference.awk "$ref" > "$tmp/gfx1201.s"
        ref="$tmp/gfx1201.s"
    fi
    # RDNA3 and RDNA4 read the f16 half selector from bit 7 of the Src field, so
    # some llvm-mc versions need it spelled out on the shared RDNA2 references.
    # Only rewrite when this llvm-mc actually refuses the bare spelling; the path
    # resolves from either gfx1100 or gfx1201, which are the only targets that can
    # ever need it. RDNA2 has no such suffix, so gfx1032 never reaches here.
    if [ "$NEEDS_L" = 1 ] && [ "$MCPU" != gfx1032 ]; then
        awk -f ../gfx1100/reference.awk "$ref" > "$tmp/needs-l.s"
        ref="$tmp/needs-l.s"
    fi
    "$LLVM_MC" -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
        -filetype=obj -o "$tmp/ref.o" "$ref"
    "$LLVM_OBJCOPY" -O binary --only-section=.text "$tmp/ref.o" "$tmp/ref.bin"
    od -An -v -tx1 "$tmp/ref.bin" | tr -d ' \n' > "$tmp/ref.hex"
    n=$(( $(wc -c < "$tmp/ref.hex") / 2 ))
    if [ "$MCPU" = gfx1201 ]; then
        "$LLVM_OBJCOPY" -O binary --only-section=.rodata "$tmp/ref.o" "$tmp/kd.bin"
        # Resolve kernel_code_entry_byte_offset for our fixed layout.
        printf '\x00\x01\x00\x00\x00\x00\x00\x00' | dd of="$tmp/kd.bin" bs=1 seek=16 conv=notrunc status=none
        cmp -n 64 "$tmp/kd.bin" "$tmp/w.bin" || { echo "[FAIL] $inc descriptor"; exit 1; }
        # 256 B up to entry, then the instructions and 64 s_code_end words.
        [ "$(wc -c < "$tmp/w.bin")" -eq $((n + 512)) ] || { echo "[FAIL] $inc length"; exit 1; }
    fi
    # Read just the code. A tail | head pipeline can hit SIGPIPE on large kernels.
    got=$(od -An -v -tx1 -j 256 -N "$n" "$tmp/w.bin" | tr -d ' \n')
    if [ "$got" = "$(cat "$tmp/ref.hex")" ]; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU"
    elif "$LLVM_OBJDUMP" -d --mcpu="$MCPU" "$tmp/ref.o" \
            | python3 -c "$masked_equal" "$got" "$(cat "$tmp/ref.hex")" "$MASK_CVTF16"; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU (unused VOP3 e64 source fields ignored)"
    else
        echo "[FAIL] $inc"; echo " nasm: $got"; echo " llvm: $(cat "$tmp/ref.hex")"; fail=1
    fi
done
exit $fail
