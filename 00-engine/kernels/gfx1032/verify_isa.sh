#!/usr/bin/env bash
# Check every hand-assembled RDNA2 kernel against llvm-mc: the code bytes that
# follow each kernel descriptor must equal llvm-mc's encoding of the .s source.
#
# One field is exempt: src2 (bits 18-26 of the second dword) of a VOP3
# encoding whose opcode has only two sources: VOPC and VOP2 opcodes in VOP3
# form (v_cmp*_e64, v_mul_f32_e64, ...) and v_readlane_b32 / v_writelane_b32.
# The hardware ignores that field there, and llvm-mc has changed what it
# writes: LLVM 23 writes 0x80 (inline 0, what rdna2.inc emits), LLVM 18 and
# 21 write 0. v_mac / v_fmac are not exempt (they read their destination).
# Every other bit must match exactly, whatever the llvm-mc version.
set -euo pipefail
cd "$(dirname "$0")"
MCPU=${MCPU:-gfx1032}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0
# stdin: llvm-objdump -d of the reference; argv: nasm hex, llvm-mc hex.
# Exit 0 if they are equal once the unused src2 field (see above) is cleared.
src2_masked_equal='
import re, sys
got, ref = bytearray.fromhex(sys.argv[1]), bytearray.fromhex(sys.argv[2])
if len(got) != len(ref):
    sys.exit(1)
for line in sys.stdin:
    m = re.match(r"\s*(v_\w+_e64|v_readlane_b32|v_writelane_b32)\s+([^/]*?)\s*//\s*([0-9A-Fa-f]+):", line)
    if m and not re.match(r"v_f?mac_", m.group(1)) and m.group(2).count(",") == 2:
        o = int(m.group(3), 16) + 4
        for b in (got, ref):
            w = int.from_bytes(b[o:o + 4], "little") & ~(0x1FF << 18)
            b[o:o + 4] = w.to_bytes(4, "little")
sys.exit(got != ref)
'
for inc in *_kernel.inc; do
    base=${inc%.inc}
    [ -f "$base.s" ] || { echo "[SKIP] $inc (no $base.s)"; continue; }
    printf 'bits 64\n%%include "rdna2.inc"\n%%include "%s"\n' "$inc" > "$tmp/w.asm"
    nasm -f bin -I. -o "$tmp/w.bin" "$tmp/w.asm"
    llvm-mc -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
        -filetype=obj -o "$tmp/ref.o" "$base.s"
    llvm-objcopy -O binary --only-section=.text "$tmp/ref.o" "$tmp/ref.bin"
    od -An -v -tx1 "$tmp/ref.bin" | tr -d ' \n' > "$tmp/ref.hex"
    n=$(( $(wc -c < "$tmp/ref.hex") / 2 ))
    # code starts after the 256-byte-aligned 64-byte descriptor
    got=$(tail -c +257 "$tmp/w.bin" | head -c "$n" | od -An -v -tx1 | tr -d ' \n')
    if [ "$got" = "$(cat "$tmp/ref.hex")" ]; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU"
    elif llvm-objdump -d --mcpu="$MCPU" "$tmp/ref.o" \
            | python3 -c "$src2_masked_equal" "$got" "$(cat "$tmp/ref.hex")"; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU (unused VOP3 src2 ignored)"
    else
        echo "[FAIL] $inc"; echo " nasm: $got"; echo " llvm: $(cat "$tmp/ref.hex")"; fail=1
    fi
done
exit $fail
