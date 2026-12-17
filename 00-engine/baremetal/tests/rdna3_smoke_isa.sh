#!/usr/bin/env bash
# Check the bare-metal RDNA3 smoke kernel against llvm-mc, the same way
# kernels/gfx1032/verify_isa.sh checks the kernel pack.
#
# rdna3_smoke.inc used to carry its own copy of the kernel descriptor, and it
# was the wrong one: a legacy 256-byte HSAIL amd_kernel_code_t where gfx1100
# consumes the modern 64-byte descriptor. Nothing caught it because nothing
# checked the driver's kernel object at all. This is that check.
#
# Two things are verified:
#   * the descriptor fields, against what llvm-mc emits for the same kernel;
#   * the instruction bytes at entry_byte_offset, against llvm-mc's encoding of
#     smoke_kernel.s.
#
# Run from 00-engine/baremetal.
set -euo pipefail
cd "$(dirname "$0")/.."

NASM=${NASM:-nasm}
LLVM_MC=${LLVM_MC:-llvm-mc}
LLVM_OBJCOPY=${LLVM_OBJCOPY:-llvm-objcopy}
MCPU=${MCPU:-gfx1100}
ISA=../kernels/gfx1100/rdna3.inc
SMOKE=drivers/amd_rdna3/rdna3_smoke.inc
REF=tests/rdna3_smoke_kernel.s

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

# rd_smoke_run() is host code that needs the rest of the driver, so check only
# the kernel object by cutting the file at the routine.
head -n "$(grep -n '^rd_smoke_run:' "$SMOKE" | cut -d: -f1 | head -1 | awk '{print $1-1}')" \
    "$SMOKE" > "$tmp/kernel.inc"
printf 'bits 64\n%%include "%s"\n%%include "%s"\n' "$ISA" "$tmp/kernel.inc" > "$tmp/w.asm"
"$NASM" -Wall -Werror -f bin -I. -o "$tmp/w.bin" "$tmp/w.asm"

fail=0

# --- descriptor fields -----------------------------------------------------
# The kernel pack's AMD_KD layout, which is what llvm-mc -mcpu=gfx1100 emits.
# The legacy HSAIL header this replaced wrote 1 and 2 into the LDS and private
# segment fields and 0x000C0000 into compute_pgm_rsrc1.
python3 - "$tmp/w.bin" <<'PY' || fail=1
import struct, sys
d = open(sys.argv[1], 'rb').read()
want = {
    'group_segment_fixed_size':   (0x00, '<I', 0x00000000),
    'private_segment_fixed_size': (0x04, '<I', 0x00000000),
    'kernarg_segment_byte_size':  (0x08, '<I', 0x00000008),
    'kernel_code_entry_byte_offset': (0x10, '<Q', 0x100),
    'compute_pgm_rsrc3':          (0x2c, '<I', 0x00000000),
    'compute_pgm_rsrc1':          (0x30, '<I', 0xE0AC0000),
    'compute_pgm_rsrc2':          (0x34, '<I', 0x00000084),
    'kernel_code_properties':     (0x38, '<I', 0x00000408),
}
bad = 0
for name, (off, fmt, exp) in want.items():
    got = struct.unpack_from(fmt, d, off)[0]
    if got != exp:
        print(f'[FAIL] {name} @0x{off:02x}: got 0x{got:08X} want 0x{exp:08X}')
        bad = 1
sys.exit(bad)
PY
[ $fail -eq 0 ] && echo "[PASS] smoke kernel descriptor: 64-byte layout, rsrc1 0xE0AC0000"

# --- instruction bytes ----------------------------------------------------
"$LLVM_MC" -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
    -filetype=obj -o "$tmp/ref.o" "$REF"
"$LLVM_OBJCOPY" -O binary --only-section=.text "$tmp/ref.o" "$tmp/ref.bin"
n=$(wc -c < "$tmp/ref.bin")
got=$(od -An -v -tx1 -j 256 -N "$n" "$tmp/w.bin" | tr -d ' \n')
ref=$(od -An -v -tx1 "$tmp/ref.bin" | tr -d ' \n')
if [ "$got" = "$ref" ]; then
    echo "[PASS] smoke kernel code: $((n / 4)) words match llvm-mc -mcpu=$MCPU"
else
    echo "[FAIL] smoke kernel code"
    echo " nasm:  $got"
    echo " llvm:  $ref"
    fail=1
fi
exit $fail
