#!/usr/bin/env bash
# Check every hand-assembled RDNA2 kernel against llvm-mc: the code bytes that
# follow each kernel descriptor must equal llvm-mc's encoding of the .s source.
set -euo pipefail
cd "$(dirname "$0")"
MCPU=${MCPU:-gfx1032}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0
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
    else
        echo "[FAIL] $inc"; echo " nasm: $got"; echo " llvm: $(cat "$tmp/ref.hex")"; fail=1
    fi
done
exit $fail
