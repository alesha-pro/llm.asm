#!/bin/bash
# 04 Ring -1 arm64 milestone 1 verification: EL1 boot report + SMC trap
# round-trip through the EL1 vector + milestone marker, on both the Pi 4's
# Cortex-A72 and qemu's full-featured 'max' model.
set -u
cd "$(dirname "$0")/.."
fail=0
for cpu in cortex-a72 max; do
  out=$(timeout 15 qemu-system-aarch64 -M virt -cpu "$cpu" -m 512M -nographic \
        -kernel kernel.elf 2>&1 | tr -d '\0')
  echo "$out" | grep -qE 'AT-EL1|AT-EL2' || { echo "FAIL($cpu): no EL report"; fail=1; }
  echo "$out" | grep -q 'TRAP-RT-OK'     || { echo "FAIL($cpu): trap round-trip missing"; fail=1; }
  echo "$out" | grep -q 'RING1-M1-OK'    || { echo "FAIL($cpu): milestone marker missing"; fail=1; }
  n=$(echo "$out" | grep -cE 'AT-EL|TRAP-RT-OK|RING1-M1-OK')
  echo "cpu=$cpu: $n/3 markers"
done
if [ $fail -eq 0 ]; then echo VERIFY-M1-OK; else echo VERIFY-M1-FAIL; fi
exit $fail
