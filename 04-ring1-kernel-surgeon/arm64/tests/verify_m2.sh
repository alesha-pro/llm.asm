#!/bin/bash
# 04 Ring -1 arm64 milestone 2: EL2 ("Ring -1") execution under
# qemu -M virt,virtualization=on.  (virt-10.0 defaults to
# virtualization=off, which boots EL1 — see README findings; explicit on
# gives EL2 with no firmware in the loop.)
set -u
cd "$(dirname "$0")/.."
fail=0
for cpu in cortex-a72 max; do
  out=$(timeout 12 qemu-system-aarch64 -M virt,virtualization=on -cpu "$cpu" -m 512M -nographic \
        -kernel kernel.elf 2>&1 | tr -d '\0')
  echo "$out" | grep -q 'AT-EL2'      || { echo "FAIL($cpu): not at EL2"; fail=1; }
  echo "$out" | grep -q 'TRAP-RT-OK'  || { echo "FAIL($cpu): trap round-trip missing"; fail=1; }
  echo "$out" | grep -q 'EL2-RT-OK'   || { echo "FAIL($cpu): EL2 round-trip missing"; fail=1; }
  echo "$out" | grep -q 'RING1-M2-OK' || { echo "FAIL($cpu): M2 marker missing"; fail=1; }
  n=$(echo "$out" | grep -cE 'AT-EL2|TRAP-RT-OK|EL2-RT-OK|RING1-M2-OK')
  echo "cpu=$cpu: $n/4 markers"
done
if [ $fail -eq 0 ]; then echo VERIFY-M2-OK; else echo VERIFY-M2-FAIL; fi
exit $fail
