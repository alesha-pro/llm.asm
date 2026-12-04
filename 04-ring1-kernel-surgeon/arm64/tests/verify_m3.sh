#!/bin/bash
# 04 Ring -1 arm64 milestone 3: guest entry/exit — the VMRUN/#VMEXIT
# pair.  Under qemu -M virt,virtualization=on (EL2) the hypervisor ERETs
# into an EL1 guest, the guest exits via HVC #0, and el2_sync reclaims
# control at EL2, printing the banner + markers.
set -u
cd "$(dirname "$0")/.."
fail=0
for cpu in cortex-a72 max; do
  out=$(timeout 12 qemu-system-aarch64 -M virt,virtualization=on -cpu "$cpu" -m 512M -nographic \
        -kernel kernel.elf 2>&1 | tr -d '\0')
  echo "$out" | grep -q 'GUEST-HELLO'         || { echo "FAIL($cpu): guest banner missing"; fail=1; }
  echo "$out" | grep -q 'GUEST-EXIT-HANDLED'  || { echo "FAIL($cpu): reclaim missing"; fail=1; }
  echo "$out" | grep -q 'RING1-M3-OK'         || { echo "FAIL($cpu): M3 marker missing"; fail=1; }
  echo "$out" | grep -q 'RING1-M2-OK'         || { echo "FAIL($cpu): M2 marker missing"; fail=1; }
  n=$(echo "$out" | grep -cE 'GUEST-HELLO|GUEST-EXIT-HANDLED|RING1-M3-OK|RING1-M2-OK')
  echo "cpu=$cpu: $n/4 markers"
done
if [ $fail -eq 0 ]; then echo VERIFY-M3-OK; else echo VERIFY-M3-FAIL; fi
exit $fail
