#!/bin/bash
# 02 bare-metal arm64 SMP bring-up (round-91): PSCI CPU_ON via HVC — the
# EL1 conduit QEMU virt selects when virtualization=off (hw/arm/virt.c
# psci_conduit: SMC only when vms->virt).  The secondary is released at
# EL1 (target_el follows the caller's EL), installs its own stack
# (sec_stack) and prints; the primary gates its banner behind a
# sec_go/sec_done handshake so the shared PL011 does not interleave.
#
# No -device loader: the three markers (PSCI_VERSION, CPU_ON status,
# SECONDARY ONLINE) are printed by kernel_main BEFORE the .asmbin header
# check, so the 614 MiB model load (symlink, ~15-25 s cold) is not needed
# and the run stays fast + deterministic.  The kernel then reports
# "[ERR] model header invalid" and parks; timeout reaps it.
set -u
cd "$(dirname "$0")/.."
fail=0
for cpu in cortex-a72 max; do
  out=$(timeout 15 qemu-system-aarch64 -M virt -cpu "$cpu" -smp 2 -m 1024M -nographic \
        -kernel kernel.elf 2>&1 | tr -d '\0')
  echo "$out" | grep -q 'PSCI HVC version=65537' || { echo "FAIL($cpu): PSCI HVC conduit missing"; fail=1; }
  echo "$out" | grep -q 'PSCI CPU_ON status=0'   || { echo "FAIL($cpu): CPU_ON not SUCCESS"; fail=1; }
  echo "$out" | grep -q 'SECONDARY ONLINE'       || { echo "FAIL($cpu): secondary not online"; fail=1; }
  n=$(echo "$out" | grep -cE 'PSCI HVC version|PSCI CPU_ON status|SECONDARY ONLINE')
  echo "cpu=$cpu: $n/3 SMP markers"
done
if [ $fail -eq 0 ]; then echo VERIFY-SMP-OK; else echo VERIFY-SMP-FAIL; fi
exit $fail