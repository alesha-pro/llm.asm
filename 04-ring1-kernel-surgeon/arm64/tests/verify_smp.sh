#!/bin/bash
# 04 Ring -1 arm64 SMP bring-up: PSCI CPU_ON (FID 0xC4000003, 64-bit)
# over the SMC conduit at EL2 releases the secondary at EL2/AArch64.
# QEMU's arm_set_cpu_on_async_work resets the target with SP=0/VBAR=0, so
# secondary_entry must install its own stack + vector table before the
# first call.  The primary sets probe_done (.data) after its CPU_ON sweep
# so the secondary's banner prints after the sweep — no UART interleave.
set -u
cd "$(dirname "$0")/.."
fail=0
for cpu in cortex-a72 max; do
  out=$(timeout 15 qemu-system-aarch64 -M virt,virtualization=on -cpu "$cpu" \
        -smp 2 -m 512M -nographic -kernel kernel.elf 2>&1 | tr -d '\0')
  echo "$out" | grep -q 'CPU-ON probe'    || { echo "FAIL($cpu): CPU_ON sweep missing"; fail=1; }
  echo "$out" | grep -q 'SECONDARY-ALIVE' || { echo "FAIL($cpu): secondary banner missing"; fail=1; }
  echo "$out" | grep -q '0000000080000001  <- secondary MPIDR' \
                                          || { echo "FAIL($cpu): secondary MPIDR wrong"; fail=1; }
  n=$(echo "$out" | grep -cE 'CPU-ON probe|SECONDARY-ALIVE|secondary MPIDR')
  echo "cpu=$cpu: $n/3 SMP markers"
done
if [ $fail -eq 0 ]; then echo VERIFY-SMP-OK; else echo VERIFY-SMP-FAIL; fi
exit $fail