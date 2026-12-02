#!/bin/bash
# One-shot acceptance for the arm64 port: kernel unit tests (upstream driver)
# and e2e greedy parity vs the x86 oracle. Run: bash 01-qwen3-inference/arm64/tests/selftest.sh
#
# ISA=<v80|v82|v86|v88>   selects the build variant (default v80 = Pi 4 / ARMv8.0).
# QEMU_CPU                 Override the CPU qemu-user emulates (default: cortex-a72).
#   v82 = cortex-a76, v86 = cortex-a710/neoverse-n2, v88 = neoverse-v1/max.
set -eo pipefail
cd "$(dirname "$0")/.."
ISA=${ISA:-v80}
QEMU_CPU=${QEMU_CPU:-$([ "$ISA" = v80 ] && echo cortex-a72 || echo cortex-a76)}
make ISA=$ISA >/dev/null
echo "[1/2] kernel unit tests (upstream driver, 8 sections)"
QEMU_CPU=$QEMU_CPU python3 ../../scripts/test_math.py tests/run-a64.sh | tail -2
echo "[2/2] e2e greedy parity vs oracle.txt (-t 1, -t 2, -t 4, -t 8)"
export QEMU_CPU
for T in 1 2 4 8; do
  ./tests/e2e.sh "$T" 16 >/dev/null 2>&1
  head -1 e2e_t${T}_out.txt | cmp -s - <(head -1 tests/oracle.txt) || { echo "  -t $T TEXT MISMATCH"; exit 1; }
  grep -qxF "$(sed -n 2p tests/oracle.txt)" e2e_t${T}_err.txt || { echo "  -t $T TOKEN MISMATCH"; exit 1; }
  echo "  -t $T identical to x86 reference"
done
echo "ALL ARM64 PORT ACCEPTANCE CHECKS PASSED (ISA=$ISA CPU=$QEMU_CPU)"
