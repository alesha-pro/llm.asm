#!/bin/bash
# One-shot acceptance for the arm64 port: kernels, pool microtest, svc ABI
# probe, e2e greedy parity vs the x86 oracle. Run: bash arm64/tests/selftest.sh
set -e
cd "$(dirname "$0")/.."
Q="qemu-aarch64 -cpu cortex-a72"
AS=aarch64-linux-gnu-as
LD=aarch64-linux-gnu-ld
make >/dev/null
echo "[1/4] kernel unit tests (upstream driver, 8 sections)"
python3 ../scripts/test_math.py ./run-a64.sh | tail -1
echo "[2/4] thread-pool microtest (4 workers, 1 job, clean shutdown)"
$AS -march=armv8-a tests/t4repro.S -o /tmp/t4repro.o
$LD /tmp/t4repro.o syscalls.o math.o matmul.o threads.o tokenizer.o transformer.o -o /tmp/t4repro
OUT=$($Q /tmp/t4repro 2>/dev/null | tr -d "\n")
echo "  output: $OUT"
case "$OUT" in *"OK n=4"*) ;; *) echo "  POOL MICROTEST FAIL"; exit 1;; esac
echo "[3/4] svc ABI probe (MASK-{YLD,WRT,FXT}; 0x0000 = ABI-compliant, 0x0e00 = historical qemu-user)"
$AS -march=armv8-a tests/svc_abi_probe.S -o /tmp/abi.o
$LD /tmp/abi.o -o /tmp/abi
$Q /tmp/abi
echo "[4/4] e2e greedy parity vs oracle.txt (-t 1, -t 4)"
for T in 1 4; do
  ./e2e.sh "$T" 16 >/dev/null 2>&1
  head -1 e2e_t${T}_out.txt | cmp -s - <(head -1 tests/oracle.txt) || { echo "  -t $T TEXT MISMATCH"; exit 1; }
  grep -qF "GEN_TOKENS:785,6722,315,9625,374,3070,59604,334,13" e2e_t${T}_err.txt || { echo "  -t $T TOKEN MISMATCH"; exit 1; }
  echo "  -t $T identical to x86 reference"
done
echo "ALL ARM64 PORT ACCEPTANCE CHECKS PASSED"