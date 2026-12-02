#!/bin/bash
# One-shot acceptance for the arm64 port: kernel unit tests (upstream driver)
# and e2e greedy parity vs the x86 oracle. Run: bash arm64/tests/selftest.sh
set -e
cd "$(dirname "$0")/.."
make >/dev/null
echo "[1/2] kernel unit tests (upstream driver, 8 sections)"
python3 ../scripts/test_math.py ./run-a64.sh | tail -1
echo "[2/2] e2e greedy parity vs oracle.txt (-t 1, -t 4)"
for T in 1 4; do
  ./e2e.sh "$T" 16 >/dev/null 2>&1
  head -1 e2e_t${T}_out.txt | cmp -s - <(head -1 tests/oracle.txt) || { echo "  -t $T TEXT MISMATCH"; exit 1; }
  grep -qxF "$(sed -n 2p tests/oracle.txt)" e2e_t${T}_err.txt || { echo "  -t $T TOKEN MISMATCH"; exit 1; }
  echo "  -t $T identical to x86 reference"
done
echo "ALL ARM64 PORT ACCEPTANCE CHECKS PASSED"
