#!/bin/bash
# Usage: scripts/spark-test.sh [cpu|gpu-smoke|gpu-full|all]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=spark-test-env.sh
source "$REPO_ROOT/scripts/spark-test-env.sh"

QMOE="$REPO_ROOT/00-engine/kernels/sm86/qwen35-moe"
DENSE="$REPO_ROOT/00-engine/kernels/sm86/dense"
TIER="${1:-cpu}"

mk_qwen35() {
  make -C "$QMOE" SASS_DEFINES="$SPARK_SASS_DEFINES" LD="$LD" all
}

run_cpu() {
  echo "=== spark cpu (qwen35-moe, SASS_DEFINES=$SPARK_SASS_DEFINES) ==="
  mk_qwen35
  make -C "$QMOE" SASS_DEFINES="$SPARK_SASS_DEFINES" LD="$LD" PYTHON="$PYTHON" OBJCOPY="$OBJCOPY" verify
  make -C "$QMOE" test-decode-checks PYTHON="$PYTHON"
  make -C "$QMOE" test-prefill-ref PYTHON="$PYTHON"
  make -C "$QMOE" test-emu PYTHON="$PYTHON" LD="$LD"
  make -C "$QMOE" SASS_DEFINES="$SPARK_SASS_DEFINES" LD="$LD" PYTHON="$PYTHON" OBJCOPY="$OBJCOPY" test-wy-tail
  echo "SKIP test-pdl on aarch64 (x86-64 libpdl_test.so + host ctypes)"
}

run_gpu_smoke() {
  echo "=== spark gpu-smoke (box64, GPU=$SPARK_GPU) ==="
  "$REPO_ROOT/scripts/spark-gpu-check.sh"
  mk_qwen35
  make -C "$DENSE" SASS_DEFINES="$SPARK_SASS_DEFINES" SSE2=1 LD="$LD" BOX64="$BOX64" test-hello
  "$PYTHON" "$QMOE/tests/test_model.py" "$BOX_QWEN35" --gpu "$SPARK_GPU"
  "$PYTHON" "$QMOE/tests/test_long_prefill.py" "$BOX_QWEN35" "$MODEL_08" --gpu "$SPARK_GPU"
  "$PYTHON" "$QMOE/tests/spark_greedy_stability.py" "$BOX_QWEN35" "$MODEL_08" --gpu "$SPARK_GPU" --runs 8
}

run_gpu_full() {
  echo "=== spark gpu-full (requires exclusive GPU; see spark-gpu-check.sh) ==="
  "$REPO_ROOT/scripts/spark-gpu-check.sh"
  mk_qwen35
  "$PYTHON" "$QMOE/tests/test_parity.py" "$BOX_QWEN35" "$MODEL_35" --gpu "$SPARK_GPU" --kv-fp16 --dense "$MODEL_08"
  "$PYTHON" "$QMOE/tests/test_sampling.py" "$BOX_QWEN35" "$MODEL_08" --gpu "$SPARK_GPU"
  "$PYTHON" "$QMOE/tests/test_chat.py" "$BOX_QWEN35" "$MODEL_08" --gpu "$SPARK_GPU" --kv-fp16 --long-tokens 8192
}

case "$TIER" in
  cpu) run_cpu ;;
  gpu-smoke) run_gpu_smoke ;;
  gpu-full) run_gpu_full ;;
  all) run_cpu; run_gpu_smoke; run_gpu_full ;;
  *) echo "usage: $0 [cpu|gpu-smoke|gpu-full|all]" >&2; exit 2 ;;
esac

echo "PASS tier=$TIER"