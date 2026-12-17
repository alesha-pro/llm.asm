# Source from spark-test.sh or: source scripts/spark-test-env.sh
# DGX Spark (aarch64 host): cross-link x86-64 qwen35, run GPU binaries under box64.
set -euo pipefail

: "${REPO_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

TOOLS="${TOOLS:-/home/sysuser/tools}"
XLD="${XLD:-$TOOLS/xld/usr/bin}"
export PATH="$TOOLS/bin:$REPO_ROOT/scripts/spark-bin:$XLD:$PATH"
export LD="${LD:-$XLD/x86_64-linux-gnu-ld}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-$TOOLS/xld/usr/lib/aarch64-linux-gnu}"
export PYTHON="${PYTHON:-/usr/bin/python3}"
export OBJCOPY="${OBJCOPY:-x86_64-linux-gnu-objcopy}"

mkdir -p "$REPO_ROOT/scripts/spark-bin"
OBJCOPY_WRAP="$REPO_ROOT/scripts/spark-bin/objcopy"
if [[ ! -x "$OBJCOPY_WRAP" ]]; then
  cat >"$OBJCOPY_WRAP" <<EOF
#!/bin/bash
exec "$XLD/x86_64-linux-gnu-objcopy" "\$@"
EOF
  chmod +x "$OBJCOPY_WRAP"
fi

export BOX64="${BOX64:-/tmp/src/box64/build/box64}"
QWEN35_BIN="${QWEN35_BIN:-$REPO_ROOT/00-engine/kernels/sm86/qwen35-moe/build/qwen35}"
export BOX_QWEN35="${BOX_QWEN35:-$REPO_ROOT/scripts/spark-bin/box64-qwen35}"
if [[ ! -x "$BOX_QWEN35" ]]; then
  cat >"$BOX_QWEN35" <<EOF
#!/bin/bash
exec "$BOX64" "$QWEN35_BIN" "\$@"
EOF
  chmod +x "$BOX_QWEN35"
fi

export MODEL_08="${MODEL_08:-/home/sysuser/models/Qwen3.5-0.8B-Q8_0.gguf}"
export MODEL_35="${MODEL_35:-/home/sysuser/models/Qwen3.5-35B-A3B-Q4_K_M.gguf}"
export SPARK_GPU="${SPARK_GPU:-0}"
# Default SM120 qwen35 build flags (pass explicitly to qwen35 make; do not export:
# test-emu needs SM86 dense/kernels_sm86.o).
SPARK_SASS_DEFINES="${SPARK_SASS_DEFINES:--DSASS_SM120}"