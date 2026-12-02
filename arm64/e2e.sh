#!/bin/bash
# arm64 end-to-end: Qwen3-0.6B greedy inference under qemu-aarch64 -cpu cortex-a72
# usage: ./e2e.sh [threads] [ntok]
cd "$(dirname "$0")"
T=${1:-1}
N=${2:-16}
M=../models/qwen3-0.6b-q8_0.asmbin
time timeout 1800 qemu-aarch64 -cpu cortex-a72 ./asm-llm-a64 \
  -m "$M" -p "The capital of France is" -n "$N" -t "$T" --print-tokens \
  > e2e_t${T}_out.txt 2> e2e_t${T}_err.txt
echo EXIT=$?
echo '--- stdout ---'; cat e2e_t${T}_out.txt
echo '--- stderr ---'; cat e2e_t${T}_err.txt
