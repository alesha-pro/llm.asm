#!/bin/bash
# llm.asm arm64 · Pi 4 interactive chat launcher (pure-asm Qwen3-0.6B, zero-libc static ELF)
cd "$(dirname "$0")" || exit 1
M=qwen3-0.6b-q8_0.asmbin
BIN=./asm-llm-a64
T=${1:-4}
echo "================ DEVICE ================"
echo "CPU : $(grep -m1 Model /proc/cpuinfo | sed 's/.*: //') x $(nproc)  (ARMv8.0+NEON baseline port)"
echo "kernel: $(uname -r)"
free -m | awk 'NR==2{printf "mem: used %sMB / total %sMB\n",$3,$2}'
[ -f "$M" ] && echo "model: $M ($(( $(stat -c%s "$M") /1048576 )) MB, md5 $(md5sum "$M"|cut -c1-8)…)"
printf "engine: %s md5=%s\n" "$BIN" "$(md5sum "$BIN" | cut -c1-12)"
echo "=============== INTERACTIVE CHAT ==============="
echo "thread pool: -t $T   type /quit to exit, /nothink disables thinking, /clear resets context"
$BIN -m "$M" --chat -t "$T"
RC=$?
echo "engine exit code $RC ($(date '+%F %T'))" | tee -a run.log
read -rn1 -p 'press any key to close '
