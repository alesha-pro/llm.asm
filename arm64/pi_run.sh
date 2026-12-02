#!/bin/bash
# llm.asm arm64 · Pi 4 交互式聊天启动器（纯汇编 Qwen3-0.6B，零 libc 静态 ELF）
cd "$(dirname "$0")" || exit 1
M=qwen3-0.6b-q8_0.asmbin
BIN=./asm-llm-a64
T=${1:-4}
echo "================ 设备 ================"
echo "CPU : $(grep -m1 Model /proc/cpuinfo | sed 's/.*: //') x $(nproc)  (ARMv8.0+NEON 基线端口)"
echo "内核: $(uname -r)"
free -m | awk 'NR==2{printf "内存: 已用 %sMB / 共 %sMB\n",$3,$2}'
[ -f "$M" ] && echo "模型: $M ($(( $(stat -c%s "$M") /1048576 )) MB, md5 $(md5sum "$M"|cut -c1-8)…)"
printf "引擎: %s md5=%s\n" "$BIN" "$(md5sum "$BIN" | cut -c1-12)"
echo "=============== 交互聊天 ==============="
echo "线程池: -t $T   输入 /quit 退出, /nothink 关思考, /clear 清上下文"
$BIN -m "$M" --chat -t "$T"
RC=$?
echo "引擎退出码 $RC（$(date '+%F %T')）" | tee -a run.log
read -rn1 -p '按任意键关闭 '
