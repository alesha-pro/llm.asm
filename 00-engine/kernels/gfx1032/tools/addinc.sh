#!/bin/bash
# addinc.sh kernel.s : translate, appending any defines s2inc asks for to rdna2.inc
k=$1; inc=${k%.s}.inc
for i in 1 2 3; do
  out=$(python3 tools/s2inc.py $k 2>&1 >$inc.tmp); rc=$?
  if [ $rc -eq 0 ]; then mv $inc.tmp $inc; echo "ok $inc"; exit 0; fi
  defs=$(echo "$out" | grep '^%define')
  if [ -z "$defs" ]; then echo "$out"; llvm-mc -triple amdgcn-amd-amdhsa -mcpu=gfx1032 -mattr=+wavefrontsize32 -show-encoding $k 2>&1 >/dev/null | head -5; rm -f $inc.tmp; exit 1; fi
  grep -q '^; ---- added for Qwen4 kernels' rdna2.inc || printf '\n; ---- added for Qwen4 kernels (tools/s2inc.py)\n' >> rdna2.inc
  echo "$defs" >> rdna2.inc
done
exit 1
