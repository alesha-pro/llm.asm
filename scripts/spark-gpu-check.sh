#!/bin/bash
# Fail GPU tiers if unrelated processes hold the GB10 (shared VRAM / flaky decode).
set -euo pipefail

if [[ "${SPARK_SKIP_GPU_CHECK:-0}" == 1 ]]; then
  echo "WARN: SPARK_SKIP_GPU_CHECK=1 (results may be nondeterministic)"
  exit 0
fi

if ! command -v nvidia-smi >/dev/null; then
  echo "WARN: nvidia-smi missing; skipping GPU exclusivity check"
  exit 0
fi

mapfile -t lines < <(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true)
if ((${#lines[@]} == 0)); then
  exit 0
fi

blocked=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == *"not found"* ]] && continue
  pid=$(echo "$line" | awk -F, '{gsub(/ /,"",$1); print $1}')
  name=$(echo "$line" | awk -F, '{gsub(/^[ ]+/,"",$2); print $2}')
  mem=$(echo "$line" | awk -F, '{gsub(/[^0-9]/,"",$3); print $3}')
  [[ -z "$mem" ]] && mem=0
  case "$name" in
    *ollama*|*llama-server*|*whisper*|*python*test*|*box64*) blocked+=("$pid $name ${mem}MiB") ;;
    *)
      if (( mem >= 512 )); then
        blocked+=("$pid $name ${mem}MiB")
      fi
      ;;
  esac
done < <(printf '%s\n' "${lines[@]}")

if ((${#blocked[@]} > 0)); then
  echo "ERROR: GPU compute processes may cause flaky qwen35 tests (stop them or set SPARK_SKIP_GPU_CHECK=1):" >&2
  printf '  %s\n' "${blocked[@]}" >&2
  echo "Ollama/Whisper on a shared GB10 often explains greedy parity/sampling flakes." >&2
  exit 1
fi