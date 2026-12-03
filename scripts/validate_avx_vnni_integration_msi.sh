#!/usr/bin/env bash
# Focused MSI validation for the combined #98/#99 integration.
# Override MODEL, THREADS, CONTEXT, TOKENS, or OUT_DIR as needed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-$HOME/models/qwen3-8b-q8_0.asmbin}"
THREADS="${THREADS:-8}"
CONTEXT="${CONTEXT:-1024}"
TOKENS="${TOKENS:-64}"
OUT_DIR="${OUT_DIR:-$ROOT/artifacts/msi-avx-vnni-integration-$(date -u +%Y%m%dT%H%M%SZ)}"

if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: model not found: $MODEL" >&2
    echo "Set MODEL=/path/to/qwen3-8b-q8_0.asmbin and rerun." >&2
    exit 2
fi
if ! grep -qm1 '\bavx_vnni\b' /proc/cpuinfo; then
    echo "ERROR: this CPU does not advertise AVX-VNNI; refusing a false VNNI validation." >&2
    exit 2
fi
if ! command -v ionice >/dev/null 2>&1; then
    echo "ERROR: ionice is required for the low-priority validation run." >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
exec > >(tee "$OUT_DIR/validation.log") 2>&1

echo "=== Combined #98/#99 MSI validation ==="
echo "commit: $(git rev-parse HEAD)"
echo "branch: $(git branch --show-current)"
echo "model: $MODEL"
echo "threads=$THREADS context=$CONTEXT generated_tokens=$TOKENS"
grep -m1 '^model name' /proc/cpuinfo || true
grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|avx_vnni)$' | sort -u
sha256sum "$MODEL"

low() { nice -n 10 ionice -c2 -n7 "$@"; }

echo
echo "=== 1/3: AVX2 vs AVX-VNNI differential kernel matrix ==="
low make test-avx-vnni

echo
echo "=== 2/3: build independent inference binaries ==="
low make BUILD=build-msi-avx2 AVX_VNNI=0 inference
low make BUILD=build-msi-vnni AVX_VNNI=1 inference
sha256sum build-msi-avx2/asm-llm build-msi-vnni/asm-llm

echo
echo "=== 3/3: paired end-to-end batched-prefill A/B ==="
PROMPT="$(python3 -c 'print(" ".join(f"p{i:03d}" for i in range(140)))')"
BASELINE=""
run_one() {
    local variant="$1" pair="$2" bin log normalized start end
    bin="build-msi-$variant/asm-llm"
    log="$OUT_DIR/${pair}-${variant}.log"
    normalized="$OUT_DIR/${pair}-${variant}.normalized"
    echo "--- pair=$pair variant=$variant ---"
    start="$(date +%s)"
    low "$bin" -m "$MODEL" -p "$PROMPT" -n "$TOKENS" -t "$THREADS" -c "$CONTEXT" >"$log" 2>&1
    end="$(date +%s)"
    grep -E 'prefill:|decode[[:space:]]*:' "$log" || true
    echo "wall_seconds=$((end-start))"
    sed -E -e '/prefill:|decode[[:space:]]*:/d' -e 's/@ 0x[[:xdigit:]]+/@ <addr>/g' "$log" >"$normalized"
    if [[ -z "$BASELINE" ]]; then
        BASELINE="$normalized"
    else
        if ! cmp -s "$BASELINE" "$normalized"; then
            echo "ERROR: generated output differs from baseline $BASELINE" >&2
            diff -u "$BASELINE" "$normalized" || true
            return 1
        fi
    fi
}

run_one avx2 pair1
run_one vnni pair1
run_one vnni pair2
run_one avx2 pair2
run_one avx2 pair3
run_one vnni pair3

echo
echo "=== RESULT ==="
echo "PASS: AVX2/VNNI kernel differential matrix and six end-to-end runs completed."
echo "PASS: all six normalized generation outputs are identical."
echo "Logs and hashes: $OUT_DIR"
