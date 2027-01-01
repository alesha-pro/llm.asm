#!/bin/sh
# test_probe.sh - asm-llm-ops's probe on GGUFs no program serves, without a
# GPU: tests/mkgguf.py writes well-formed headers of each architecture and
# malformed files (truncated at every length, key, string and array lengths
# and counts past the end or overflowing, bad types and alignments, tensors
# outside the data). For each, asm-llm-ops must not fault and must pick the
# file's engine by general.architecture (the dense one for a file it cannot
# read), also when an option it does not take (before or after -m) or a
# missing --kv-fp16 sends the run to the engine. The engines are paths that
# do not exist, so each run ends at the exec (exit 126) and says which.
# Needs python3 and build/asm-llm-ops (make -C 00-engine/runtime/ops test-probe).
set -eu
top=$(cd "$(dirname "$0")/.." && pwd)
ops="$top/build/asm-llm-ops"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 -B "$top/tests/mkgguf.py" "$tmp"
export LLM_OPS_DENSE=/nonexistent/dense LLM_OPS_HYBRID=/nonexistent/hybrid LLM_OPS_MULTI=/nonexistent/multi
fail=0
n=0
# run FILE ENGINE WHY ARGS...: exit 126, "WHY; running /nonexistent/ENGINE"
# (ARGS after -m FILE; with pre=1, before it)
pre=0
run() {
	f=$1 eng=$2 why=$3
	shift 3
	set +e
	if [ "$pre" = 1 ]; then
		"$ops" "$@" -m "$tmp/$f" -p hi > "$tmp/out" 2> "$tmp/err"
	else
		"$ops" -m "$tmp/$f" "$@" -p hi > "$tmp/out" 2> "$tmp/err"
	fi
	rc=$?
	set -e
	n=$((n + 1))
	if [ "$rc" -ne 126 ] || ! grep -q "asm-llm-ops: $why; running /nonexistent/$eng\$" "$tmp/err"; then
		echo "test_probe: $f $*: exit $rc (126 expected), wanted '$why; running /nonexistent/$eng':"
		sed 's/^/  /' "$tmp/err" | head -5
		fail=1
	fi
}
while read -r f eng; do
	run "$f" "$eng" "no graph program serves this file" --kv-fp16
done < "$tmp/cases.txt"
echo "test_probe: $(wc -l < "$tmp/cases.txt" | tr -d ' ') files (well-formed and malformed) probed, none faulted"
# files a program serves: the op runtime starts (and stops at the GPU or the
# missing tokenizer), no engine is asked for
while read -r f; do
	set +e
	"$ops" -m "$tmp/$f" --kv-fp16 -p hi > "$tmp/out" 2> "$tmp/err"
	rc=$?
	set -e
	n=$((n + 1))
	if [ "$rc" -ne 1 ] || grep -q "; running " "$tmp/err"; then
		echo "test_probe: $f: exit $rc (1 expected), wanted the op runtime:"; sed 's/^/  /' "$tmp/err" | head -5
		fail=1
	fi
done < "$tmp/served.txt"
# the engine by the file's architecture, whatever sent the run there
for o in --chat "--temp 0.7" --serve-abi; do
	run qwen35.gguf hybrid "an option the op runtime does not take" --kv-fp16 $o
	run qwen3moe.gguf multi "an option the op runtime does not take" --kv-fp16 $o
	run qwen3.gguf dense "an option the op runtime does not take" --kv-fp16 $o
	run key-len.gguf dense "an option the op runtime does not take" --kv-fp16 $o
done
run qwen35.gguf hybrid "the op runtime keeps the KV cache in FP16 (--kv-fp16)"
run qwen4exp.gguf hybrid "an option the op runtime does not take" --ple-gguf ple.gguf --kv-fp16
run qwen35moe.gguf hybrid "the op runtime keeps the KV cache in FP16 (--kv-fp16)" --raw
run qwen3.gguf dense "the op runtime keeps the KV cache in FP16 (--kv-fp16)" --raw
run cut-040.gguf dense "the op runtime keeps the KV cache in FP16 (--kv-fp16)"
run qwen35.gguf hybrid "an option the op runtime does not take" --kv-fp16 -n 0
# the same with the options before -m: the command line is read to its end,
# an engine's option that takes a value skips it (--ple-gguf -m: a file
# named -m), and a prompt file that cannot be read sends the run on too
pre=1
for o in --chat "--temp 0" --serve-abi "--top-k 40 --seed 7" "--ple-gguf -m"; do
	run qwen35.gguf hybrid "an option the op runtime does not take" --kv-fp16 $o
	run qwen4exp.gguf hybrid "an option the op runtime does not take" $o --kv-fp16
	run qwen35moe.gguf hybrid "an option the op runtime does not take" $o --kv-fp16
	run qwen3moe.gguf multi "an option the op runtime does not take" --kv-fp16 $o
	run qwen3.gguf dense "an option the op runtime does not take" $o --kv-fp16
done
run qwen35.gguf hybrid "an option the op runtime does not take" -f /nonexistent/prompt --kv-fp16
pre=0
[ "$fail" -eq 0 ] || exit 1
echo "test_probe: $n runs: malformed GGUFs probed without a fault, each run sent to the file's engine"
