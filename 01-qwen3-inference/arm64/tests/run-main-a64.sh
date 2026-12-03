#/bin/sh
# Run the arm64 engine itself with caller-supplied args (model-check harness).
QEMU_CPU=${QEMU_CPU:-cortex-a72}
exec qemu-aarch64 -cpu "$QEMU_CPU" "$(dirname "$0")/../asm-llm-a64" "$@"
