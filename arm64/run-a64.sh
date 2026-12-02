#!/bin/sh
exec qemu-aarch64 -cpu cortex-a72 "$(dirname "$0")/test_math-a64"
