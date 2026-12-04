CC ?= cc
CFLAGS += -O2 -g -Wall -Wextra -Wno-unknown-pragmas -I bpf

# BPF target arch (wave 3g arm64 port): auto-detected from the host —
# x86_64 -> __TARGET_ARCH_x86, aarch64 -> __TARGET_ARCH_arm64.  Override
# with JEV_TARGET=x86|arm64 for cross builds.  vmlinux.h must come from the
# kernel the program will RUN on: testbed/guest-run.sh regenerates it inside
# the guest; `make btf` does it for a native build (needs CONFIG_BTF).
JEV_TARGET ?= $(if $(filter aarch64 arm64,$(shell uname -m)),arm64,x86)

all: src/warden src/parity_check

preflight:
	@command -v clang   >/dev/null 2>&1 || { echo "error: clang missing — apt install clang";   exit 1; }
	@command -v bpftool >/dev/null 2>&1 || { echo "error: bpftool missing — apt install bpftool"; exit 1; }
	@test -f kernel/vmlinux.h || { echo "error: kernel/vmlinux.h missing — run 'make btf' on the target kernel (CONFIG_BTF) or build inside the guest (testbed/guest-run.sh)"; exit 1; }

btf:
	@test -e /sys/kernel/btf/vmlinux || { echo "error: no BTF on this kernel (/sys/kernel/btf/vmlinux) — build inside the guest or on a CONFIG_BTF kernel"; exit 1; }
	@mkdir -p kernel
	@bpftool btf dump file /sys/kernel/btf/vmlinux format c > kernel/vmlinux.h.tmp
	@mv kernel/vmlinux.h.tmp kernel/vmlinux.h
	@uname -r > kernel/release

kernel/vmlinux.h:
	@echo "error: kernel/vmlinux.h missing — run 'make btf' on the target kernel (needs CONFIG_BTF), or build inside the guest (testbed/guest-run.sh regenerates it)" >&2
	@exit 1

bpf/ebpf_jev.bpf.o: bpf/ebpf_jev.bpf.c bpf/ebpf_jev_common.h kernel/vmlinux.h | preflight
	clang -O2 -g -mcpu=v3 -target bpf -D__TARGET_ARCH_$(JEV_TARGET) -I kernel -c $< -o $@
src/jev.skel.h: bpf/ebpf_jev.bpf.o
	bpftool gen skeleton $< name jev > $@.tmp && mv $@.tmp $@
src/warden: src/warden.c src/jev.skel.h bpf/ebpf_jev_common.h
	$(CC) $(CFLAGS) $< -o $@ -lbpf -lelf -lz
src/parity_check: src/parity_check.c bpf/ebpf_jev_common.h
	$(CC) $(CFLAGS) $< -o $@ -ljson-c
