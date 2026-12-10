# 04 Ring -1 arm64 — milestone 1: EL2-environment boot proof (qemu -M virt).
# Toolchain + ISA variants: shared/arm64/Makefile.defs (v80 default = QEMU_CPU
# cortex-a72, the Pi 4 CPU).  Entry _start at 0x40080000 (linker.ld).
include ../../shared/arm64/Makefile.defs

# m122: C toolchain for the hv/serial.c port runtime test (the rest of this
# Makefile is assembly-only, so Makefile.defs defines no CC).
CC      := aarch64-linux-gnu-gcc
CFLAGS  := -ffreestanding -nostdlib -Wall -march=$(MARCH) -I../hv

.PHONY: all qemu-run run verify verify-m2 verify-m3 qemu-run-el2 qemu-run-hv \
	qemu-run-smp verify-smp test-serial test-boot-helpers test-smp test-npt test-fb test-x86-decode test-linux-boot test-llm-engine clean
all: kernel.elf

boot.o: boot.S linker.ld
	$(AS) $(ASFLAGS) boot.S -o boot.o

# m136: the full EL2 hypervisor kernel = boot.S + the arch-split hv/ C layer +
# smp_arm64.S (worker-pool AP entry).  gcc drives the link: -lgcc supplies the
# atomic outline helpers cortex-a72 needs (m124 lesson).  boot.o's LOCAL
# secondary_entry (boot-proof SMP) and smp_arm64.o's GLOBAL secondary_entry
# (worker pool) coexist — ELF file-local symbols do not collide across objects.
HV_C_OBJS := serial.o boot_helpers.o npt.o smp.o x86_decode.o linux_boot.o \
	llm_engine.o surgeon.o fb.o main.o
HV_HEADERS := $(wildcard ../hv/*.h) ../../shared/arm64/Makefile.defs

# m137: linux_boot.c is pure-integer DTB/Image building.  gcc vectorised a
# 64-byte copy inside fdt_build_synth with NEON v28-v31 and spilled them to an
# 8-byte-aligned scratch; at EL1 with SCTLR_EL1.A=1 (reset) the 128-bit ldr q
# on that 8-aligned slot took an alignment fault (ESR 0x96000021, DFSC=0x21).
# -mgeneral-regs-only (linux_boot.o only, via $@ filter) keeps DTB codegen
# NEON-free so the fault cannot depend on .bss layout.  Other hv TUs
# (llm_engine/fb) keep NEON.
$(HV_C_OBJS): %.o: ../hv/%.c $(HV_HEADERS)
	$(CC) $(CFLAGS) $(if $(filter linux_boot.o,$@),-mgeneral-regs-only) -c $< -o $@

smp_arm64.o: ../hv/smp_arm64.S
	$(AS) $(ASFLAGS) $< -o $@

kernel.elf: boot.o $(HV_C_OBJS) smp_arm64.o linker.ld
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o $@ \
	  boot.o $(HV_C_OBJS) smp_arm64.o -lgcc

# m136: run the real EL2 hypervisor.  The guest Linux Image (05-ebpf-jev
# testbed, Debian 6.12 arm64 — the same sample test_linux_boot validates
# against) is loaded at GUEST_IMAGE_PA (boot.S .equ) via -device loader; the
# DTB is qemu's auto-generated one (x0, saved by _start into g_dtb_addr).
# -smp 2 so r1_smp_init brings up the worker pool.
# m137: + initramfs at GUEST_INITRD_PA and root.ext4 as a virtio-blk disk so
# the guest (DTB linux,initrd-* + bootargs init=/jev-init root=/dev/vda)
# reaches userspace; timeout raised for the longer boot.
# m138: + virtio-9p workspace share (05-ebpf-jev/) so /jev-init's
# modprobe 9pnet_virtio (from rootfs /lib/modules) + mount 9p workspace
# succeeds and testbed/guest-run.sh is reachable at /work/testbed/;
# jev_job=boot makes guest-run.sh exit 0 early -> JEV_GUEST_SUCCESS.
# timeout raised for the TCG-slow switch_root path.
qemu-run-hv: kernel.elf
	timeout 600 qemu-system-aarch64 -M virt,virtualization=on -cpu $(QEMU_CPU) \
	  -smp 2 -m 512M -nographic -kernel kernel.elf \
	  -device loader,file=../../05-ebpf-jev/testbed/vmlinuz,addr=0x41000000 \
	  -device loader,file=../../05-ebpf-jev/testbed/initrd,addr=0x5A000000 \
	  -drive file=../../05-ebpf-jev/testbed/root.ext4,format=raw,if=none,id=hd0,snapshot=on \
	  -device virtio-blk-device,drive=hd0 \
	  -fsdev local,id=jev,path=../../05-ebpf-jev,security_model=none \
	  -device virtio-9p-device,fsdev=jev,mount_tag=workspace

qemu-run: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic \
	  -kernel kernel.elf

run: qemu-run

verify: kernel.elf
	bash tests/verify_m1.sh

# milestone 2: EL2 ('Ring -1') execution — virt's virtualization=on
# boots the flat image at EL2 (default off = EL1).
qemu-run-el2: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt,virtualization=on -cpu $(QEMU_CPU) -m 512M -nographic \
	  -kernel kernel.elf

verify-m2: kernel.elf
	bash tests/verify_m2.sh

# milestone 3: guest entry/exit (VMRUN/#VMEXIT pair) under EL2.
verify-m3: kernel.elf
	bash tests/verify_m3.sh

# SMP bring-up probe (round-90): PSCI CPU_ON releases the secondary.
qemu-run-smp: kernel.elf
	timeout 15 qemu-system-aarch64 -M virt,virtualization=on -cpu $(QEMU_CPU) \
	  -smp 2 -m 512M -nographic -kernel kernel.elf

# milestone 4 (partial): PSCI conduit solved + SMP bring-up via CPU_ON.
verify-smp: kernel.elf
	bash tests/verify_smp.sh

# m122: hv/serial.c AArch64 port runtime test.  Builds the hv C serial module
# (PL011 MMIO serial_init/putc + the portable kprintf/hv_strlen/hv_strcmp core)
# with a bare-metal C entry, runs it under qemu, and prints four kprintf lines.
# The entry stub encodes two lessons -- see hv/test_serial.c: qemu -kernel
# provides no usable SP, and kprintf's variadic prologue saves q0-q7 so FP/SIMD
# must be enabled before any printf-family call.
test-serial:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/test_serial.c
	$(AS) $(ASFLAGS) ../hv/test_serial_start.S -o test_serial_start.o
	$(LD) -T linker.ld -o test_serial.elf serial.o test_serial.o test_serial_start.o
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_serial.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'hv-serial|hex=|str='; printf '%s\n' "$$out" | grep -q '\[hv-serial\] DONE' && echo 'test-serial: PASS -- PL011 serial + kprintf(%x/%d/%u/%s/%5d) + hv_strlen/hv_strcmp verified' || { echo 'test-serial: FAIL'; exit 1; }

# m123: ARM64 boot-helper layer runtime test (read_tsc / flush_host_tlb /
# enable_avx2_cpu).  Builds boot_helpers.c + the serial console + a bare-metal
# C test, runs under qemu, checks for PASS.  enable_avx2_cpu is exercised from
# a COLD FP state (the entry stub does not pre-enable FP), so the CPACR_EL1.FPEN
# write is a real test rather than a no-op.
test-boot-helpers:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_boot_helpers.c
	$(AS) $(ASFLAGS) ../hv/test_boot_helpers_start.S -o test_boot_helpers_start.o
	$(LD) -T linker.ld -o test_boot_helpers.elf serial.o boot_helpers.o test_boot_helpers.o test_boot_helpers_start.o
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_boot_helpers.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'boot-helpers|enable_avx2|read_tsc|flush_host'; printf '%s\n' "$$out" | grep -q '\[boot-helpers\] PASS' && echo 'test-boot-helpers: PASS -- read_tsc(CNTVCT_EL0)/flush_host_tlb(TLBI)/enable_avx2_cpu(CPACR_EL1) verified' || { echo 'test-boot-helpers: FAIL'; exit 1; }

# m124: ARM64 SMP worker-pool runtime test (smp.c PSCI CPU_ON + smp_arm64.S
# secondary_entry + ap_c_entry job loop).  Builds the hv C SMP module with the
# serial console + boot helpers + a bare-metal C test, runs under qemu -smp 2
# (EL1, HVC PSCI conduit per 02 kernel.S), and checks that the secondary comes
# online and a dispatched job runs on both cores.  The link goes through gcc
# (not bare ld) with -lgcc because cortex-a72 is ARMv8.0 with no FEAT_LSE, so
# gcc lowers the 64-bit atomics in smp.c to libgcc's __aarch64_ldadd/ldset
# outline helpers; boot_helpers.c stubs the __getauxval that libgcc's
# lse-init.o constructor would otherwise pull from libc.
test-smp:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/smp.c ../hv/test_smp.c
	$(AS) $(ASFLAGS) ../hv/smp_arm64.S -o smp_arm64.o
	$(AS) $(ASFLAGS) ../hv/test_smp_start.S -o test_smp_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_smp.elf serial.o boot_helpers.o smp.o smp_arm64.o test_smp.o test_smp_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -smp 2 -m 512M -nographic -kernel test_smp.elf 2>&1)"; printf '%s\n' "$$out" | grep -E '\[smp\]|r1_smp|counter='; printf '%s\n' "$$out" | grep -q '\[smp\] PASS' && echo 'test-smp: PASS -- PSCI CPU_ON secondary online + r1_smp_dispatch ran on both cores' || { echo 'test-smp: FAIL'; exit 1; }


# m125: ARM64 NPT/guest-memory runtime test (npt.c stage-2 npt_init + the
# stage-1 guest_gva_to_gpa walk + guest_read/write_gva).  Builds the hv C NPT
# module with the serial console + boot helpers + a bare-metal C test that
# builds a synthetic stage-1 table (L1->L2->L3) and verifies the stage-2
# HV/LLM arena punch-out.  Same gcc -nostdlib -lgcc link as test-smp.
test-npt:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/npt.c ../hv/test_npt.c
	$(AS) $(ASFLAGS) ../hv/test_npt_start.S -o test_npt_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_npt.elf serial.o boot_helpers.o npt.o test_npt.o test_npt_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_npt.elf 2>&1)"; printf '%s\n' "$$out" | grep -E '\[npt\]|guest_|npt_init'; printf '%s\n' "$$out" | grep -q '\[npt\] PASS' && echo 'test-npt: PASS -- stage-1 L1->L2->L3 walk + guest_read/write_gva + stage-2 npt_init arena punch-out' || { echo 'test-npt: FAIL'; exit 1; }


# m126: ARM64 framebuffer runtime test (fb.c).  fb.c is pure portable C (no
# arch guards -- compiled clean for AArch64 with -Wall -Wextra UNCHANGED), so
# this builds it with the serial console (hv_snprintf/hv_strcmp/kprintf) +
# boot helpers (enable_avx2_cpu for kprintf FP prologue) + a bare-metal C test
# that renders into a synthetic in-RAM framebuffer and checks pixels
# bit-exactly against FONT_8X16.
test-fb:
	$(CC) $(CFLAGS) -c ../hv/fb.c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_fb.c
	$(AS) $(ASFLAGS) ../hv/test_fb_start.S -o test_fb_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_fb.elf fb.o serial.o boot_helpers.o test_fb.o test_fb_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_fb.elf 2>&1)"; printf '%s\n' "$$out" | grep -E '\[fb\]|^  fb_'; printf '%s\n' "$$out" | grep -q '\[fb\] PASS' && echo 'test-fb: PASS -- fb_init defaults + fb_put_pixel/bounds clip + fb_fill_rect + fb_draw_border + FONT_8X16 glyph/str bit-exact' || { echo 'test-fb: FAIL'; exit 1; }


# m127: ARM64 instruction-length decoder test (x86_decode.c).  A64 instructions
# are fixed 4 bytes, so x86_decode_len on AArch64 returns 4/-1; this builds it
# with the serial console + boot helpers + a bare-metal C test pinning the
# fixed-length contract surgeon.c will rely on.  Same gcc -nostdlib -lgcc link
# as the other hv tests.
test-x86-decode:
	$(CC) $(CFLAGS) -c ../hv/x86_decode.c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_x86_decode.c
	$(AS) $(ASFLAGS) ../hv/test_x86_decode_start.S -o test_x86_decode_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_x86_decode.elf x86_decode.o serial.o boot_helpers.o test_x86_decode.o test_x86_decode_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_x86_decode.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'x86-decode|^  '; printf '%s\n' "$$out" | grep -q '\[x86-decode\] PASS' && echo 'test-x86-decode: PASS -- A64 fixed 4B length contract (window>=4 -> 4, else -1, content-independent)' || { echo 'test-x86-decode: FAIL'; exit 1; }

# m128: ARM64 linux_boot rewrite test.  linux_boot.c (DTB /memory + Image
# header parse, big-endian FDT walker) + the serial console + boot helpers,
# with a real 64-byte guest Image header sample (hv/test_linux_boot_image.h,
# generated from 05-ebpf-jev/testbed/vmlinuz).  The start stub saves qemu's x0
# (DTB per booting.rst) for the real-DTB path; the synthetic-FDT round-trip
# and the no-DTB fallback carry the test when x0 is absent.
test-linux-boot:
	$(CC) $(CFLAGS) -mgeneral-regs-only -c ../hv/linux_boot.c
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_linux_boot.c
	$(AS) $(ASFLAGS) ../hv/test_linux_boot_start.S -o test_linux_boot_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_linux_boot.elf linux_boot.o serial.o boot_helpers.o test_linux_boot.o test_linux_boot_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_linux_boot.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'linux-boot|LBOOT|^  '; printf '%s\n' "$$out" | grep -q '\[linux-boot\] PASS' && echo 'test-linux-boot: PASS -- ARM64 Image header + DTB /memory parse + guest init contract (real vmlinuz sample)' || { echo 'test-linux-boot: FAIL'; exit 1; }

# m129: ARM64 llm_engine kernel-layer test.  test_llm_engine.c #includes
# llm_engine.c (single TU -- the kernel functions are static), so the .c is
# NOT compiled separately.  Golden tables (fp16/sqrt bits) are Python-generated
# from real IEEE semantics (hv/test_llm_engine_golden.h, #316).  The dot
# reference = the file's OWN scalar dequant (semantic ground truth); the NEON
# dots must match within tolerance (4-lane accumulation order differs from
# scalar -- tolerance, not bit-exactness).  Fixed-seed LCG synthetic data.
# m132 adds T17 (arch-split attention/residual helpers vs scalar references:
# QK score tolerance, VO-accum/residual bit-exact) and T18 (end-to-end
# transformer_forward NEON vs a scalar reference forward on a synthetic Q4_K/Q6_K
# model; pos=0 self-contained, tolerance for accumulation order).
# m133 adds T19 (generate batched-prefill forward vs sequential transformer_forward
# reference, tolerance) and T20 (generate e2e determinism); R1LlmState gains
# aligned(16) so partial-init struct zeroing (NEON str q) stays 16-aligned.
test-llm-engine:
	$(CC) $(CFLAGS) -c ../hv/serial.c ../hv/boot_helpers.c ../hv/test_llm_engine.c
	$(AS) $(ASFLAGS) ../hv/test_llm_engine_start.S -o test_llm_engine_start.o
	$(CC) -nostdlib -Wl,--build-id=none -T linker.ld -o test_llm_engine.elf serial.o boot_helpers.o test_llm_engine.o test_llm_engine_start.o -lgcc
	@out="$$(timeout 15 qemu-system-aarch64 -M virt -cpu $(QEMU_CPU) -m 512M -nographic -kernel test_llm_engine.elf 2>&1)"; printf '%s\n' "$$out" | grep -E 'llm-engine|^  '; printf '%s\n' "$$out" | grep -q '\[llm-engine\] PASS' && echo 'test-llm-engine: PASS -- ARM64 Q4_K/Q6_K dot + dequant + rmsnorm + fp16/sqrt + matmul + init/tokenizer + transformer_forward + generate (golden + tolerance)' || { echo 'test-llm-engine: FAIL'; exit 1; }

clean:
	rm -f *.o kernel.elf test_serial.elf test_boot_helpers.elf test_smp.elf test_npt.elf test_fb.elf test_x86_decode.elf test_linux_boot.elf test_llm_engine.elf
