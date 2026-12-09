/* test_serial.c -- m122: runtime proof that hv/serial.c ports cleanly to
 * AArch64.  Exercises the two halves of the port:
 *   - the PL011 MMIO serial_init/serial_putc (x86 COM1 port-I/O replaced by
 *     memory-mapped writes -- the same UART0 the EL2 boot.S uses), and
 *   - the portable freestanding kprintf / hv_strlen / hv_strcmp pure-C core
 *     that compiles unchanged for both __x86_64__ and __aarch64__.
 *
 * The entry stub lives in test_serial_start.S, which does two things a C
 * _start cannot:
 *   1. sets SP -- qemu -kernel hands the kernel no usable stack (boot.S sets
 *      SP_el2 from its own stack_top for the same reason), and gcc ignores
 *      __attribute__((naked)) on AArch64, so a C _start would emit
 *      `stp x29,x30,[sp,..]` against a garbage SP and fault immediately; and
 *   2. enables FP/SIMD (CPACR_EL1.FPEN=0b11, plus CPTR_EL2.TFP/TDA at EL2).
 *      This is the subtle one: kprintf is VARIADIC, so gcc emits an
 *      unconditional q0-q7 save in its prologue (AAPCS64 makes a variadic
 *      callee save every incoming vararg register, even for all-integer
 *      calls).  With FP off that vector store traps -- and kprintf is the
 *      first code here to touch a vector register, so it died silently while
 *      the integer/MMIO serial_putc path looked fine.  Lesson for every
 *      bare-metal port: any printf-family call drags in FP/SIMD state.
 *
 * Build + run:
 *   aarch64-linux-gnu-gcc    -ffreestanding -nostdlib -Wall -I. -c serial.c test_serial.c
 *   aarch64-linux-gnu-as     -march=armv8-a test_serial_start.S -o test_serial_start.o
 *   aarch64-linux-gnu-ld -T ../arm64/linker.ld -o test_serial.elf \
 *       serial.o test_serial.o test_serial_start.o
 *   qemu-system-aarch64 -M virt -cpu cortex-a72 -m 512M -nographic \
 *       -kernel test_serial.elf
 * Expected: the four kprintf lines, then a park loop (qemu times out). */
#include "types.h"

void hv_test_main(void) {
    serial_init();
    kprintf("[hv-serial] m122 AArch64 PL011 port test\n");
    kprintf("  hex=0x%x dec=%d unsigned=%u\n", 0xDEADBEEF, -42, 4242u);
    kprintf("  str=%s pad=[%5d] strlen=%d strcmp=%d\n", "ok", 7,
            (int)hv_strlen("hello"), hv_strcmp("ab", "ab"));
    kprintf("[hv-serial] DONE\n");
}