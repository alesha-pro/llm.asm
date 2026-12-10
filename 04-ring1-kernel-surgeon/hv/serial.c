#include "types.h"
#include <stdarg.h>

#if defined(__x86_64__)
#define COM1 0x3F8

void serial_init(void) {
    outb(COM1 + 1, 0x00); // Disable interrupts
    outb(COM1 + 3, 0x80); // Enable DLAB
    outb(COM1 + 0, 0x01); // 115200 baud lo
    outb(COM1 + 1, 0x00); // 115200 baud hi
    outb(COM1 + 3, 0x03); // 8N1
    outb(COM1 + 2, 0xC7); // FIFO
    outb(COM1 + 4, 0x0B); // IRQs enabled, RTS/DSR set
}

void serial_putc(char c) {
    if (c == '\n') {
        while ((inb(COM1 + 5) & 0x20) == 0) {}
        outb(COM1, '\r');
    }
    while ((inb(COM1 + 5) & 0x20) == 0) {}
    outb(COM1, (uint8_t)c);
}
#elif defined(__aarch64__)
/* m122: qemu virt PL011 -- the same UART0 (0x09000000) the EL2 boot.S writes
 * to.  AArch64 has no port I/O, so this is plain MMIO.  PL011 r1p5 offsets:
 * DR=0x00, FR=0x18 (TXFF bit5=0x20, RXFE bit4=0x10), IBRD=0x24, FBR=0x28,
 * LCR_H=0x2C, CR=0x30.  Baud 115200 @ 24 MHz UARTCLKREF (qemu virt): the
 * divisor 24e6/(16*115200)=13.02 -> IBRD=13, FBR=1.  (qemu's chardev emits
 * regardless of baud -- boot.S prints with no init at all -- but a correct
 * divisor keeps RX honest and the port faithful to the COM1 sequence.) */
#define PL011_BASE 0x09000000UL
/* m122: DR is a 32-bit access.  The asm probe in test_serial_start.S writes it
 * with `str w12` and prints; the first C draft used a uint8_t (strb) and the
 * port went silent -- qemu's PL011 model decodes the data register on word
 * accesses, so match the probe's width.  FR/IBRD/FBR/LCRH/CR are word-wide. */
#define PL011_DR   (*(volatile uint32_t *)(PL011_BASE + 0x00))
#define PL011_FR   (*(volatile uint32_t *)(PL011_BASE + 0x18))
#define PL011_IBRD (*(volatile uint32_t *)(PL011_BASE + 0x24))
#define PL011_FBR  (*(volatile uint32_t *)(PL011_BASE + 0x28))
#define PL011_LCRH (*(volatile uint32_t *)(PL011_BASE + 0x2C))
#define PL011_CR   (*(volatile uint32_t *)(PL011_BASE + 0x30))

void serial_init(void) {
    PL011_CR = 0;            /* disable during reconfiguration */
    PL011_IBRD = 13;         /* 115200 baud integer divisor */
    PL011_FBR = 1;           /* fractional divisor */
    PL011_LCRH = 0x070;      /* WLS=8bit (bits[6:5]=11 -> 0x60) | FEN (0x10)
                              * = 8N1 + FIFO.  (0x330 -- the first guess -- set
                              * WLS=01/6-bit and left TXE untested.) */
    PL011_CR = 0x1801;       /* UARTEN | TXE(bit11) | RXE(bit12).  0x301 set
                              * UARTEN|CTSE|RTSE but not TXE, so TX never ran. */
}

void serial_putc(char c) {
    /* PL011 FR bit5 = TXFF (TX FIFO *Full*: 1 = full, wait).  NOTE the polarity
     * is the OPPOSITE of x86 COM1 LSR bit5 = THRE (Transmit Holding *Empty*:
     * 1 = empty, go) -- same bit position, inverted meaning.  The x86 code waits
     * `while ((LSR & 0x20) == 0)`; here that inverts to a deadlock (an empty FIFO
     * reads TXFF=0, so `== 0` spins forever and never writes).  Match boot.S's
     * `tst w2,#0x20; b.ne` -- wait WHILE TXFF is set, write when clear. */
    if (c == '\n') {
        while ((PL011_FR & 0x20) != 0) { }   /* wait while TX FIFO full */
        PL011_DR = '\r';
    }
    while ((PL011_FR & 0x20) != 0) { }
    PL011_DR = (uint8_t)c;
}
#endif

/* m122: portable freestanding mem/str (pure C, both arches -- were between the
 * old COM1 block and serial_init; kept unguarded, they never touched I/O). */
void *hv_memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    while (n--) *p++ = (uint8_t)c;
    return dst;
}

void *hv_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n--) *d++ = *s++;
    return dst;
}

void *hv_memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else if (d > s) {
        d += n;
        s += n;
        while (n--) *--d = *--s;
    }
    return dst;
}

/* m136: freestanding libc-compat wrappers.  gcc lowers C struct assignment
 * (surgeon.c's `h = g_hint`, R1ContextHint ~600 B) and some builtins to
 * memcpy/memset/memmove CALLS.  The x86 build inlines them under -mno-sse,
 * but the ARM64 NEON backend emits real calls, so the kernel image needs
 * these symbols or the link fails with "undefined reference to memcpy".
 * Thin wrappers over the existing hv_ implementations (identical signatures). */
void *memcpy(void *dst, const void *src, size_t n) { return hv_memcpy(dst, src, n); }
void *memset(void *dst, int c, size_t n) { return hv_memset(dst, c, n); }
void *memmove(void *dst, const void *src, size_t n) { return hv_memmove(dst, src, n); }

size_t hv_strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

int hv_strcmp(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return (int)(uint8_t)*a - (int)(uint8_t)*b;
}

int hv_strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != b[i] || a[i] == 0)
            return (int)(uint8_t)a[i] - (int)(uint8_t)b[i];
    }
    return 0;
}

void serial_puts(const char *s) {
    while (*s) serial_putc(*s++);
}

typedef struct {
    char *buf;
    size_t cap;
    size_t pos;
    bool to_serial;
} FmtOut;

static void fmt_emit(FmtOut *o, char c) {
    if (o->to_serial) {
        serial_putc(c);
    } else if (o->buf && o->pos + 1 < o->cap) {
        o->buf[o->pos] = c;
    }
    o->pos++;
}

static void fmt_uint(FmtOut *o, uint64_t val, int base, int width, char pad, bool upper) {
    char tmp[32];
    const char *digs = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    int n = 0;
    if (val == 0) {
        tmp[n++] = '0';
    } else {
        while (val) {
            tmp[n++] = digs[val % (uint64_t)base];
            val /= (uint64_t)base;
        }
    }
    while (n < width) {
        fmt_emit(o, pad);
        width--;
    }
    while (n > 0) fmt_emit(o, tmp[--n]);
}

static int hv_vformat(FmtOut *o, const char *fmt, va_list ap) {
    for (; *fmt; fmt++) {
        if (*fmt != '%') {
            fmt_emit(o, *fmt);
            continue;
        }
        fmt++;
        char pad = ' ';
        if (*fmt == '0') { pad = '0'; fmt++; }
        int width = 0;
        while (*fmt >= '0' && *fmt <= '9') {
            width = width * 10 + (*fmt - '0');
            fmt++;
        }
        bool is_long = false;
        while (*fmt == 'l') { is_long = true; fmt++; }
        switch (*fmt) {
            case 's': {
                const char *s = va_arg(ap, const char *);
                if (!s) s = "(null)";
                while (*s) fmt_emit(o, *s++);
                break;
            }
            case 'c':
                fmt_emit(o, (char)va_arg(ap, int));
                break;
            case 'd': {
                int64_t v = is_long ? va_arg(ap, int64_t) : (int64_t)va_arg(ap, int32_t);
                if (v < 0) { fmt_emit(o, '-'); v = -v; }
                fmt_uint(o, (uint64_t)v, 10, width, pad, false);
                break;
            }
            case 'u': {
                uint64_t v = is_long ? va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, uint32_t);
                fmt_uint(o, v, 10, width, pad, false);
                break;
            }
            case 'x':
            case 'X': {
                uint64_t v = is_long ? va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, uint32_t);
                fmt_uint(o, v, 16, width, pad, *fmt == 'X');
                break;
            }
            case 'p': {
                uint64_t v = (uint64_t)(uintptr_t)va_arg(ap, void *);
                fmt_emit(o, '0'); fmt_emit(o, 'x');
                fmt_uint(o, v, 16, 16, '0', false);
                break;
            }
            case '%':
                fmt_emit(o, '%');
                break;
            default:
                fmt_emit(o, '%');
                fmt_emit(o, *fmt);
                break;
        }
    }
    if (!o->to_serial && o->buf && o->cap > 0) {
        size_t end = o->pos < o->cap ? o->pos : (o->cap - 1);
        o->buf[end] = '\0';
    }
    return (int)o->pos;
}

void kprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    FmtOut o = { NULL, 0, 0, true };
    hv_vformat(&o, fmt, ap);
    va_end(ap);
}

int hv_snprintf(char *buf, size_t cap, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    FmtOut o = { buf, cap, 0, false };
    int r = hv_vformat(&o, fmt, ap);
    va_end(ap);
    return r;
}
