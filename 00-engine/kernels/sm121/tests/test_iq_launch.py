#!/usr/bin/env python3
"""Offline GB10 IQ launch guard regression: stdin = u64 op + 144-byte node.
Only head.o and in-test channel stubs link. A valid launch reaches gb_open
(stub exits VALID_EXIT); a rejected launch returns GB_ERR_ARGS.
"""
import argparse, shlex, struct, subprocess, sys, tempfile
from pathlib import Path

IQ_IDS = (16, 17, 18, 21, 22, 29)
DOWN_IDS = (16, 17, 18, 21, 22)
TABLE, VALID_EXIT, GB_ERR_ARGS = 0x40000, 77, 1
LAUNCH, START, BATCH = 0, 1, 2
GU = dict(k=2048, m=512, shift=9, stride=0)
DOWN = dict(k=512, m=2048, shift=11, stride=512)
CHANNEL_SYMBOLS = {"gb_open", "gb_alloc", "gb_alloc_intermediate", "gb_fifo", "gb_put", "gb_doorbell", "gb_token"}

STUB = """\
    .text
    .globl gb_open, gb_alloc, gb_alloc_intermediate
gb_open:
    mov     x0, #77
    b       .Lexit
gb_alloc:
gb_alloc_intermediate:
    mov     x0, xzr
    ret
    .globl _start
_start:
    sub     sp, sp, #160
    mov     x0, #0
    mov     x1, sp
    mov     x2, #152
    mov     x8, #63
    svc     #0
    cmp     x0, #152
    b.ne    .Lbad
    ldr     x9, [sp]
    add     x1, sp, #8
    cmp     x9, #2
    b.eq    .Lbatch
    ldr     w0, [x1, #128]
    ldr     w2, [x1, #132]
    ldr     w3, [x1, #136]
    cmp     x9, #1
    b.eq    .Lstart
    bl      gb_launch
    b       .Lexit
.Lstart:
    bl      gb_start
    b       .Lexit
.Lbatch:
    mov     x0, x1
    mov     w1, #1
    bl      gb_launch_batch
.Lexit:
    mov     x8, #93
    svc     #0
.Lbad:
    mov     x0, #2
    b       .Lexit
    .data
    .balign 8
    .globl gb_fifo, gb_put, gb_doorbell, gb_token
gb_fifo:     .quad 0
gb_put:      .quad 0
gb_doorbell: .quad 0
gb_token:    .word 0
    .section .note.GNU-stack,"",@progbits
"""


def node(kid, grid, k, m, shift, stride, table=0, marker=0, gy=1):
    args = [0x100000, 0x200000, 0x300000, table, k | (marker << 32),
            110, m, shift, stride, 0, 0, 0x500000, 0, 0, 0, 0]
    return struct.pack("<16Q4I", *args, kid, grid, 128, gy)


def build_cases():
    cases = []
    def ok(name, op, raw):
        cases.append((name, op, raw, VALID_EXIT))
    def reject(name, raw, op=LAUNCH):
        cases.append(("reject_" + name, op, raw, GB_ERR_ARGS))

    for kid in IQ_IDS:
        ok("direct_id%d" % kid, LAUNCH, node(kid, 1, 256, 4, 1, 1))
        ok("scalar_gu_id%d" % kid, LAUNCH, node(kid, 1024, table=TABLE, **GU))
        ok("group_gu_start_id%d" % kid, START, node(kid, 2048, table=TABLE, **GU))
        ok("tile_gu_id%d" % kid, LAUNCH, node(kid, 16384, table=TABLE, marker=8, **GU))
        reject("missing_marker_id%d" % kid, node(kid, 16384, table=TABLE, **GU))
    for kid in DOWN_IDS:
        ok("scalar_down_id%d" % kid, LAUNCH, node(kid, 4096, table=TABLE, **DOWN))
        ok("tile_down_id%d" % kid, LAUNCH, node(kid, 32768, table=TABLE, marker=8, **DOWN))
    reject("tile_down_id29", node(29, 32768, table=TABLE, marker=8, **DOWN))
    ok("direct_table0_large_grid", LAUNCH, node(16, 62080, 8192, 248320, 1, 1))
    ok("scalar_partial_gu", LAUNCH, node(16, 1, table=TABLE, **GU))
    ok("scalar_partial_down", LAUNCH, node(16, 1024, table=TABLE, **DOWN))
    ok("non_iq_id0", LAUNCH, node(0, 1, 1, 2048, 0, 0, marker=8))
    ok("excluded_iq_id23", LAUNCH, node(23, 12345, 512, 512, 8, 0, table=TABLE, marker=8))
    ok("tile_start_id16", START, node(16, 16384, table=TABLE, marker=8, **GU))
    reject("missing_marker_start_id16", node(16, 16384, table=TABLE, **GU), START)
    ok("batch_scalar_id16", BATCH, node(16, 2048, table=TABLE, **GU))
    ok("batch_tile_down_id21", BATCH, node(21, 32768, table=TABLE, marker=8, **DOWN))
    reject("batch_missing_marker_id16", node(16, 16384, table=TABLE, **GU), BATCH)
    reject("batch_tile_id29_down", node(29, 32768, table=TABLE, marker=8, **DOWN), BATCH)

    tile_gu = dict(kid=16, grid=16384, table=TABLE, marker=8, **GU)
    scalar_gu = dict(kid=16, grid=2048, table=TABLE, **GU)
    tile_down = dict(kid=16, grid=32768, table=TABLE, marker=8, **DOWN)
    scalar_down = dict(kid=16, grid=4096, table=TABLE, **DOWN)
    for label, base, marker in (("tile_gu", tile_gu, 9), ("scalar_gu", scalar_gu, 7)):
        reject("%s_marker_%d" % (label, marker), node(**{**base, "marker": marker}))
    reject("tile_gu_no_table", node(**{**tile_gu, "table": 0}))
    reject("marker_on_direct_table0", node(16, 1, 256, 4, 1, 1, marker=8))
    for label, base, grids in (("tile_gu", tile_gu, (1024, 2048, 16383, 16385)),
                               ("tile_down", tile_down, (32767, 32769))):
        for grid in grids:
            reject("%s_grid_%d" % (label, grid), node(**{**base, "grid": grid}))
    for label, base, change in (("scalar_gu_id16_grid_2049", scalar_gu, {"grid": 2049}),
                                ("scalar_down_id16_grid_4097", scalar_down, {"grid": 4097}),
                                ("scalar_down_id21_grid_8192", scalar_down, {"kid": 21, "grid": 8192})):
        reject(label, node(**{**base, **change}))
    for label, base, bad in (
            ("tile_gu", tile_gu, {"k": 1024, "m": 513, "shift": 8, "stride": 512}),
            ("tile_down", tile_down, {"k": 1024, "m": 1024, "shift": 10, "stride": 0}),
            ("scalar_gu", scalar_gu, {"k": 1024, "m": 513, "shift": 8, "stride": 1}),
            ("scalar_down", scalar_down, {"k": 256, "m": 1024, "shift": 10, "stride": 256})):
        for field, value in bad.items():
            reject("%s_%s" % (label, field), node(**{**base, field: value}))
    return cases


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-compile", default="", metavar="PREFIX",
                        help="tool prefix such as aarch64-linux-gnu-")
    parser.add_argument("--runner", default="",
                        help="command prefix for the static test, e.g. qemu-aarch64 -cpu cortex-a72")
    parser.add_argument("head_o", nargs="?", type=Path,
                        help="head.o path (default: build/gb10-resident-head/head.o relative to the sm121 directory)")
    args = parser.parse_args()
    if args.head_o is None:
        args.head_o = Path(__file__).resolve().parent.parent / "build/gb10-resident-head/head.o"
    else:
        args.head_o = args.head_o.expanduser().resolve()
    return args


def main():
    args = parse_args()
    head_o = args.head_o
    if not head_o.is_file():
        raise SystemExit("head object not found: %s" % head_o)
    prefix = args.cross_compile
    nm = prefix + "nm"
    assembler = prefix + "as"
    linker = prefix + "ld"
    runner = shlex.split(args.runner)
    nm_out = subprocess.check_output([nm, "-u", str(head_o)], text=True)
    names = {line.split()[-1] for line in nm_out.splitlines() if line.strip()}
    if names != CHANNEL_SYMBOLS:
        raise SystemExit("unexpected undefined symbols: %s" % ", ".join(sorted(names)))
    cases = build_cases()
    with tempfile.TemporaryDirectory(prefix="q4_iq_launch_") as td:
        tmp = Path(td)
        stub_o, exe = tmp / "stub.o", tmp / "iq_launch_test"
        subprocess.run([assembler, "-march=armv8-a", "--fatal-warnings",
                        "-o", str(stub_o), "-"], input=STUB.encode(), check=True)
        subprocess.run([linker, "-static", "-nostdlib", "-z", "noexecstack",
                        "-o", str(exe), str(stub_o), str(head_o)], check=True)
        failures = []
        for name, op, raw, expect in cases:
            proc = subprocess.run(runner + [str(exe)], input=struct.pack("<Q", op) + raw,
                                  capture_output=True, timeout=10)
            if proc.returncode != expect:
                failures.append((name, expect, proc.returncode))
    print("%s: %d/%d cases passed" % (head_o, len(cases) - len(failures), len(cases)))
    for name, expect, got in failures:
        print("FAIL %s: expected exit %d, got %d" % (name, expect, got))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
