#!/usr/bin/env python3
"""Compare GB10 resident parallel prefill with serial q4_step prefill.

Run in 00-engine/kernels/sm121:
  make GB10=1 RESIDENT=1 DUMP_LOGITS=1 MAIN="$MAIN" PLE="$PLE"
  python3 -B tests/test_prefill.py "$MAIN" "$PLE" --build build

Temporary --wrap=q4_prefill calls q4_step. Four lengths with COUNT=4
must match first-step logits bytes and greedy IDs. The first ID is the
first-index greedy argmax, non-finite logits are rejected, and EOM IDs
stop generation. Optional --reference PATH also compares each length
plus scalar prompt length 1 against a separately built prior resident
DUMP_LOGITS=1 binary.
"""
import argparse
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

SCORES, COUNT = 248320, 4
LENGTHS = (9, 16, 17, 20)
STOP_IDS = (248044, 248046)
OBJECTS = ("main graph mixer ple loader quant attention syscalls math "
           "channel cache matvec experts").split()
STUB = """\
    .text
    .globl  __wrap_q4_prefill
    .type   __wrap_q4_prefill, %function
__wrap_q4_prefill:
    stp     x30, x19, [sp, #-48]!
    stp     x20, x21, [sp, #16]
    mov     x19, x0
    mov     w20, w1
    mov     w21, w2
.Lloop:
    cbz     w21, .Ldone
    mov     x0, x19
    mov     w1, w20
    mov     w2, wzr
    bl      q4_step
    add     w20, w20, #1
    sub     w21, w21, #1
    b       .Lloop
.Ldone:
    ldp     x20, x21, [sp, #16]
    ldp     x30, x19, [sp], #48
    ret
    .size   __wrap_q4_prefill, .-__wrap_q4_prefill
"""


def first_greedy(label, raw):
    best = -math.inf
    best_id = 0
    for index, (value,) in enumerate(struct.iter_unpack("<f", raw)):
        if not math.isfinite(value):
            raise SystemExit("%s: non-finite logit at index %d" % (label, index))
        if value > best:
            best = value
            best_id = index
    return best_id


def run_case(label, exe, argv):
    p = subprocess.run([str(exe)] + argv, capture_output=True)
    if p.returncode:
        raise SystemExit("%s: exit %d" % (label, p.returncode))
    if len(p.stderr) != SCORES * 4:
        raise SystemExit("%s: stderr %d != %d" %
                         (label, len(p.stderr), SCORES * 4))
    lines = p.stdout.splitlines()
    ids = [int(line) for line in lines if line.isdigit()]
    if (not 1 <= len(ids) <= COUNT or len(ids) != len(lines)
            or max(ids) >= SCORES
            or (len(ids) < COUNT and ids[-1] not in STOP_IDS)
            or any(token in STOP_IDS for token in ids[:-1])):
        raise SystemExit("%s: bad token output %r" % (label, lines))
    if ids[0] != first_greedy(label, p.stderr):
        raise SystemExit("%s: first ID %d != greedy logits" % (label, ids[0]))
    return p.stderr, ids


def compare(length, kind, parallel, baseline):
    pe, pt = parallel
    be, bt = baseline
    if pe != be:
        score = next(i for i, (a, b) in enumerate(zip(pe, be)) if a != b) // 4
        raise SystemExit("len=%d parallel vs %s: first score mismatch at %d" %
                         (length, kind, score))
    if pt != bt:
        raise SystemExit("len=%d parallel vs %s: tokens parallel=%r %s=%r" %
                         (length, kind, pt, kind, bt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_gguf", type=Path)
    parser.add_argument("ple_gguf", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--reference", type=Path, metavar="PATH",
                        help="prior resident logits binary to compare")
    args = parser.parse_args()
    main_path, ple_path, build = (
        p.expanduser().resolve() for p in (args.main_gguf, args.ple_gguf, args.build))
    cli = (build / "qwen4-gb10-resident-logits").resolve()
    ref = None
    if args.reference is not None:
        try:
            ref = args.reference.expanduser().resolve()
        except (OSError, RuntimeError):
            parser.error("--reference cannot be resolved: %s" % args.reference)
        if not ref.exists():
            parser.error("--reference not found: %s" % args.reference)
        if not ref.is_file():
            parser.error("--reference is not a regular file: %s" % args.reference)
        if not os.access(ref, os.X_OK):
            parser.error("--reference is not executable: %s" % args.reference)
        if ref == cli or (cli.exists() and os.path.samefile(ref, cli)):
            parser.error("--reference must not be the test executable")
    objs = [build / "gb10-resident/logits" / (n + ".o") for n in OBJECTS]
    objs += [build / "gb10-resident-head/head.o"]
    with tempfile.TemporaryDirectory(prefix="q4_prefill_test_") as td:
        stub, serial = Path(td) / "stub.o", Path(td) / "serial"
        subprocess.run(["as", "--fatal-warnings", "-march=armv8-a", "-o", str(stub), "-"],
                       input=STUB.encode(), check=True)
        subprocess.run(["ld", "-z", "noexecstack", "-static", "-nostdlib",
                        "--wrap=q4_prefill", "-o", str(serial), str(stub)] +
                       [str(p) for p in objs], check=True)
        cases = [(length, True) for length in LENGTHS]
        if ref is not None:
            cases.append((1, False))
        for length, check_serial in cases:
            ids = [(i * 10 + 1) % SCORES for i in range(length)]
            argv = ["--preload", str(main_path), str(ple_path), str(COUNT), *map(str, ids)]
            parallel = run_case("parallel %d" % length, cli, argv)
            if check_serial:
                compare(length, "serial", parallel,
                        run_case("serial %d" % length, serial, argv))
            if ref is not None:
                compare(length, "reference", parallel,
                        run_case("reference %d" % length, ref, argv))
            print("len=%-2d tokens=%r PASS" % (length, parallel[1]))
    print("gb10 parallel prefill: %d lengths PASS" % len(cases))


if __name__ == "__main__":
    main()
