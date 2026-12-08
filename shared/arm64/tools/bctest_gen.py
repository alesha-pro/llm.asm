#!/usr/bin/env python3
"""Build a native (Pi4/aarch64) behavioral test for bpe_encode_chunk + bpe_lookup_merge.

Code under test is *extracted verbatim* from 06-zero-app-os/arm64/zapp_llm.S, so this
cannot drift from what ships.  Expectations come from a C model written from the x86
source (src/zapp_llm.asm:1419); the golden values are the model's, not my guesses.

BC_MUT=<name> patches one deliberate bug into the extracted copy (never the shipped
file) so the test can certify it actually bites.  Every mutation must be found: a
pattern that no longer matches is reported, not silently ignored.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ASM = os.path.join(ROOT, "06-zero-app-os", "arm64", "zapp_llm.S")

MUTS = {
    "signed_rank": ("    b.hs    .Lbc_scan_next", "    b.ge    .Lbc_scan_next",
                    "rank compared signed -> the 0xFFFFFFFF sentinel looks smallest"),
    "no_rescan":   ("    b       .Lbc_outer", "    b       .Lbc_emit",
                    "buffer shifts but the scan never restarts"),
    "clamp64":     ("    mov     w22, #128", "    mov     w22, #64",
                    "buf cap lowered: the 200-byte case must notice"),
    "no_clamp":    ("    mov     w7, w21", "    nop",
                    "max_out ignored: emitted becomes n"),
}

lines = open(ASM).read().split("\n")

def grab(label):
    start = next(i for i, l in enumerate(lines) if l == label + ":")
    end = next(i for i in range(start, len(lines))
               if lines[i].strip().startswith(".size") and label in lines[i])
    return lines[start:end + 1]

sets = [l for l in lines if re.match(r"\.set (BMZ_|BC_)", l)]
body = grab("bpe_lookup_merge") + [""] + grab("bpe_encode_chunk") + [""] + [
    "/* test-only: the asm returns three things (w0/w1/w2); C reads one. */",
    "    .globl probe_merge",
    "probe_merge:",
    "    stp     x29, x30, [sp, #-32]!",
    "    mov     x29, sp",
    "    str     x3, [sp, #16]",
    "    bl      bpe_lookup_merge",
    "    ldr     x3, [sp, #16]",
    "    str     w0, [x3, #0]",
    "    str     w1, [x3, #4]",
    "    str     w2, [x3, #8]",
    "    ldp     x29, x30, [sp], #32",
    "    ret",
    "    .size probe_merge, .-probe_merge",
]

mut = os.environ.get("BC_MUT", "")
if mut:
    if mut not in MUTS:
        sys.exit("unknown mutation %r (have: %s)" % (mut, ",".join(sorted(MUTS))))
    old, new, why = MUTS[mut]
    txt = "\n".join(body)
    n = txt.count(old)
    if n != 1:
        sys.exit("mutation %s: pattern %r found %d times, expected 1 -- test is stale" % (mut, old, n))
    body = txt.replace(old, new).split("\n")
    print("MUTATION %s applied: %s" % (mut, why))

fn = (["    .text", "    .balign 4", ".equ ST_BYTE_TO_TOK, 0x018"] + sets
      + ["    .globl bpe_lookup_merge", "    .globl bpe_encode_chunk"] + body)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "fn.S")
open(OUT, "w").write("\n".join(fn) + "\n")
print("extracted %d asm lines, %d constants" % (len(body), len(sets)))
