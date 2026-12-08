#!/usr/bin/env python3
"""Porting dependency census: what does one x86 function still need?

Parse a function's segment out of a NASM source, collect its `call` targets, and check
each one against the linked arm64 image.  Run it before porting, so the work is bounded
by measurement instead of by the size of the source file, and run it again on whatever
it reports as missing -- the frontier usually shrinks after one level, as it did for
run_ai_pipeline (23 of 24 targets already present).

Two traps it handles, both of which bit real censuses:
  * `call r10` / `call qword [rbx+24]` is an indirect call, not a symbol; counting those
    as missing dependencies cries wolf and wastes a round.
  * the arm64 port deliberately keeps x86 helper NAMES (rope_apply_avx2 is an A64
    implementation called that way), so a name that looks unported may exist; this tool
    answers existence against the linked image, not against naming conventions.
"""

import argparse
import re
import subprocess
import sys

# x86-64 and AArch64 register names, used to reject indirect-call operands
REG = re.compile(
    r'^(?:r[0-9]{1,2}[bpdwl]?|e[a-z]{2}x|[a-d]l|[a-d]x|sp|bp|si|di|x[0-9]{1,2}|'
    r'w[0-9]{1,2}|q[0-9]{1,2}|v[0-9]{1,2}|z[0-9])$', re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', help='NASM file to read')
    ap.add_argument('label', help='function label to start at (its own line)')
    ap.add_argument('--elf', default='arm64/kernel.elf', help='linked image to test against')
    ap.add_argument('--max-lines', type=int, default=4000, help='safety bound for the scan')
    a = ap.parse_args()

    lines = open(a.src, encoding='utf-8', errors='replace').read().split('\n')
    starts = [i for i, l in enumerate(lines) if l.startswith(a.label + ':')]
    if not starts:
        sys.exit('%s: label not found in %s' % (a.src, a.label))
    start = starts[0]
    end = len(lines)
    for i in range(start + 1, min(start + a.max_lines, len(lines))):
        if re.match(r'^[A-Za-z_][\w.]*:', lines[i]):
            end = i
            break
    seg = '\n'.join(lines[start:end])

    targets = []
    for m in re.finditer(r'call\s+([^\s;]+)', seg):
        t = m.group(1).strip()
        if t.startswith('[') or REG.match(t):        # indirect: a register or memory
            continue
        if t not in targets:
            targets.append(t)

    have = set()
    out = subprocess.run(['nm', a.elf], capture_output=True, text=True)
    if out.returncode:
        sys.exit('nm %s failed: %s' % (a.elf, out.stderr.strip()))
    for line in out.stdout.split('\n'):
        parts = line.split()
        if len(parts) == 3:
            have.add(parts[2])

    missing = [t for t in targets if t not in have]
    print('%s: %d source lines, %d direct call targets, %d missing from %s'
          % (a.label, end - start, len(targets), len(missing), a.elf))
    for t in missing:
        print('   MISSING %s' % t)
    present = [t for t in targets if t in have]
    if present:
        print('   present: %s' % ', '.join(present))
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
