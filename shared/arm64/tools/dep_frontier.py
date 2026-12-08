#!/usr/bin/env python3
"""Transitive porting frontier: BFS the call graph from one x86 label and report every
function still missing from the arm64 image, with its source size.

dep_census answers "what does this function need"; this answers "how much is there
before I can start", which is the question a multi-level tree (the BPE encoder, say)
otherwise answers only after one round per level.

Cross-check: the depth-0 row of the frontier report must agree with dep_census for the
same label, so the two tools contradict each other loudly if either parser drifts.
"""

import argparse
import re
import subprocess
import sys
from collections import deque

CALL = re.compile(r'call\s+([^\s;]+)')
LABEL = re.compile(r'^([A-Za-z_][\w.]*):')
REG = re.compile(r'^(?:r[0-9]{1,2}[bpdwl]?|e[a-z]{2}x|[a-d]l|[a-d]x|sp|bp|si|di|x[0-9]{1,2}'
                 r'|w[0-9]{1,2}|q[0-9]{1,2}|v[0-9]{1,2}|z[0-9])$', re.I)


def index(sources):
    """label -> (file, start line, end line)"""
    out = {}
    for f in sources:
        lines = open(f, encoding='utf-8', errors='replace').read().split('\n')
        starts = [(m.group(1), i) for i, l in enumerate(lines) for m in [LABEL.match(l)] if m]
        for k, (name, i) in enumerate(starts):
            end = starts[k + 1][1] if k + 1 < len(starts) else len(lines)
            if name not in out:                     # first definition wins
                out[name] = (f, i, end, lines)
    return out


def targets(ix, name):
    f, i, end, lines = ix[name]
    seg = '\n'.join(lines[i:end])
    seen = []
    for m in CALL.finditer(seg):
        t = m.group(1)
        if t.startswith('[') or REG.match(t) or t in seen:
            continue
        seen.append(t)
    return seen, end - i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('seed', help='label to start from')
    ap.add_argument('--src', default='src', help='directory of NASM sources')
    ap.add_argument('--elf', default='arm64/kernel.elf')
    ap.add_argument('--max', type=int, default=400, help='cap on visited nodes')
    a = ap.parse_args()

    import glob
    ix = index(sorted(glob.glob(a.src + '/*.asm')))
    have = set()
    nm = subprocess.run(['nm', a.elf], capture_output=True, text=True)
    if nm.returncode:
        sys.exit('nm %s failed' % a.elf)
    for line in nm.stdout.split('\n'):
        parts = line.split()
        if len(parts) == 3:
            have.add(parts[2])

    q = deque([a.seed])
    depth = {a.seed: 0}
    missing_rows = []
    known_rows = []
    while q:
        n = q.popleft()
        if n not in ix:
            missing_rows.append((depth[n], n, 'NOT IN SOURCES', 0))
            continue
        t, nl = targets(ix, n)
        row = (depth[n], n, ix[n][0], nl)
        (known_rows if n in have else missing_rows).append(row)
        for c in t:
            if c not in depth and len(depth) < a.max:
                depth[c] = depth[n] + 1
                q.append(c)

    print('seed %s: %d nodes visited, %d already ported, %d missing'
          % (a.seed, len(depth), len(known_rows), len(missing_rows)))
    tot = sum(r[3] for r in missing_rows if isinstance(r[3], int) and r[2] != 'NOT IN SOURCES')
    print('missing source lines total: %d' % tot)
    for d, n, f, nl in sorted(missing_rows):
        print('   depth %d  %-32s %5s lines  %s' % (d, n, nl, f))
    if missing_rows:
        print('(depth 0 row must match dep_census for the same seed)')
    return 1 if missing_rows else 0


if __name__ == '__main__':
    sys.exit(main())
