#!/usr/bin/env python3
"""Static AAPCS64 covenant check: report functions that WRITE x19-x28 without
saving/restoring them.  Written after apply_uasm_patches silently lost its
n_lines/n_blocks because parse_patch_header used w24/w25 as accumulators
without saving them (memory RETRO #296) — a bug invisible to direct unit calls
since a bare test has no live callee-saved state to destroy."""
import re, sys

WRITERS = ('mov','movz','movk','add','sub','mul','smul','udiv','and','orr','eor','neg','lsl','lsr','asr',
           'ldr','ldrb','ldrh','ldrsb','ldrsh','sxtw','sxtx','madd','msub','csel','mvn')

def audit(path):
    txt = open(path, encoding='utf-8', errors='replace').read()
    parts = re.split(r'\n(?=([a-zA-Z_][\w.]*):\n)', txt)
    out = []
    for i in range(1, len(parts), 2):
        name, body = parts[i], parts[i+1]
        if not re.match(r'^[a-z_][\w]*$', name) or ('.size ' + name) not in body:
            continue
        body = body[:body.index('.size ' + name)]
        saved = set()
        for m in re.finditer(r'(?:stp|ldp)\s+x(\d+),\s*x(\d+)', body):
            saved.add(int(m.group(1))); saved.add(int(m.group(2)))
        for m in re.finditer(r'(?:str|ldr)\s+x(\d+),\s*\[sp', body):
            saved.add(int(m.group(1)))
        touched = set()
        for line in body.split('\n'):
            line = line.strip()
            m = re.match(r'(\w+)\s+(.*)', line)
            if not m or m.group(1) not in WRITERS:
                continue
            ops = [o.strip() for o in m.group(2).split(',')]
            for o in ops[:2 if line.startswith(('stp','ldp')) else 1]:
                mm = re.match(r'[wx](\d+)$', o)
                if mm:
                    touched.add(int(mm.group(1)))
        miss = sorted(r for r in touched if 19 <= r <= 28 and r not in saved)
        if miss:
            out.append((name, miss))
    return out

rc = 0
for f in sys.argv[1:]:
    bad = audit(f)
    if bad:
        rc = 1
        for n, m in bad:
            print("%s: %s writes x%s without saving it" % (f, n, ','.join(map(str, m))))
    else:
        print("%s: clean" % f)
sys.exit(rc)
