#!/usr/bin/env python3
"""Static AAPCS64 covenant check: report functions that WRITE x19-x28 without
saving/restoring them.  Written after apply_uasm_patches silently lost its
n_lines/n_blocks because parse_patch_header used w24/w25 as accumulators
without saving them (memory RETRO #296) — a bug invisible to direct unit calls
since a bare test has no live callee-saved state to destroy."""
import re, sys

WRITERS = ('mov','movz','movk','add','sub','mul','smul','udiv','and','orr','eor','neg','lsl','lsr','asr',
           'ldr','ldrb','ldrh','ldrsb','ldrsh','sxtw','sxtx','madd','msub','csel','mvn')
# AdvSIMD: v8-v15 (b/h/s/d/q variants) are callee-saved under AAPCS64, exactly
# like x19-x28 -- a violation there is invisible until some caller notices, and
# NEON-heavy inference code is where it bites (memory RETRO #288).
VWRITERS = ('mov','fmov','ldr','ld1','ld2','ld3','ld4','dup','ins','movi','mvni','not','neg',
            'abs','bsl','bsl2','bif','bit','bis','eor','xor','orr','and','tbl','tbx','ext',
            'zip1','zip2','uzp1','uzp2','trn1','trn2','fadd','fsub','fmul','fdiv','fmla','fmsla',
            'mla','mls','smmla','ummla','sqrdmlah','pmull','pmull2','sha1c','sha1h','sha1su0',
            'sha1su1','sha256h','sha256h2','sha256su0','sha256su1','aesd','aese','aesimc','aesimc')
VLANES = ('b','h','s','d','q','v')
VMIN, VMAX = 8, 15

def audit(path):
    txt = open(path, encoding='utf-8', errors='replace').read()
    lines = txt.split('\n')
    # top-level labels (not .L locals) start a function body
    starts = [n for n, l in enumerate(lines) if re.match(r'^[A-Za-z_][\w.]*:\s*(#.*)?$', l)]
    out = []
    for idx, st in enumerate(starts):
        en = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        name = lines[st][:-1]
        body = '\n'.join(lines[st:en])
        saved, vsaved = set(), set()
        for m in re.finditer(r'(?:stp|ldp)\s+x(\d+),\s*x(\d+),\s*\[sp', body):
            saved.add(int(m.group(1))); saved.add(int(m.group(2)))
        for m in re.finditer(r'(?:str|ldr)\s+x(\d+),\s*\[sp', body):
            saved.add(int(m.group(1)))
        for m in re.finditer(r'(?:stp|ldp)\s+[qd](\d+),\s*[qd](\d+),\s*\[sp', body):
            vsaved.add(int(m.group(1))); vsaved.add(int(m.group(2)))
        for m in re.finditer(r'(?:str|ldr)\s+[qd](\d+),\s*\[sp', body):
            vsaved.add(int(m.group(1)))
        for m in re.finditer(r'st1\s*\{([^}]*)\}', body):
            for t in m.group(1).split(','):
                mm = re.match(r'\s*[vdbhs](\d+)', t)
                if mm:
                    vsaved.add(int(mm.group(1)))
        touched, vtouched = set(), set()
        for line in body.split('\n'):
            line = line.split('/*')[0].split(';')[0].strip()
            m = re.match(r'(\w+)\s+(.*)', line)
            if not m:
                continue
            op, rest = m.group(1), m.group(2)
            ops = [o.strip() for o in rest.split(',')]
            if op in WRITERS:
                for o in ops[:2 if op in ('stp', 'ldp') else 1]:
                    mm = re.match(r'[wx](\d+)$', o)
                    if mm:
                        touched.add(int(mm.group(1)))
            if op in VWRITERS:
                mm = re.match(r'[vdbhs](\d+)(?:\.\w+)?(?:\[\d+\])?$', ops[0])
                if mm:
                    vtouched.add(int(mm.group(1)))
        miss = sorted(r for r in touched if 19 <= r <= 28 and r not in saved)
        vmiss = sorted(r for r in vtouched if VMIN <= r <= VMAX and r not in vsaved)
        if miss or vmiss:
            out.append((name, miss, vmiss))
    return out, len(starts)

rc = 0
for f in sys.argv[1:]:
    bad, nf = audit(f)
    print("%s: %d functions inspected%s" % (f, nf, "" if not bad else ", FINDINGS:"))
    if bad:
        rc = 1
        for n, m, vm in bad:
            print("   %s %s%s" % (n,
                  ("writes x" + ','.join(map(str, m)) + " without saving") if m else "",
                  (" / writes v" + ','.join(map(str, vm)) + " (callee-saved) without saving") if vm else ""))
sys.exit(rc)
