#!/usr/bin/env python3
"""Static AAPCS64 covenant check: report functions that WRITE x19-x28 or the
callee-saved SIMD lanes v8-v15 without saving/restoring them.

Written after apply_uasm_patches silently lost its n_lines/n_blocks because
parse_patch_header used w24/w25 as accumulators without saving them (memory
RETRO #296): a violation of that shape is invisible to a direct unit call,
because a bare test keeps nothing live in the registers it corrupts.

Why it watches v8-v15 too: x86-64 makes all sixteen xmm registers
caller-saved, while AAPCS64 makes v8-v15 callee-saved, so a mechanical
SSE->NEON mapping that reaches for xmm8..xmm15 breaks the contract silently
(RETRO #288, inventory in fact #323).

Region model: a top-level label starts a new function only if the file declares
it (.globl/.weak/.type @function); an undeclared label -- a jump-threaded
sub-routine entered and left with b, as uasm.S generates per opcode -- is
charged to the enclosing declared function, whose prologue is the one that has
to honour those writes.  The tool prints how many functions it inspected, so a
"clean" run over zero functions cannot be mistaken for a proof (RETRO #322).

Usage: check_abi.py FILE[.S] ...        exit 0 = no findings
"""
import re
import sys

WRITERS = ('mov', 'movz', 'movk', 'add', 'sub', 'mul', 'smul', 'udiv', 'and', 'orr',
           'eor', 'neg', 'lsl', 'lsr', 'asr', 'ldr', 'ldrb', 'ldrh', 'ldrsb', 'ldrsh',
           'sxtw', 'sxtx', 'madd', 'msub', 'csel', 'mvn', 'ccmp')
VWRITERS = ('mov', 'fmov', 'ldr', 'ld1', 'ld2', 'ld3', 'ld4', 'dup', 'ins', 'movi',
            'mvni', 'not', 'neg', 'abs', 'bsl', 'bsl2', 'bif', 'bit', 'bis', 'eor',
            'xor', 'orr', 'and', 'tbl', 'tbx', 'ext', 'zip1', 'zip2', 'uzp1', 'uzp2',
            'trn1', 'trn2', 'fadd', 'fsub', 'fmul', 'fdiv', 'fmla', 'fmsla', 'mla',
            'mls', 'smmla', 'ummla', 'sqrdmlah', 'pmull', 'pmull2', 'sha1c', 'sha1h',
            'sha1su0', 'sha1su1', 'sha256h', 'sha256h2', 'sha256su0', 'sha256su1',
            'aesd', 'aese', 'aesimc', 'sha1q', 'sqdmulh', 'sqrdmulh')
VMIN, VMAX = 8, 15
XMIN, XMAX = 19, 28

DECL = re.compile(r'\s*\.(?:globl|weak|type)\s+([A-Za-z_][\w.]*)')
LABEL = re.compile(r'^([A-Za-z_][\w.]*):\s*(?:;.*)?$')
STP_PAIR_X = re.compile(r'(?:stp|ldp)\s+x(\d+),\s*x(\d+),\s*\[sp')
STP_PAIR_Q = re.compile(r'(?:stp|ldp)\s+[qd](\d+),\s*[qd](\d+),\s*\[sp')
STR_X = re.compile(r'(?:str|ldr)\s+x(\d+),\s*\[sp')
STR_Q = re.compile(r'(?:str|ldr)\s+[qd](\d+),\s*\[sp')
ST1 = re.compile(r'st1\s*\{([^}]*)\}')
OPERAND = re.compile(r'^([wx])(\d+)$')
VOPERAND = re.compile(r'^[vdbhs](\d+)(?:\.\w+)?(?:\[\d+\])?$')


def audit(path):
    lines = open(path, encoding='utf-8', errors='replace').read().split('\n')
    declared = {m.group(1) for l in lines for m in [DECL.match(l)] if m}
    labels = [(n, m.group(1)) for n, l in enumerate(lines) for m in [LABEL.match(l)] if m]

    # owner per label, then region = owner's labels up to the next new owner
    owners, owner = [], None
    for n, name in labels:
        if name in declared:
            owner = name
        owners.append(owner)
    regions = {}
    for i, (n, name) in enumerate(labels):
        o = owners[i]
        if o is None:
            continue
        # extend while the following labels stay charged to the same owner
        j = i + 1
        while j < len(labels) and owners[j] == o:
            j += 1
        stop = labels[j][0] if j < len(labels) else len(lines)
        if o in regions:
            regions[o] = (regions[o][0], max(regions[o][1], stop))
        else:
            regions[o] = (n, stop)

    findings = []
    for name, (start, stop) in regions.items():
        body = '\n'.join(lines[start:stop])
        saved, vsaved = set(), set()
        for rx, into in ((STP_PAIR_X, saved), (STR_X, saved),
                         (STP_PAIR_Q, vsaved), (STR_Q, vsaved)):
            for m in rx.finditer(body):
                for g in m.groups():
                    into.add(int(g))
        for m in ST1.finditer(body):
            for t in m.group(1).split(','):
                mm = re.match(r'\s*[vdbhs](\d+)', t)
                if mm:
                    vsaved.add(int(mm.group(1)))
        touched, vtouched = set(), set()
        for raw in body.split('\n'):
            line = raw.split('/*')[0].split(';', 1)[0].strip() if not raw.strip().startswith(';') else ''
            m = re.match(r'(\w+)\s+(.*)', line)
            if not m:
                continue
            op, rest = m.group(1), m.group(2)
            ops = [o.strip() for o in rest.split(',')]
            if op in WRITERS:
                for o in ops[:2 if op in ('stp', 'ldp') else 1]:
                    mm = OPERAND.match(o)
                    if mm and mm.group(1) == 'x':
                        touched.add(int(mm.group(2)))
            if op in VWRITERS and ops:
                mm = VOPERAND.match(ops[0])
                if mm:
                    vtouched.add(int(mm.group(1)))
        miss = sorted(r for r in touched if XMIN <= r <= XMAX and r not in saved)
        vmiss = sorted(r for r in vtouched if VMIN <= r <= VMAX and r not in vsaved)
        if miss or vmiss:
            findings.append((name, miss, vmiss))
    return findings, len(regions)


rc = 0
for f in sys.argv[1:]:
    bad, nf = audit(f)
    print('%s: %d functions inspected%s' % (f, nf, '' if not bad else ', FINDINGS:'))
    if bad:
        rc = 1
        for n, m, vm in bad:
            parts = []
            if m:
                parts.append('writes x%s without saving' % ','.join(map(str, m)))
            if vm:
                parts.append('writes v%s (callee-saved) without saving' % ','.join(map(str, vm)))
            print('   %s: %s' % (n, ' / '.join(parts)))
sys.exit(rc)
