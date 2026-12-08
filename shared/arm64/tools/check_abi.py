#!/usr/bin/env python3
"""Static AAPCS64 covenant check: report functions that WRITE x19-x28 or the
callee-saved SIMD lanes v8-v15 without saving/restoring them.

Born from apply_uasm_patches silently losing n_lines/n_blocks because
parse_patch_header used w24/w25 as accumulators without saving them (RETRO
#296) -- a violation of that shape is invisible to a direct unit call, since a
bare test keeps nothing live in the registers it corrupts.  v8-v15 are watched
for the same reason: x86-64 makes all sixteen xmm registers caller-saved while
AAPCS64 makes v8-v15 callee-saved, so a mechanical SSE->NEON mapping that
reaches for xmm8..xmm15 breaks the contract silently (#288, inventory #323).

Region model, settled after three wrong attempts:
  * every column-0 label ends the previous region -- otherwise a region swallows
    the code of its neighbours, which both hid findings and invented them;
  * a region that contains a `ret` is a function and owes the contract itself,
    whether or not the file declares it (local helpers such as print_u64 are
    real functions and have no .globl);
  * a region without `ret` is jump-threaded (uasm.S generates one per opcode,
    entered and left with b) and its writes are charged to the nearest preceding
    function, whose prologue is what honours them.
The count of inspected functions is printed, because a check that inspected
nothing must not read as a pass (RETRO #322).

Usage: check_abi.py FILE[.S] ...        exit 0 = no findings
"""
import re
import sys

WRITERS = ('mov', 'movz', 'movk', 'add', 'sub', 'mul', 'smul', 'udiv', 'and', 'orr',
           'eor', 'neg', 'lsl', 'lsr', 'asr', 'ldr', 'ldrb', 'ldrh', 'ldrsb', 'ldrsh',
           'sxtw', 'sxtx', 'madd', 'msub', 'csel', 'mvn', 'ccmp')
VWRITERS = ('mov', 'fmov', 'ldr', 'ld1', 'dup', 'ins', 'movi', 'mvni', 'not', 'neg',
            'abs', 'bsl', 'bif', 'bit', 'bis', 'eor', 'tbl', 'tbx', 'ext', 'zip1',
            'zip2', 'uzp1', 'uzp2', 'trn1', 'trn2', 'fadd', 'fsub', 'fmul', 'fdiv',
            'fmla', 'fmsla', 'mla', 'mls', 'smmla', 'ummla', 'pmull', 'pmull2',
            'sha1c', 'sha1h', 'sha256h', 'sha256h2', 'aesd', 'aese', 'aesimc')
XMIN, XMAX, VMIN, VMAX = 19, 28, 8, 15

LABEL = re.compile(r'^([A-Za-z_][\w.]*):\s*(?:;.*)?$')
RET = re.compile(r'^\s+ret\b', re.M)
STP_PAIR = re.compile(r'(?:stp|ldp)\s+([xqd])(\d+),\s*[xqd](\d+),\s*\[sp')
STR_ONE = re.compile(r'(?:str|ldr)\s+([xqd])(\d+),\s*\[sp')
ST1 = re.compile(r'st1\s*\{([^}]*)\}')


def scan(body, touched_x, touched_v):
    """Add this region's writes to the given sets."""
    for raw in body.split('\n'):
        line = raw.split('/*')[0].strip()
        if not line or line.startswith(';'):
            continue
        m = re.match(r'(\w+)\s+(.*)', line)
        if not m:
            continue
        op, rest = m.group(1), m.group(2)
        ops = [o.strip() for o in rest.split(',')]
        if op in WRITERS:
            for o in ops[:2 if op in ('stp', 'ldp') else 1]:
                # a 32-bit write to wN destroys xN as well, so both spellings
                # count as touching the register (the first version of this
                # matcher looked only at x operands and missed parse_patch_header)
                mm = re.match(r'^[wx](\d+)$', o)
                if mm:
                    touched_x.add(int(mm.group(1)))
        if op in VWRITERS and ops:
            mm = re.match(r'^[vdbhs](\d+)(?:\.\w+)?(?:\[\d+\])?$', ops[0])
            if mm:
                touched_v.add(int(mm.group(1)))


def saved(body):
    sx, sv = set(), set()
    for m in STP_PAIR.finditer(body):
        lane, a, b = m.group(1), int(m.group(2)), int(m.group(3))
        (sx if lane == 'x' else sv).update((a, b))
    for m in STR_ONE.finditer(body):
        lane, a = m.group(1), int(m.group(2))
        (sx if lane == 'x' else sv).add(a)
    for m in ST1.finditer(body):
        for t in m.group(1).split(','):
            mm = re.match(r'\s*[vdbhs](\d+)', t)
            if mm:
                sv.add(int(mm.group(1)))
    return sx, sv


# ---------------------------------------------------------------------------
# Frame slot map.  A callee-saved register whose save slot collides with another
# store is invisible to the "writes but did not save" rule -- both sides look
# symmetric -- yet the caller gets a corrupted register back.  zapp_vsnprintf
# shipped for five waves with `str x30, [sp,#136]` inside the byte range covered
# by `stp x27, x28, [sp,#128]`, and nothing caught it until a caller happened to
# hold a live x28 across the call (batch B6: llen came back as a code address).
# ---------------------------------------------------------------------------
CS_X = set(range(19, 29)) | {30}          # x19-x28 plus the link register
CS_V = set(range(8, 16))                  # v8-v15 / q8-q15


def _eff(line, cur):
    """Effective byte offset of an [sp]-relative store, tracking pre-index `!` and
    post-index `, #N` writebacks, which otherwise read as bogus overlaps: two
    consecutive `stp ..., [sp,#-16]!` push to different addresses."""
    m = re.search(r'\[sp(?:,\s*#(-?\d+))?\]!', line)
    if m:
        k = int(m.group(1) or 0)
        return cur + k, cur + k
    m = re.search(r'\[sp\],\s*#(-?\d+)', line)
    if m:
        return cur, cur + int(m.group(1))
    m = re.search(r'\[sp(?:,\s*#(-?\d+))?\]', line)
    if m:
        return cur + int(m.group(1) or 0), cur
    return None, cur


def frame_slots(text):
    """Slot map of a function's PROLOGUE only: the straight-line run of instructions
    before the first branch, return or jump target.  Real callee saves live there,
    and a whole-body scan would walk several `sub sp` sites on different paths and
    invent overlaps.  A label at column zero counts as a jump target for the same
    reason."""
    frame = None
    slots = []
    cur = 0
    simple = True                      # no writeback forms -> the frame bound is checkable
    body = []
    for line in text.split('\n')[1:]:      # line 1 is the function's own label
        if re.match(r'^\S', line) or re.match(r'^\s+(b|bl|blr|br|cbz|cbnz|tbz|tbnz|ret)\b', line) \
                or re.match(r'^\s+b\.\w+', line):
            break
        body.append(line)
    for no, line in enumerate(body, 2):
        m = re.match(r'\s*sub\s+sp,\s*sp,\s*#(\d+)\s*$', line)
        if m:
            cur -= int(m.group(1))
            if frame is None:
                frame = int(m.group(1))
            continue
        m = re.match(r'\s*add\s+sp,\s*sp,\s*#(\d+)\s*$', line)
        if m:
            cur += int(m.group(1))
            continue
        m = re.match(r'\s*(stp|ldp)\s+([xwd])(\d+),\s*([xwd])(\d+),\s*(.*)$', line)
        if m:
            sz = 16 if m.group(2) in 'dq' else 8
            off, new = _eff(line, cur)
            if off is None:
                continue
            if new != cur:
                simple = False
            cur = new
            if m.group(1) == 'stp':
                slots.append((off, off + sz, m.group(2) + m.group(3), no))
                slots.append((off + sz, off + 2 * sz, m.group(4) + m.group(5), no))
            continue
        m = re.match(r'\s*(str|ldr)\s+([xwdq])(\d+),\s*(.*)$', line)
        if m and m.group(1) == 'str':
            off, new = _eff(line, cur)
            if off is None:
                continue
            if new != cur:
                simple = False
            cur = new
            sz = 4 if m.group(2) == 'w' else 8 if m.group(2) == 'x' else 16
            slots.append((off, off + sz, m.group(2) + m.group(3), no))
    return (frame if simple else None), slots


def check_slots_text(name, text):
    out = []
    frame, slots = frame_slots(text)
    for lo, hi, reg, no in slots:
        n = re.sub(r'^[xwdq]', '', reg)
        callee = (n.isdigit() and int(n) in CS_X) or (reg[0] in 'dq' and int(n) in CS_V)
        if not callee:
            continue
        if frame is not None and hi > frame:
            out.append('%s: save slot of %s at [sp,#%d] runs past the %d-byte frame'
                       % (name, reg, lo, frame))
        for lo2, hi2, reg2, no2 in slots:
            if (lo2, reg2) >= (lo, reg):      # report each colliding pair exactly once
                continue
            if lo2 < hi and hi2 > lo:
                out.append('%s: %s saved at [sp,#%d] (line %d) overlaps %s at [sp,#%d] '
                           '(line %d) -- one of the two comes back wrong'
                           % (name, reg, lo, no, reg2, lo2, no2))
                break
    return out


def audit(path):
    lines = open(path, encoding='utf-8', errors='replace').read().split('\n')
    labels = [(n, LABEL.match(l).group(1)) for n, l in enumerate(lines)
              if LABEL.match(l)]
    spans = [(n, (labels[i + 1][0] if i + 1 < len(labels) else len(lines)), name)
             for i, (n, name) in enumerate(labels)]

    funcs = {}                       # name -> [own body, [charged bodies]]
    order = []
    current = None
    for start, stop, name in spans:
        body = '\n'.join(lines[start:stop])
        if RET.search(body):
            funcs[name] = [body, []]
            order.append(name)
            current = name
        elif current is not None:
            funcs[current][1].append(body)

    findings = []
    for name in order:
        own, charged = funcs[name]
        tx, tv = set(), set()
        scan(own, tx, tv)
        for b in charged:
            scan(b, tx, tv)
        sx, sv = saved(own)
        miss = sorted(r for r in tx if XMIN <= r <= XMAX and r not in sx)
        vmiss = sorted(r for r in tv if VMIN <= r <= VMAX and r not in sv)
        # x30 is not callee-saved by contract: a function that CALLS must park its
        # own return address.  x86-64 needs no bookkeeping because `call` pushes it,
        # so "the x86 original pushed nothing" is precisely the shape of this bug
        # (RETRO #281, which bit a third time in ui_init_split_screen).
        whole = own + '\n' + '\n'.join(charged)
        calls = re.search(r'^\s+bl\b|^\s+blr\b', whole, re.M)
        keeps = re.search(r'(?:stp|ldp|str)\s+x\d+,\s*x30,\s*\[sp', whole) or \
                re.search(r'(?:stp|ldp|str)\s+x30,\s*x\d+,\s*\[sp', whole) or \
                re.search(r'(?:str|ldr)\s+x30,\s*\[sp', whole)
        notes = [] if (not calls or keeps) else ['calls without saving x30']
        notes = notes + check_slots_text(name, own)
        if miss or vmiss or notes:
            findings.append((name, miss, vmiss, notes))
    return findings, len(order)


rc = 0
for f in sys.argv[1:]:
    bad, nf = audit(f)
    print('%s: %d functions inspected%s' % (f, nf, '' if not bad else ', FINDINGS:'))
    if bad:
        rc = 1
        for n, m, vm, ex in bad:
            parts = list(ex)
            if m:
                parts.append('writes x%s without saving' % ','.join(map(str, m)))
            if vm:
                parts.append('writes v%s without saving' % ','.join(map(str, vm)))
            print('   %s: %s' % (n, ' / '.join(parts)))
sys.exit(rc)
