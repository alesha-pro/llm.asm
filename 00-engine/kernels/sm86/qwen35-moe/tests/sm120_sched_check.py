"""Static SM120 schedule checker for hand-written qwen35-moe kernels (no nvdisasm needed).

Walks every CFG path of each named kernel in an ELF kernels.o and flags:
  guard<13   guarded instr / SEL / FSEL / VOTE predicate read < 13 cycles after its ISETP/FSETP/VOTE
  raw-sb     read of a decoupled-load destination before its write scoreboard is waited
  waw-sb     write to a register a pending decoupled op will still write
  war-sb     write to a register a decoupled op may still read (PORTING_SM120 3.7/3.8)
  raw-lat    fixed-latency RAW closer than 4 (FMA->FMA) / 5 (anything with ALU or memory)
  cctl       CCTL.IVALL present
  misaligned 64/128/256-bit load/store register tuple, odd IMAD.WIDE / address pair
  desc-init  LDG/STG desc[URn] (L2 policy) with URn:URn+1 not set by UMOVs >= 6 cycles earlier
Also reports max register index + 1 (the kernel's register count before the +2 reserve).

python3 tests/sm120_sched_check.py build/kernels.o k_name [k_name ...]   (-DSASS_SM120 build)

A predicated load counts as pending on every path, so a register reused on the path
where its predicate was false is flagged too (k_moe_down_q5k_shared_accum shows 16).
I2F without a write barrier is treated as fixed latency, as EMIT_Q4K_DP4A_COMPUTE uses it.
"""
import struct, subprocess, sys, re

def sections(path):
    b = open(path, 'rb').read()
    shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3a)
    hdrs = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    out = {}
    for h in hdrs:
        n = b[stro + h[0]:b.index(b'\0', stro + h[0])].decode()
        out[n] = b[h[4]:h[4] + h[5]]
    return out

FMA = {0x224, 0x824, 0x225, 0x825, 0x223, 0x823, 0x220, 0x820, 0x221, 0x421, 0x226, 0x230, 0x231, 0x232}
DECOUPLED = {0x919, 0xb82, 0x245, 0x305, 0x308, 0xf89, 0x981, 0x97e, 0x984, 0x388, 0x986, 0x9a8, 0x309}
RZ = 255

def width(hi):
    c = (hi >> 9) & 7
    return {5: 2, 6: 4}.get(c, 1)

def decode(lo, hi):
    op = lo & 0xfff
    rd, ra, rb, rc = (lo >> 16) & 255, (lo >> 24) & 255, (lo >> 32) & 255, hi & 255
    d, s = [], []
    pd = ps = None
    if op in (0x919, 0xb82, 0x424): d = [rd]
    elif op == 0x210: d, s = [rd], [ra, rb, rc]
    elif op == 0x810: d, s = [rd], [ra, rc]
    elif op in (0x224, 0x226, 0x223, 0x219, 0x248): d, s = [rd], [ra, rb, rc]
    elif op in (0x824, 0x823): d, s = [rd], [ra, rc]
    elif op == 0x225: d, s = [rd, rd + 1], [ra, rb, rc, rc + 1]
    elif op == 0x825: d, s = [rd, rd + 1], [ra, rc, rc + 1]
    elif op == 0x819: d, s = [rd], [ra, rc]
    elif op == 0x812: d, s = [rd], [ra, rc]
    elif op == 0x212: d, s = [rd], [ra, rb, rc]
    elif op == 0x816: d, s = [rd], [ra, rc]
    elif op in (0x207, 0x208): d, s, ps = [rd], [ra, rb], (hi >> 23) & 7
    elif op == 0x20c: s, pd = [ra, rb], (hi >> 17) & 7
    elif op == 0x80c: s, pd = [ra], (hi >> 17) & 7
    elif op == 0x20b: s, pd = [ra, rb], (hi >> 17) & 7
    elif op == 0x806: d, pd, ps = [rd], (hi >> 17) & 7, (hi >> 23) & 7
    elif op in (0x309, 0x245, 0x305, 0x308): d, s = [rd], [rb]
    elif op == 0x230: d, s = [rd], [ra, rb]
    elif op in (0x221, 0x220, 0x209, 0x231, 0x232, 0x23e): d, s = [rd], [ra, rb] + ([rc] if op == 0x231 else [])
    elif op in (0x421, 0x820, 0x848): d, s = [rd], [ra]
    elif op == 0xf89: d, s = [rd], [ra]
    elif op == 0x981: d, s = [rd + i for i in range(width(hi))], [ra, ra + 1]
    elif op == 0x97e: d, s = [rd + i for i in range(4)] + [rc + i for i in range(4)], [ra, ra + 1]
    elif op == 0x984: d, s = [rd + i for i in range(width(hi))], [ra]
    elif op == 0x388: s = [ra] + [rb + i for i in range(width(hi))]
    elif op == 0x986: s = [ra, ra + 1] + [rb + i for i in range(width(hi))]
    elif op == 0x9a8: d, s = [rd], [ra, ra + 1, rb]
    d = [r for r in d if r != RZ]; s = [r for r in s if r != RZ]
    return op, d, s, pd, ps

def check(code, base, start, end, name):
    n = (end - start) // 16
    ins = []
    for i in range(n):
        lo, hi = struct.unpack_from('<QQ', code, start - base + 16 * i)
        ins.append((lo, hi))
    issues, maxreg = set(), -1
    # state: (wr {bar: frozenset regs}, rdp tuple of (rdbar, wrbar, regs), lat {reg: cycles left}, pdist {p: cycles})
    def key(st):
        wr, rdp, lat, pdist = st
        return (tuple(sorted((k, tuple(sorted(v))) for k, v in wr.items())), tuple(sorted(rdp)),
                tuple(sorted(lat.items())), tuple(sorted(pdist.items())))
    init = ({}, (), {}, {})
    seen = {}
    work = [(0, init)]
    while work:
        pc, st = work.pop()
        if pc >= n: continue
        k = key(st)
        if pc in seen and k in seen[pc]: continue
        seen.setdefault(pc, set()).add(k)
        if len(seen[pc]) > 400: issues.add((pc * 16, 'state explosion')); continue
        lo, hi = ins[pc]
        if lo == 0x00000000ff00798f: issues.add((pc * 16, 'cctl'))
        op, dsts, srcs, pd, ps = decode(lo, hi)
        ra_, rd_, rb_, rc_ = (lo >> 24) & 255, (lo >> 16) & 255, (lo >> 32) & 255, hi & 255
        if op in (0x981, 0x984, 0x388, 0x986):
            wd = width(hi)
            vreg = rb_ if op in (0x388, 0x986) else rd_
            if vreg != RZ and vreg % wd: issues.add((pc * 16, f'misaligned {32 * wd}-bit register R{vreg}'))
            if op in (0x981, 0x986) and ra_ != RZ and ra_ % 2: issues.add((pc * 16, f'odd 64-bit address R{ra_}'))
        if op == 0x97e:
            if rd_ % 4 or rc_ % 4: issues.add((pc * 16, f'misaligned 256-bit registers R{rd_}, R{rc_}'))
            if ra_ % 2: issues.add((pc * 16, f'odd 64-bit address R{ra_}'))
        if op in (0x225, 0x825) and (rd_ % 2 or (rc_ != RZ and rc_ % 2)):
            issues.add((pc * 16, 'odd IMAD.WIDE register pair'))
        stall, wrb, rdb, wait = (hi >> 41) & 15, (hi >> 46) & 7, (hi >> 49) & 7, (hi >> 52) & 63
        guard = (lo >> 12) & 15
        wr, rdp, lat, pdist = st
        wr = {b: v for b, v in wr.items() if not (wait >> b) & 1}
        rdp = tuple(e for e in rdp if not ((e[0] < 6 and (wait >> e[0]) & 1) or (e[1] < 6 and (wait >> e[1]) & 1)))
        maxreg = max([maxreg] + dsts + srcs)
        for gp in ([guard & 7] if guard not in (7, 15) else []) + ([ps] if ps is not None and ps != 7 else []):
            if pdist.get(gp, 99) < 13:
                issues.add((pc * 16, f'guard<13 P{gp} at {pdist[gp]}'))
        pend = set().union(*wr.values()) if wr else set()
        for r in srcs:
            if r in pend: issues.add((pc * 16, f'raw-sb R{r}'))
            left, pfma = lat.get(r, (0, False))
            if left > 0 and not ((op in FMA or op in DECOUPLED) and pfma and left <= 1):
                issues.add((pc * 16, f'raw-lat R{r} short by {left}'))
        rdregs = set().union(*[set(e[2]) for e in rdp]) if rdp else set()
        for r in dsts:
            if r in pend: issues.add((pc * 16, f'waw-sb R{r}'))
            if r in rdregs: issues.add((pc * 16, f'war-sb R{r}'))
        # advance time
        lat2 = {}
        for r, (v, f) in lat.items():
            if v - stall > 0: lat2[r] = (v - stall, f)
        pd2 = {p: min(99, v + stall) for p, v in pdist.items()}
        wr2 = dict(wr)
        rdp2 = list(rdp)
        decoupled = op in DECOUPLED and not (op == 0x245 and wrb == 7)  # EMIT_Q4K_DP4A_COMPUTE's I2F (silicon-proven)
        if decoupled:
            if dsts and wrb < 6:
                wr2[wrb] = frozenset(wr2.get(wrb, frozenset()) | set(dsts))
            elif dsts:
                issues.add((pc * 16, f'decoupled write without wr bar'))
            rs = tuple(sorted(srcs))
            if rs and op not in (0x919, 0xb82):
                rdp2.append((rdb, wrb if dsts else 7, rs))
        else:
            for r in dsts:
                if 5 - stall > 0: lat2[r] = (5 - stall, op in FMA)
                else: lat2.pop(r, None)
        if pd is not None and pd != 7: pd2[pd] = stall
        st2 = (wr2, tuple(sorted(set(rdp2))), lat2, pd2)
        if op == 0x947:
            off = (((lo >> 16) & 0xff) << 2) | (((lo >> 34) & 0x3fffffff) << 10)
            if off & (1 << 39): off -= 1 << 40
            tgt = pc + 1 + off // 16
            if lo == 0xfffffffc00fc7947: continue
            work.append((tgt, st2))
            if guard != 7: work.append((pc + 1, st2))
        elif op == 0x94d:
            if guard != 7: work.append((pc + 1, st2))
        else:
            work.append((pc + 1, st2))
    issues |= desc_init(ins)
    return sorted(issues), maxreg + 1

def desc_init(ins):
    # Every desc[URn] LDG/STG needs URn and URn+1 from UMOVs at least 6 cycles before it
    # in program order (the policies are set once at entry, before any branch).
    out, ready, t = set(), {}, 0
    for i, (lo, hi) in enumerate(ins):
        op = lo & 0xfff
        if op == 0x882:
            ready[(lo >> 16) & 255] = t
        ur = ((hi if op == 0x986 else lo >> 32) & 255) if op in (0x981, 0x986, 0x97e) else 255
        if ur != 255 and not all(u in ready and t - ready[u] >= 6 for u in (ur, ur + 1)):
            out.add((i * 16, f'desc-init UR{ur}'))
        t += (hi >> 41) & 15
    return out

def main():
    obj, names = sys.argv[1], sys.argv[2:]
    secs = sections(obj)
    code = secs['.rodata']
    syms = subprocess.check_output(['nm', '-n', obj], text=True)
    ks = [(int(a, 16), c) for a, b, c in re.findall(r'^([0-9a-f]+) (\w) (\S+)$', syms, re.M) if b == 'R' and c.startswith('k_')]
    ks.sort()
    bad = 0
    for i, (a, nm_) in enumerate(ks):
        if names and nm_ not in names: continue
        end = ks[i + 1][0] if i + 1 < len(ks) else len(code)
        iss, regs = check(code, 0, a, end, nm_)
        print(f'{nm_}: regs {regs}, {len(iss)} issues')
        for pc, msg in iss[:40]:
            print(f'   +0x{pc:x}: {msg}')
        bad += len(iss)
    sys.exit(1 if bad else 0)

if __name__ == '__main__':
    main()
