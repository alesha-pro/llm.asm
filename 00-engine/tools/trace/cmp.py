#!/usr/bin/env python3
"""Compare two launch traces (trace_nvrm.asm) launch by launch, or list one.

  cmp.py OLD_BIN OLD_TRACE NEW_BIN NEW_TRACE [--all] [--max N] [--n N]
         [--skip-old K] [--skip-new K] [--wshift]
  cmp.py --list BIN TRACE [--all]

Each launch is compared on its kernel (the symbol at its program address in
each binary), grid, block, registers, shared memory, carveout, prefetch size
and the 64 parameter dwords at constant bank 0 + 0x160. Pointers need not be
equal: they must map one to one between the traces, learned in launch order
(weights: the same offset from each trace's weight allocation, the one most
DMA bytes went to). The first submit is skipped unless --all: it is the
load-time one.

  --all          include the first submit
  --max N        differences printed (30)
  --n N          compare the first N launches only
  --skip-old K / --skip-new K   drop the first K launches of a stream
  --wshift       the weights may sit at another, constant offset

Exits 0 when the streams have the same launches with the same arguments.
"""
import argparse
import bisect
import collections
import struct
import subprocess
import sys

# Symbols that bracket a kernel image an engine uploads.
IMAGES = {"sass_kernels_start": "sass_kernels_end",   # dense/kernels_sm86.asm
          "sass_begin": "sass_end"}                   # qwen35-moe/kernels.asm


def symbols(binary):
    """(address, name) sorted, plus every name's address. Where labels share
    an address (a kernel and the end marker of the block before it), the
    kernel's k_ name wins."""
    out = subprocess.run(["nm", binary], capture_output=True, text=True, check=True).stdout
    best, names = {}, {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 3:
            a, n = int(p[0], 16), p[2]
            names[n] = a
            if a not in best or (n.startswith("k_") and not best[a].startswith("k_")):
                best[a] = n
    return sorted(best.items()), names


def load(binary, trace, all_submits):
    syms, symd = symbols(binary)
    if not syms:
        sys.exit("cmp.py: %s has no symbols (link it without -s)" % binary)
    addrs = [a for a, _ in syms]
    b = open(trace, "rb").read()
    p = 0
    allocs, dmas, subs = [], [], []
    while p < len(b):
        t = chr(b[p])
        if t in "ADSWH":
            x, y, _ = struct.unpack_from("<QQQ", b, p + 8)
            p += 32
            if t == "A":
                allocs.append((x, y))
            elif t == "D":
                dmas.append((x, y))
            elif t == "S":
                subs.append([])
                p += 4 * x                       # the pushbuffer follows
        elif t == "L":
            subs[-1].append((b[p + 16:p + 272], b[p + 272:p + 1040]))
            p += 1040
        else:
            sys.exit("cmp.py: %s: bad record %r at %d" % (trace, t, p))
    starts = [a for a, _ in allocs]

    def alloc_of(v):
        i = bisect.bisect_right(starts, v) - 1
        if i >= 0 and v < allocs[i][0] + allocs[i][1]:
            return i
        return None

    dma_bytes = collections.Counter()
    for d, n in dmas:
        i = alloc_of(d)
        if i is not None:
            dma_bytes[i] += n
    weights = max(dma_bytes, key=lambda i: dma_bytes[i]) if dma_bytes else None

    def program(q):
        d = struct.unpack_from("<64I", q)
        return d[48] | ((d[49] & 0x1ffff) << 32)

    # The allocation each kernel image was uploaded to, matched by size.
    image_of = {}
    for i in {alloc_of(program(q)) for s in subs for q, _ in s}:
        best = None
        for st, en in IMAGES.items():
            if st in symd and en in symd and i is not None:
                size = symd[en] - symd[st]
                if 0 <= allocs[i][1] - size < 0x100000 and (best is None or size > best[1]):
                    best = (st, size)
        image_of[i] = best and best[0]

    def kernel(q):
        pa = program(q)
        i = alloc_of(pa)
        if not image_of.get(i):
            return "?%x" % pa
        a = symd[image_of[i]] + pa - allocs[i][0]
        j = bisect.bisect_right(addrs, a) - 1
        name, off = syms[j][1], a - syms[j][0]
        return name if off == 0 else "%s+%x" % (name, off)

    flat = []
    for s in (subs if all_submits else subs[1:]):
        for q, c in s:
            d = struct.unpack_from("<64I", q)
            shape = "g(%d,%d,%d) b%d r%d s%d c%d pf%x" % (
                d[12], d[13] & 0xffff, d[14] & 0xffff, (d[18] >> 16) & 0xffff,
                (d[20] >> 8) & 0x1ff, d[17] & 0x3ffff, (d[17] >> 18) & 0x3f, (d[51] >> 9) & 0x7fff)
            params = struct.unpack_from("<64I", c[0x160:0x260].ljust(256, b"\0"))
            flat.append((kernel(q), shape, params))
    return flat, alloc_of, allocs, weights, len(subs)


def main():
    ap = argparse.ArgumentParser(usage=__doc__.split("\n\n")[1])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--max", type=int, default=30)
    ap.add_argument("--n", type=int)
    ap.add_argument("--skip-old", type=int, default=0)
    ap.add_argument("--skip-new", type=int, default=0)
    ap.add_argument("--wshift", action="store_true")
    a = ap.parse_args()

    if a.list:
        if len(a.files) != 2:
            ap.error("--list takes BIN TRACE")
        flat, _, allocs, _, nsub = load(a.files[0], a.files[1], a.all)
        for i, (k, shape, _) in enumerate(flat):
            print("%6d %-40s %s" % (i, k, shape))
        kinds = collections.Counter(k for k, _, _ in flat)
        print("launches: %d in %d submits, %d kernels, %d allocations"
              % (len(flat), nsub - (0 if a.all else 1), len(kinds), len(allocs)))
        return 0

    if len(a.files) != 4:
        ap.error("comparing takes OLD_BIN OLD_TRACE NEW_BIN NEW_TRACE")
    A, aof, aal, aw, _ = load(a.files[0], a.files[1], a.all)
    B, bof, bal, bw, _ = load(a.files[2], a.files[3], a.all)
    A, B = A[a.skip_old:], B[a.skip_new:]
    print("launches: old %d, new %d" % (len(A), len(B)))
    wshift = [None if a.wshift else 0]
    o2n, n2o = {}, {}

    def ptr_ok(vo, vn):
        io = aof(vo) if vo > 0x100000 else None
        inn = bof(vn) if vn > 0x100000 else None
        if io is None or inn is None:
            return None
        if io == aw and inn == bw:
            d = (vo - aal[aw][0]) - (vn - bal[bw][0])
            if wshift[0] is None:
                wshift[0] = d
            return d == wshift[0]
        if vo in o2n:
            return o2n[vo] == vn
        if vn in n2o:
            return False
        o2n[vo], n2o[vn] = vn, vo
        return True

    nd = 0
    n = min(len(A), len(B)) if a.n is None else min(len(A), len(B), a.n)
    for li in range(n):
        ka, sa, pa = A[li]
        kb, sb, pb = B[li]
        bad = []
        if ka != kb:
            bad.append("kernel %s vs %s" % (ka, kb))
        if sa != sb:
            bad.append("shape %s vs %s" % (sa, sb))
        i = 0
        while i < 64:
            if i % 2 == 0:
                vo = pa[i] | (pa[i + 1] << 32)
                vn = pb[i] | (pb[i + 1] << 32)
                r = ptr_ok(vo, vn) if vo != vn else True
                if r is True:
                    i += 2
                    continue
                if r is False:
                    bad.append("p@%x ptr %x vs %x" % (i * 4, vo, vn))
                    i += 2
                    continue
            if pa[i] != pb[i]:
                bad.append("d@%x %x vs %x" % (i * 4, pa[i], pb[i]))
            i += 1
        if bad:
            nd += 1
            if nd <= a.max:
                print("launch %d %s: %s" % (li, ka, "; ".join(bad)))
    print("launch differences: %d" % nd)
    same_count = len(A) == len(B) or a.n is not None and min(len(A), len(B)) >= a.n
    return 0 if nd == 0 and same_count else 1


if __name__ == "__main__":
    sys.exit(main())
