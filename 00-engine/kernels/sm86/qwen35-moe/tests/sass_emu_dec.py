"""Functional emulator for the qwen35-moe SASS subset (SM120 encodings), for bit-for-bit
A/B runs of hand-written kernels on CPU. Timing and scoreboards are ignored (the static
checker covers them); every lane runs each instruction in program order."""
import struct, re, subprocess
import numpy as np

f32, u32, i32 = np.float32, np.uint32, np.int32

def elf_sections(path):
    b = open(path, 'rb').read()
    shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3a)
    hdrs = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    return {b[stro + h[0]:b.index(b'\0', stro + h[0])].decode(): b[h[4]:h[4] + h[5]] for h in hdrs}

class Program:
    def __init__(self, obj):
        self.code = elf_sections(obj)['.rodata']
        syms = subprocess.check_output(['nm', '-n', obj], text=True)
        self.sym = {c: int(a, 16) for a, b, c in re.findall(r'^([0-9a-f]+) (\w) (\S+)$', syms, re.M) if b in 'Rr'}
    def ins(self, pc):
        return struct.unpack_from('<QQ', self.code, pc)

class Memory:
    """Global memory: named buffers at distinct 4 GiB-aligned VAs, bounds-checked."""
    def __init__(self):
        self.bufs = {}
        self.next = 1
    def alloc(self, data):
        data = np.ascontiguousarray(data).view(np.uint8).reshape(-1).copy()
        va = self.next << 36
        self.next += 1
        self.bufs[va >> 36] = data
        return va
    def arr(self, va, dtype, n=None):
        b = self.bufs[va >> 36]
        off = va & ((1 << 36) - 1)
        v = b[off:].view(dtype) if n is None else b[off:off + n * np.dtype(dtype).itemsize].view(dtype)
        return v
    def _loc(self, va, n):
        k = int(va) >> 36
        off = int(va) & ((1 << 36) - 1)
        b = self.bufs.get(k)
        if b is None or off + n > len(b) or off < 0:
            raise IndexError(f'global access out of range: va=0x{int(va):x} n={n}')
        return b, off
    def load(self, va, n):
        b, off = self._loc(va, n)
        return bytes(b[off:off + n])
    def store(self, va, data):
        b, off = self._loc(va, len(data))
        b[off:off + len(data)] = np.frombuffer(data, np.uint8)

def fbits(x): return np.asarray(x, dtype=f32).view(u32)
def ubits(x): return np.asarray(x, dtype=u32).view(f32)

def fma32(a, b, c):
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(f32)

class Warp:
    def __init__(self, cta, wid):
        self.cta = cta
        self.R = np.zeros((256, 32), dtype=u32)
        self.P = np.zeros((8, 32), dtype=bool); self.P[7] = True
        self.active = np.ones(32, dtype=bool)
        self.pc = cta.entry
        self.wid = wid
        self.done = False
        self.at_bar = False
        self.UR = {}
    def r(self, i):
        return np.zeros(32, dtype=u32) if i == 255 else self.R[i]
    def w(self, i, val, m):
        if i == 255: return
        self.R[i] = np.where(m, np.asarray(val, dtype=u32), self.R[i])

def s24(v):
    v &= 0xffffff
    return v - (1 << 24) if v & 0x800000 else v

def lop3(a, b, c, lut):
    out = np.zeros_like(a)
    for i in range(8):
        if (lut >> i) & 1:
            t = (a if i & 4 else ~a) & (b if i & 2 else ~b) & (c if i & 1 else ~c)
            out |= t
    return out

def prmt(a, sel, c):
    bs = [(a >> (8 * k)) & 0xff for k in range(4)] + [(c >> (8 * k)) & 0xff for k in range(4)]
    out = np.zeros_like(a)
    for k in range(4):
        n = (sel >> (4 * k)) & 15
        v = bs[n & 7]
        if n & 8:
            v = np.where(v & 0x80, u32(0xff), u32(0))
        out |= (v & 0xff) << (8 * k)
    return out

class CTA:
    def __init__(self, prog, mem, entry, c0, ctaid, block, shmem):
        self.prog, self.mem, self.entry, self.c0 = prog, mem, entry, c0
        self.ctaid = ctaid
        self.smem = np.zeros(shmem, dtype=np.uint8)
        self.warps = [Warp(self, w) for w in range(block // 32)]
        self.block = block
        for w in self.warps:
            n = min(32, block - 32 * w.wid)
            w.active[n:] = False

    def run(self, max_steps=2_000_000):
        steps = 0
        while True:
            live = [w for w in self.warps if not w.done]
            if not live: return
            progressed = False
            for w in live:
                if w.at_bar: continue
                while not w.done and not w.at_bar:
                    self.step(w)
                    steps += 1
                    if steps > max_steps: raise RuntimeError('step limit')
                progressed = True
            live = [w for w in self.warps if not w.done]
            if live and all(w.at_bar for w in live):
                for w in live: w.at_bar = False
            elif not progressed:
                raise RuntimeError('deadlock')

    L2_POLICIES = (0x12f00000, 0x14f00000)   # createpolicy L2::evict_first / evict_last, fraction 1.0

    def check_desc(self, w, ur):
        if ur == 255: return
        if w.UR.get(ur) != 0 or w.UR.get(ur + 1) not in self.L2_POLICIES:
            raise RuntimeError(f'desc[UR{ur}] used at +{w.pc - self.entry:#x} before S_INIT_L2_POLICIES '
                               f'(UR{ur}={w.UR.get(ur)}, UR{ur + 1}={w.UR.get(ur + 1)})')

    def c0u32(self, off):
        return u32(struct.unpack_from('<I', self.c0, off)[0])

    def step(self, w):
        lo, hi = self.prog.ins(w.pc)
        op = lo & 0xfff
        g = (lo >> 12) & 15
        if g == 7: m = w.active.copy()
        elif g == 15: m = np.zeros(32, bool)
        elif g < 7: m = w.active & w.P[g]
        else: m = w.active & ~w.P[g - 8]
        rd, ra, rb, rc = (lo >> 16) & 255, (lo >> 24) & 255, (lo >> 32) & 255, hi & 255
        imm = u32((lo >> 32) & 0xffffffff)
        nxt = w.pc + 16
        R = w.r
        lane = np.arange(32, dtype=u32)
        if op in (0x981, 0x986, 0x97e):
            self.check_desc(w, ((hi if op == 0x986 else lo >> 32)) & 255)
        if op == 0x918 or op in (0x992, 0x9ab, 0x5ab):
            pass
        elif op == 0x882:  # UMOV URd, imm32
            w.UR[rd] = int(imm)
        elif op == 0x97e:  # LDG.E.256: bytes 0..15 -> Rd.., 16..31 -> Rhi.. (hi[7:0])
            off = ((lo >> 40) & 0xffff) << 5
            for L in np.nonzero(m)[0]:
                va = (int(R(ra)[L]) | (int(R(ra + 1)[L]) << 32)) + off
                if va % 32: raise IndexError(f'256-bit load misaligned: va=0x{va:x}')
                words = struct.unpack('<8I', self.mem.load(va, 32))
                for j in range(4):
                    w.R[rd + j, L] = words[j]
                    w.R[rc + j, L] = words[4 + j]
        elif op == 0x919:
            sr = (hi >> 8) & 255
            val = {0x21: lane + 32 * w.wid, 0x25: np.full(32, self.ctaid[0], u32), 0x26: np.full(32, self.ctaid[1], u32),
                   0x27: np.full(32, self.ctaid[2], u32), 0x00: lane}[sr]
            w.w(rd, val, m)
        elif op == 0xb82:
            off = ((lo >> 40) & 0x3fff) << 2
            w.w(rd, np.full(32, self.c0u32(off), u32), m)
        elif op == 0x424:
            w.w(rd, np.full(32, imm, u32), m)
        elif op == 0x210:
            c = R(rc)
            if hi & 0x800: c = (~c + u32(1))
            w.w(rd, R(ra) + R(rb) + c, m)
        elif op == 0x810:
            w.w(rd, R(ra) + imm + R(rc), m)
        elif op == 0x224:
            w.w(rd, R(ra) * R(rb) + R(rc), m)
        elif op == 0x824:
            w.w(rd, R(ra) * imm + R(rc), m)
        elif op in (0x225, 0x825):
            b = R(rb) if op == 0x225 else np.full(32, imm, u32)
            cc = R(rc).astype(np.uint64) | (R(rc + 1).astype(np.uint64) << np.uint64(32)) if rc != 255 else np.zeros(32, np.uint64)
            v = R(ra).astype(np.uint64) * b.astype(np.uint64) + cc
            w.w(rd, (v & np.uint64(0xffffffff)).astype(u32), m)
            w.w(rd + 1, (v >> np.uint64(32)).astype(u32), m)
        elif op == 0x819:
            sh = int((lo >> 32) & 31)
            if hi & 0x10000:  # .HI: Rc >> sh
                w.w(rd, R(rc) >> u32(sh), m)
            else:
                v = (R(rc).astype(np.uint64) << np.uint64(32)) | R(ra).astype(np.uint64)
                w.w(rd, ((v >> np.uint64(sh)) & np.uint64(0xffffffff)).astype(u32), m)
        elif op in (0x812, 0x212):
            b = np.full(32, imm, u32) if op == 0x812 else R(rb)
            w.w(rd, lop3(R(ra), b, R(rc), (hi >> 8) & 255), m)
        elif op == 0x816:
            w.w(rd, prmt(R(ra), int((lo >> 32) & 0xffff), R(rc)), m)
        elif op == 0x226:
            a = R(ra).view(np.int8).reshape(32, 4).astype(np.int64)
            b = R(rb).view(np.int8).reshape(32, 4).astype(np.int64)
            v = (a * b).sum(1) + R(rc).view(i32).astype(np.int64)
            w.w(rd, (v & 0xffffffff).astype(u32), m)
        elif op in (0x207, 0x208):
            p = w.P[(hi >> 23) & 7]
            if hi & (1 << 26): p = ~p
            w.w(rd, np.where(p, R(ra), R(rb)), m)
        elif op in (0x20c, 0x80c, 0x20b):
            cmp = (hi >> 12) & 7
            pd = (hi >> 17) & 7
            if op == 0x20b:
                a, b = ubits(R(ra)), ubits(R(rb))
            else:
                b = R(rb) if op == 0x20c else np.full(32, imm, u32)
                a = R(ra)
                if hi & 0x200: a, b = a.view(i32), b.view(i32)
            res = {1: a < b, 2: a == b, 3: a <= b, 4: a > b, 5: a != b, 6: a >= b}[cmp]
            if pd != 7: w.P[pd] = np.where(m, res, w.P[pd])
        elif op == 0x245:
            w.w(rd, fbits(R(rb).view(i32).astype(f32)), m)
        elif op == 0x23e:  # F2FP.F16.F32.PACK_AB Rd, Ra, Rb: Rb -> low half, Ra -> high half (RN)
            with np.errstate(all='ignore'):
                hi16 = ubits(R(ra)).astype(np.float16).view(np.uint16).astype(u32)
                lo16 = ubits(R(rb)).astype(np.float16).view(np.uint16).astype(u32)
            w.w(rd, (hi16 << u32(16)) | lo16, m)
        elif op == 0x230:
            h = (R(rb) >> u32(16)) if ((lo >> 60) & 3) == 3 else (R(rb) & u32(0xffff))
            w.w(rd, fbits(h.astype(np.uint16).view(np.float16).astype(f32)), m)
        elif op in (0x221, 0x421):
            b = ubits(R(rb)) if op == 0x221 else np.full(32, ubits(imm), f32)
            if op == 0x221 and lo >> 63: b = -b    # FSUB (register form only: FADD_I keeps its imm there)
            w.w(rd, fbits(ubits(R(ra)) + b), m)
        elif op in (0x220, 0x820):
            b = ubits(R(rb)) if op == 0x220 else np.full(32, ubits(imm), f32)
            w.w(rd, fbits(ubits(R(ra)) * b), m)
        elif op in (0x223, 0x823):
            a = ubits(R(ra)); b = ubits(R(rb)) if op == 0x223 else np.full(32, ubits(imm), f32); c = ubits(R(rc))
            if hi & 0x100: a = -a
            if hi & 0x800: c = -c
            w.w(rd, fbits(fma32(a, b, c)), m)
        elif op == 0x209:
            a, b = ubits(R(ra)), ubits(R(rb))
            if (lo >> 62) & 1: b = np.abs(b)
            w.w(rd, fbits(np.maximum(a, b) if hi & (1 << 26) else np.minimum(a, b)), m)
        elif op == 0x308:
            x = ubits(R(rb)).astype(np.float64)
            fn = (hi >> 10) & 15
            with np.errstate(all='ignore'):
                v = {2: np.exp2(x), 3: np.log2(x), 4: 1.0 / x, 5: 1.0 / np.sqrt(x)}[fn]
            w.w(rd, fbits(v.astype(f32)), m)
        elif op == 0xf89:
            mode = (lo >> 58) & 3
            k = int((lo >> 53) & 31)
            src = R(ra)
            idx = (lane ^ u32(k)) if mode == 3 else np.full(32, k, u32)
            w.w(rd, src[idx], m)
        elif op in (0x981, 0x984):
            code = (hi >> 9) & 7
            n = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 8, 6: 16}[code]
            off = s24(lo >> 40)
            for L in np.nonzero(m)[0]:
                if op == 0x981:
                    va = (int(R(ra)[L]) | (int(R(ra + 1)[L]) << 32)) + off if ra != 255 else off
                    data = self.mem.load(va, n)
                else:
                    a = (int(R(ra)[L]) if ra != 255 else 0) + off
                    if a < 0 or a + n > len(self.smem): raise IndexError(f'smem load out of range {a}')
                    data = bytes(self.smem[a:a + n])
                if n < 4:
                    v = int.from_bytes(data, 'little', signed=(code in (1, 3)))
                    w.R[rd, L] = v & 0xffffffff
                else:
                    words = struct.unpack(f'<{n // 4}I', data)
                    for j, x in enumerate(words): w.R[rd + j, L] = x
        elif op in (0x388, 0x986):
            code = (hi >> 9) & 7
            n = {0: 1, 2: 2, 4: 4, 5: 8, 6: 16}[code]
            off = s24(lo >> 40)
            for L in np.nonzero(m)[0]:
                words = [int(w.R[rb + j, L]) if rb != 255 else 0 for j in range(max(1, n // 4))]
                data = struct.pack(f'<{len(words)}I', *words)[:n]
                if op == 0x986:
                    va = (int(R(ra)[L]) | (int(R(ra + 1)[L]) << 32)) + off
                    self.mem.store(va, data)
                else:
                    a = (int(R(ra)[L]) if ra != 255 else 0) + off
                    if a < 0 or a + n > len(self.smem): raise IndexError(f'smem store out of range {a}')
                    self.smem[a:a + n] = np.frombuffer(data, np.uint8)
        elif op == 0x9a8:  # ATOMG.E.INC.STRONG.GPU: Rd = [Ra]; [Ra] = (Rd >= Rb) ? 0 : Rd + 1
            for L in np.nonzero(m)[0]:
                va = int(R(ra)[L]) | (int(R(ra + 1)[L]) << 32)
                old = struct.unpack('<I', self.mem.load(va, 4))[0]
                new = 0 if old >= int(R(rb)[L]) else old + 1
                self.mem.store(va, struct.pack('<I', new))
                w.R[rd, L] = old
        elif op == 0x806:  # VOTE.ANY Rd, Pd, Psrc
            p = w.P[(hi >> 23) & 7] & m
            bal = sum(1 << int(L) for L in np.nonzero(p)[0])
            w.w(rd, np.full(32, bal, u32), m)
            pd = (hi >> 17) & 7
            if pd != 7: w.P[pd] = np.where(m, bool(p.any()), w.P[pd])
        elif op == 0x305:  # F2I.S32 (round to nearest even, saturating)
            x = ubits(R(rb)).astype(np.float64)
            v = np.clip(np.nan_to_num(np.rint(x)), -2**31, 2**31 - 1).astype(np.int64)
            w.w(rd, (v & 0xffffffff).astype(u32), m)
        elif op == 0x848:  # VIMNMX.S32 Rd, Ra, imm (hi bit 26: max)
            a_ = R(ra).view(i32).astype(np.int64)
            b_ = np.int64(np.int32(np.uint32(imm)))
            v = np.maximum(a_, b_) if hi & (1 << 26) else np.minimum(a_, b_)
            w.w(rd, (v & 0xffffffff).astype(u32), m)
        elif op == 0x309:  # POPC Rd, Rb
            w.w(rd, np.array([bin(int(x)).count('1') for x in R(rb)], u32), m)
        elif op == 0xb1d:
            w.pc = nxt
            w.at_bar = True
            return
        elif op == 0x94d:
            w.active &= ~m
            if not w.active.any(): w.done = True
        elif op == 0x947:
            if lo == 0xfffffffc00fc7947:
                raise RuntimeError(f'fell into END_KERNEL at {w.pc:#x}')
            o = (((lo >> 16) & 0xff) << 2) | (((lo >> 34) & 0x3fffffff) << 10)
            if o & (1 << 39): o -= 1 << 40
            tgt = w.pc + 16 + o
            if m.any():
                if (m != w.active).any(): raise RuntimeError(f'divergent branch at {w.pc - self.entry:#x}')
                nxt = tgt
        else:
            raise NotImplementedError(f'op {op:#x} at +{w.pc - self.entry:#x}')
        w.pc = nxt

def launch(prog, mem, name, args, grid, block, shmem=0x400, ctas=None):
    c0 = bytearray(0x400)
    c0[0x160:0x160 + len(args)] = args
    entry = prog.sym[name]
    if ctas is None:
        ctas = [(x, y, 0) for y in range(grid[1]) for x in range(grid[0])]
    for c in ctas:
        CTA(prog, mem, entry, bytes(c0), c, block, shmem).run()

class Args:
    def __init__(self): self.b = bytearray(0x100)
    def u64(self, off, v): struct.pack_into('<Q', self.b, off, v); return self
    def u32(self, off, v): struct.pack_into('<I', self.b, off, v & 0xffffffff); return self
    def f32(self, off, v): struct.pack_into('<f', self.b, off, v); return self
