"""Compare the same attention with packed and shuffled physical pages."""
import struct
from pathlib import Path
import sys
import numpy as np
from sass_emu import Memory, Kernels


def check(base, new, pos, striped):
    m = Memory()
    def put(a):
        va = m.alloc(a.nbytes)
        m.put(va, a)
        return va
    rng = np.random.default_rng(pos)
    def floats(n):
        return put(rng.normal(size=n).astype('<f4'))
    table = m.alloc(4096)
    flat = []
    for offset in (0, 2048):
        plane = rng.normal(size=(3, 256, 256)).astype('<f2')
        flat.append(put(plane))
        for i in (2, 0, 1):
            m.write(table+offset+8*i, struct.pack('<Q', put(plane[i])))
    q, gate = floats(256), floats(512)
    state = put(np.array([42, pos, 1], '<u4'))
    def launch(prog, k, v):
        out, tiles = floats(256), m.alloc(32*1056)
        args = struct.pack('<6Q3IfQ', q,k,v,gate,out,state,1,1,0,0.0625,tiles)
        name = 'k_attn_gate_256_' + ('stripes' if striped else 'half')
        prog.launch(name, (1,1,8 if striped else 1),128,args,m,regs=64)
        return m.read(tiles,32*1056) if striped else m.read(out,1024)
    expected = launch(base, *flat)
    actual = launch(new, table, table+2048)
    assert expected == actual, (pos,striped)
    print(pos, 'stripe' if striped else 'vector', 'bit exact')


if __name__ == '__main__':
    b, p = [Kernels(Path(x)/'sm86.dis',Path(x)/'syms') for x in sys.argv[1:]]
    for pos in [255, 256, 513]:
        check(b,p,pos,pos>=512)
