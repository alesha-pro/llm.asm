import struct
from pathlib import Path
import sys
import numpy as np
import sass_emu as emu


def check_slot_topk(obj):
    from test_resident_top2 import step
    kernels = emu.Kernels.from_object(obj, arch="SM86")
    mem = emu.Memory()
    src = mem.alloc(1 << 20)
    scratch = mem.alloc(8192)
    state = mem.alloc(256)
    scores = np.full(32770, -10, np.float32)
    scores[[31, 32, 127, 128, 32769]] = [1, 1, -0., 0., 0.5]
    mem.put(src, scores)
    mem.write(scratch, bytes(4096))
    params = struct.pack("<QQI4xQ", src, scratch, len(scores), state)
    for op in ("k_top2_pairs", "k_top2_second"):
        kernels.launch(op, (256,), 128, params, mem, regs=32, ctas=[(b, 0, 0) for b in (0, 1)])
        if op == "k_top2_pairs":
            kernels.launch("k_top2_save", (1,), 256, params, mem, regs=32)
    assert struct.unpack("<4I", mem.read(scratch + 4096, 16))[1::2] == (31, 32)
    ids = (31, 32, 32769, 128)

    def draw(k, p, temp, seed, retry=False):
        mem.write(state + 128, struct.pack("<QIff", seed, k, p, 1 / temp))
        kernels.launch("k_slot_draw", (1,), 256, params, mem, regs=40)
        actual, = struct.unpack("<i", mem.read(state + 12, 4))
        rng, = struct.unpack("<Q", mem.read(state + 128, 8))
        nxt, u = step(seed)
        mass = np.exp((scores[list(ids[:k])].astype(np.float64) - 1) / temp).cumsum()
        end = np.searchsorted(mass, p * mass[-1])
        want = ids[np.searchsorted(mass, u * mass[end], side="right")]
        assert (actual, rng) == ((-1, seed) if retry else (want, nxt)), (actual, want, k, p, seed)
        return actual

    # A reused HTTP graph must preserve the ordinary argmax and skip RNG.
    mem.write(state + 12, struct.pack("<I", 127))
    mem.write(state + 128, struct.pack("<QI", 43, 0))
    kernels.launch("k_slot_draw", (1,), 256, params, mem, regs=40)
    assert struct.unpack("<I", mem.read(state + 12, 4)) == (127,)
    assert struct.unpack("<Q", mem.read(state + 128, 8)) == (43,)

    assert {draw(4, 1., 2., seed) for seed in range(1, 13)} == set(ids)
    draw(2, 0.5, 1., 43, retry=True)
    draw(2, 0.49, 1., 43)
    draw(2, 0.51, 1., 43)
    draw(3, 0.85, 1., 1 << 32)
    draw(4, 0.4, 0.125, 19)
    print("Slot GPU top-k/p: two reductions, rank ties, RNG, nucleus and retry passed")


if __name__ == "__main__":
    check_slot_topk(Path(sys.argv[1]))
