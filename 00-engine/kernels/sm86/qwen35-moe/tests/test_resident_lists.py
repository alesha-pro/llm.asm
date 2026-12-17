"""SM86 tile rank / merge / final top-k against the CPU total order."""
import struct
import sys
from pathlib import Path

import numpy as np

from sass_emu import Kernels, Memory


def check(build):
    kernels = Kernels(build / "sm86.dis", build / "syms")
    mem = Memory()
    src = mem.alloc(262144 * 4)
    lists = mem.alloc(262144 + 8192 + 8)
    merged = lists + 262144
    out = mem.alloc(64 * 8 + 8)
    x = np.random.default_rng(5).normal(size=248123).astype(np.float32)
    x[0] = x[33] = x[-1] = 5.0
    mem.put(src, x)
    bits = x.view(np.uint32)
    keys = np.full(262144, 0xffffffff, dtype=np.uint32)
    keys[:len(x)] = np.where(bits >> 31, bits, bits ^ np.uint32(0x7fffffff))
    ids = np.arange(len(keys), dtype=np.uint32).reshape(16, 512, 32)
    ids = ids.transpose(1, 0, 2).reshape(512, 512)
    order = np.argsort(keys[ids], axis=1, kind="stable")[:, :64]
    best = np.take_along_axis(ids, order, axis=1).T
    data = np.stack([keys[best], best], axis=-1)
    tail = (len(x) - 1) % 16384 // 32
    tiles = [0, 1, tail, tail + 1, 511]
    seeded = data.copy()
    seeded[:, tiles] = 0xffffffff
    mem.put(lists, seeded)
    kernels.launch("k_rank_lists", (512,), 32, struct.pack("<QQII", src, lists, len(x), 64),
                   mem, regs=48, ctas=[(t, 0, 0) for t in tiles])
    ranked = np.frombuffer(mem.read(lists, 262144), dtype="<u4").reshape(64, 512, 2)
    np.testing.assert_array_equal(ranked[:, tiles], data[:, tiles])
    kernels.launch("k_merge_lists", (16,), 32, struct.pack("<QQII", lists, merged, 0, 64),
                   mem, regs=32, shmem=1024)
    groups = np.sort(ids.reshape(16, -1), axis=1)
    order = np.argsort(keys[groups], axis=1, kind="stable")[:, :64]
    expected = np.take_along_axis(groups, order, axis=1).T
    pairs = mem.get(merged, "<u4", 64 * 16 * 2).reshape(64, 16, 2)
    np.testing.assert_array_equal(pairs[:, :, 0], keys[expected])
    np.testing.assert_array_equal(pairs[:, :, 1], expected)
    winners = np.argsort(keys, kind="stable")[:64]

    for k in (1, 2, 40, 64):
        mem.write(out, b"\xff" * (64 * 8 + 8))
        kernels.launch("k_final_list", (1,), 32, struct.pack("<QQII", merged, out, 0, k),
                       mem, regs=32, shmem=1024)
        result = mem.get(out, "<u4", 2 * k).reshape(k, 2)
        np.testing.assert_array_equal(result[:, 0], keys[winners[:k]])
        np.testing.assert_array_equal(result[:, 1], winners[:k])
        assert mem.read(out + k * 8, 8) == b"\xff" * 8
    print("Ranked lists: tail, ties, top-k 1/2/40/64 and output bounds passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
