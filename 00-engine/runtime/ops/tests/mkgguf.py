#!/usr/bin/env python3
"""Small GGUFs for test_probe.sh: well-formed headers of each architecture
the engine choice reads, and malformed ones (truncated, lengths and counts
past the end, overflowing sizes, tensors outside the data).

usage: mkgguf.py DIR   writes DIR/*.gguf and DIR/cases.txt (file, expected engine)
"""
import os
import struct
import sys

U32, STR, ARR, U64 = 4, 8, 9, 10


def s(b):
    return struct.pack("<Q", len(b)) + b


def kv(key, typ, val):
    return s(key) + struct.pack("<I", typ) + val


def string(key, text):
    return kv(key, STR, s(text))


def u32(key, v):
    return kv(key, U32, struct.pack("<I", v))


def tensor(name, dims, typ, off):
    return s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) \
        + struct.pack("<IQ", typ, off)


def gguf(kvs, tensors=(), data=b"", version=3, nkv=None, nt=None, align=32):
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors) if nt is None else nt,
                                 len(kvs) if nkv is None else nkv)
    body = head + b"".join(kvs) + b"".join(tensors)
    body += b"\0" * (-len(body) % align)
    return body + data


ARCH = lambda a: string(b"general.architecture", a)
F32 = 0


def main():
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    cases = []

    def w(name, b, engine):
        open(os.path.join(d, name), "wb").write(b)
        cases.append((name, engine))

    # Well-formed: the engine by general.architecture (no program serves them:
    # the qwen3 one has one small tensor and none of the program's)
    good = gguf([ARCH(b"qwen3"), u32(b"qwen3.block_count", 1)],
                [tensor(b"t", [8, 2], F32, 0)], b"\0" * 64)
    w("qwen3.gguf", good, "dense")
    w("qwen35.gguf", gguf([ARCH(b"qwen35")]), "hybrid")
    w("qwen35moe.gguf", gguf([ARCH(b"qwen35moe")]), "hybrid")
    w("qwen3moe.gguf", gguf([ARCH(b"qwen3moe")]), "multi")

    # Malformed: the probe says no, the dense engine (the default) runs
    w("empty.gguf", b"", "dense")
    w("short-header.gguf", b"GGUF\x03\0\0\0\0\0", "dense")
    w("header-only.gguf", b"GGUF" + struct.pack("<IQQ", 3, 0, 1), "dense")
    w("key-len.gguf", gguf([struct.pack("<Q", 0xFFFFFFFFFFFF0000) + b"general.architecture"]), "dense")
    w("key-len-past.gguf", gguf([struct.pack("<Q", 4096) + b"general"]), "dense")
    w("str-len.gguf", gguf([kv(b"general.architecture", STR, struct.pack("<Q", 0xFFFFFFFFFFFFFFF0) + b"qwen3")]), "dense")
    w("arr-count.gguf", gguf([ARCH(b"qwen3"), kv(b"a", ARR, struct.pack("<IQ", U32, 0x4000000000000001))]), "dense")
    w("arr-count-u64.gguf", gguf([ARCH(b"qwen3"), kv(b"a", ARR, struct.pack("<IQ", U64, 0x2000000000000001))]), "dense")
    w("arr-strs.gguf", gguf([ARCH(b"qwen3"), kv(b"a", ARR, struct.pack("<IQ", STR, 1 << 40) + s(b"x"))]), "dense")
    w("arr-str-len.gguf", gguf([ARCH(b"qwen3"), kv(b"a", ARR, struct.pack("<IQQ", STR, 1, 0xFFFFFFFFFFFFFFF8))]), "dense")
    w("arr-arr.gguf", gguf([ARCH(b"qwen3"), kv(b"a", ARR, struct.pack("<IQ", ARR, 1) + struct.pack("<IQ", U32, 1) + b"\0" * 4)]), "dense")
    w("bad-type.gguf", gguf([ARCH(b"qwen3"), kv(b"a", 77, b"\0" * 8)]), "dense")
    w("align-0.gguf", gguf([ARCH(b"qwen3"), u32(b"general.alignment", 0)]), "dense")
    w("align-3.gguf", gguf([ARCH(b"qwen3"), u32(b"general.alignment", 3)]), "dense")
    w("nkv-past.gguf", gguf([ARCH(b"qwen3")], nkv=1000), "dense")
    w("nt-past.gguf", gguf([ARCH(b"qwen3")], nt=4000), "dense")
    w("name-len.gguf", gguf([ARCH(b"qwen3")], [struct.pack("<Q", 0xFFFFFFFFFFFF0000) + b"t"]), "dense")
    w("dims-0.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [], F32, 0)]), "dense")
    w("dims-5.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [1, 1, 1, 1, 1], F32, 0)]), "dense")
    w("rows-overflow.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [8, 1 << 40, 1 << 40], F32, 0)], b"\0" * 64), "dense")
    w("row-bytes.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [1 << 62, 1], F32, 0)], b"\0" * 64), "dense")
    w("tensor-off.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [8, 2], F32, 0xFFFFFFFFFFFFFFC0)], b"\0" * 64), "dense")
    w("tensor-past.gguf", gguf([ARCH(b"qwen3")], [tensor(b"t", [8, 2], F32, 32)], b"\0" * 64), "dense")
    w("arch-int.gguf", gguf([u32(b"general.architecture", 3)]), "dense")
    # the well-formed qwen3 file cut at every length: each is malformed
    for n in range(len(good) - 64):
        w("cut-%03d.gguf" % n, good[:n], "dense")

    with open(os.path.join(d, "cases.txt"), "w") as f:
        for name, engine in cases:
            f.write("%s %s\n" % (name, engine))


if __name__ == "__main__":
    main()
