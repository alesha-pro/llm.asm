#!/usr/bin/env python3
"""Small GGUFs for test_probe.sh: well-formed headers of each architecture
the engine choice reads, and malformed ones (truncated, lengths and counts
past the end, overflowing sizes, tensors outside the data).

usage: mkgguf.py DIR   writes DIR/*.gguf, DIR/cases.txt (file, expected engine)
and DIR/served.txt (files a program serves)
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
    w("qwen4exp.gguf", gguf([ARCH(b"qwen4exp")]), "hybrid")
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
    # A Llama header the llama program serves (served.txt: no engine), and the
    # same with rope_freqs.weight or q rows it does not take
    def llama(rope, typ=F32, qrows=256):
        hd = 128
        q4k = 12
        names = [b"token_embd", b"output_norm", b"blk.0.attn_norm", b"blk.0.ffn_norm", b"blk.0.attn_q", b"blk.0.attn_k",
                 b"blk.0.attn_v", b"blk.0.attn_output", b"blk.0.ffn_gate", b"blk.0.ffn_up", b"blk.0.ffn_down"]
        ts, off = [], 0
        for n in names:
            if n.endswith(b"norm"):
                ts.append(tensor(n + b".weight", [256], F32, off))
                off += 1024
            else:
                rows = qrows if n.endswith(b"attn_q") else 256
                ts.append(tensor(n + b".weight", [256, rows], q4k, off))
                off += -(-rows * 144 // 32) * 32
        if rope is not None:
            ts.append(tensor(b"rope_freqs.weight", [len(rope) // (4 if typ == F32 else 2)], typ, off))
        f32 = lambda k, v: kv(k, 6, struct.pack("<f", v))
        return gguf([ARCH(b"llama"), u32(b"llama.block_count", 1), u32(b"llama.embedding_length", 256),
                     u32(b"llama.feed_forward_length", 256), u32(b"llama.attention.head_count", 2),
                     u32(b"llama.attention.key_length", hd), f32(b"llama.attention.layer_norm_rms_epsilon", 1e-5)],
                    ts, b"\0" * off + (rope or b""))

    def ropes(n, at5=1.0):
        return struct.pack("<%df" % n, *(at5 if i == 5 else 8.0 for i in range(n)))

    served = {"llama.gguf": llama(None), "llama-rope.gguf": llama(ropes(64))}
    for name, b in served.items():
        open(os.path.join(d, name), "wb").write(b)
    with open(os.path.join(d, "served.txt"), "w") as f:
        f.write("".join(n + "\n" for n in served))
    w("rope-short.gguf", llama(ropes(63)), "dense")
    w("rope-long.gguf", llama(ropes(65)), "dense")
    w("rope-zero.gguf", llama(ropes(64, 0.0)), "dense")
    w("rope-negative.gguf", llama(ropes(64, -1.0)), "dense")
    w("rope-nan.gguf", llama(ropes(64, float("nan"))), "dense")
    w("rope-inf.gguf", llama(ropes(64, float("inf"))), "dense")
    w("rope-f16.gguf", llama(struct.pack("<64e", *[8.0] * 64), 1), "dense")
    w("perm-rows.gguf", llama(None, qrows=192), "dense")

    # the well-formed qwen3 file cut at every length: each is malformed
    for n in range(len(good) - 64):
        w("cut-%03d.gguf" % n, good[:n], "dense")

    with open(os.path.join(d, "cases.txt"), "w") as f:
        for name, engine in cases:
            f.write("%s %s\n" % (name, engine))


if __name__ == "__main__":
    main()
