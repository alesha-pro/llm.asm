#!/usr/bin/env python3
"""Reproducible tests for 00-engine/arm64/qwen4/quant.S.

Builds quant.S with as/ld into a temporary (or --build-dir) directory, loads
the resulting shared object with ctypes, and checks:

  * q4_dot/q4_gemv fail closed (quiet NaN) on unsupported types and invalid n.
  * Synthetic F32, BF16, and Q8_0 dots match independent double-precision sums.
  * With --gguf and --oracle, real rows for all 13 required ggml types are
    compared against libggml-base ggml_get_type_traits(type)->to_float plus a
    double-precision dot product. Only three rows per type are read.

No model paths or weight bytes are stored in this source.
"""

import argparse
import ctypes
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

REQUIRED_TYPES = (0, 8, 12, 13, 14, 16, 17, 18, 21, 22, 23, 29, 30)
TYPE_NAMES = {
    0: "f32",
    8: "q8_0",
    12: "q4_K",
    13: "q5_K",
    14: "q6_K",
    16: "iq2_xxs",
    17: "iq2_xs",
    18: "iq3_xxs",
    21: "iq3_s",
    22: "iq2_s",
    23: "iq4_xs",
    29: "iq1_m",
    30: "bf16",
}
# (block elements, block bytes) expected from ggml type traits.
EXPECTED_BLOCK = {
    0: (1, 4),
    8: (32, 34),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
    30: (1, 2),
}
GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: None, 9: None, 10: 8, 11: 8, 12: 8}


def build_library(source_dir, build_dir):
    quant_s = os.path.join(source_dir, "quant.S")
    obj = os.path.join(build_dir, "quant.o")
    so = os.path.join(build_dir, "libquant.so")
    subprocess.run(["as", "-I", source_dir, "-o", obj, quant_s], check=True)
    subprocess.run(["ld", "-shared", "-o", so, obj], check=True)
    return so


def load_oracle(path):
    lib = ctypes.CDLL(path)
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    lib.ggml_get_type_traits.restype = ctypes.c_void_p
    return lib


def oracle_traits(lib, typ):
    ptr = lib.ggml_get_type_traits(typ)
    if not ptr:
        return None
    name = ctypes.c_char_p(ctypes.c_void_p.from_address(ptr).value).value.decode()
    blck = ctypes.c_int64.from_address(ptr + 8).value
    tsize = ctypes.c_size_t.from_address(ptr + 24).value
    addr = ctypes.c_void_p.from_address(ptr + 40).value
    fn = None
    if addr:
        fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(addr)
    return name, blck, tsize, fn


def parse_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", "not a GGUF file"
    version = struct.unpack("<I", f.read(4))[0]
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def rd(fmt):
        size = struct.calcsize("<" + fmt)
        data = f.read(size)
        if len(data) != size:
            raise EOFError("truncated GGUF header")
        return struct.unpack("<" + fmt, data)[0]

    def read_str():
        n = rd("Q")
        return f.read(n)

    def skip_val(t):
        if t == 8:
            n = rd("Q")
            f.seek(n, 1)
        elif t == 9:
            et = rd("I")
            count = rd("Q")
            if et == 8:
                for _ in range(count):
                    n = rd("Q")
                    f.seek(n, 1)
            elif et == 9:
                for _ in range(count):
                    skip_val(9)
            else:
                f.seek(count * GGUF_SCALAR_SIZE[et], 1)
        else:
            f.seek(GGUF_SCALAR_SIZE[t], 1)

    alignment = 32
    for _ in range(n_kv):
        key = read_str()
        vtype = rd("I")
        if key == b"general.alignment" and vtype == 4:
            alignment = rd("I")
        else:
            skip_val(vtype)
    tensors = []
    for _ in range(n_tensors):
        name = read_str().decode("utf-8", "replace")
        nd = rd("I")
        dims = tuple(rd("Q") for _ in range(nd))
        typ = rd("I")
        off = rd("Q")
        tensors.append((name, dims, typ, off))
    pos = f.tell()
    data_start = (pos + alignment - 1) // alignment * alignment
    return f, version, data_start, tensors


def select_tensors(tensors):
    selected = {}
    for name, dims, typ, off in tensors:
        if typ not in TYPE_NAMES:
            continue
        if not dims:
            continue
        n = dims[0]
        if n == 0 or n % 256 != 0:
            continue
        rows = dims[1] if len(dims) > 1 else 1
        if rows < 3:
            continue
        blck, tsize = EXPECTED_BLOCK[typ]
        row_bytes = (n // blck) * tsize
        score = (row_bytes, name)
        if typ not in selected or score < selected[typ][0]:
            selected[typ] = (score, name, dims, typ, off, rows, n, row_bytes)
    return selected


def dequant_oracle(oracle, typ, row_buf, n):
    if typ == 0:
        raw = ctypes.string_at(row_buf, n * 4)
        return list(struct.unpack("<%df" % n, raw))
    traits = oracle_traits(oracle, typ)
    if traits is None or traits[3] is None:
        raise RuntimeError("oracle has no to_float for type %d" % typ)
    out = (ctypes.c_float * n)()
    traits[3](ctypes.cast(row_buf, ctypes.c_void_p), ctypes.cast(out, ctypes.c_void_p), ctypes.c_int64(n))
    return list(out)


def ref_dot(weights, acts):
    total = 0.0
    abs_total = 0.0
    for w, a in zip(weights, acts):
        p = float(w) * float(a)
        total += p
        abs_total += abs(p)
    return total, abs_total


def make_acts(n, seed):
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def call_dot(lib, row_buf, act_buf, n, typ):
    return lib.q4_dot(
        ctypes.cast(row_buf, ctypes.c_void_p),
        ctypes.cast(act_buf, ctypes.c_void_p),
        ctypes.c_uint32(n),
        ctypes.c_uint32(typ),
    )


def call_gemv(lib, row_buf, act_buf, n, typ, dst, rows):
    lib.q4_gemv(
        ctypes.cast(row_buf, ctypes.c_void_p),
        ctypes.cast(act_buf, ctypes.c_void_p),
        ctypes.c_uint32(n),
        ctypes.c_uint32(typ),
        ctypes.cast(dst, ctypes.c_void_p),
        ctypes.c_uint32(rows),
    )


def make_row_buf(data):
    if len(data) == 0:
        return ctypes.create_string_buffer(1)
    return ctypes.create_string_buffer(data, len(data))


def test_fail_closed(lib):
    n = 256
    row = ctypes.create_string_buffer(b"\x00" * 1024, 1024)
    act = (ctypes.c_float * n)(*([0.0] * n))
    for typ in (2, 3, 6, 15, 19, 20, 24, 31, 99, 0xffffffff):
        val = call_dot(lib, row, act, n, typ)
        assert math.isnan(val), "q4_dot type %d must return NaN, got %r" % (typ, val)
    for bad_n in (0, 1, 3, 128, 255, 257, 512 - 1):
        val = call_dot(lib, row, act, bad_n, 0)
        assert math.isnan(val), "q4_dot n=%d must return NaN, got %r" % (bad_n, val)
    sentinel = 1234.5
    dst = (ctypes.c_float * 4)(*([sentinel] * 4))
    call_gemv(lib, row, act, n, 2, dst, 4)
    assert all(math.isnan(x) for x in dst), "q4_gemv unsupported type must fill NaN: %r" % list(dst)
    dst2 = (ctypes.c_float * 4)(*([sentinel] * 4))
    call_gemv(lib, row, act, n, 0, dst2, 0)
    assert list(dst2) == [sentinel] * 4, "q4_gemv rows=0 must not touch dst"
    dst3 = (ctypes.c_float * 2)(*([sentinel] * 2))
    call_gemv(lib, row, act, 128, 0, dst3, 2)
    assert all(math.isnan(x) for x in dst3), "q4_gemv invalid n must fill NaN"


def test_synthetic_f32_bf16_q8(lib):
    n = 256
    acts = make_acts(n, 1234)
    act_buf = (ctypes.c_float * n)(*acts)

    def check_rows(typ, raw_rows, vals_rows, label):
        rows = len(raw_rows)
        dst = (ctypes.c_float * rows)()
        call_gemv(lib, make_row_buf(b"".join(raw_rows)), act_buf, n, typ, dst, rows)
        max_err = 0.0
        for r in range(rows):
            ref, abs_sum = ref_dot(vals_rows[r], acts)
            err = abs(float(dst[r]) - ref)
            tol = 2e-5 * max(abs_sum, 1.0) + 1e-6
            assert err <= tol, "%s row %d err %.6g > tol %.6g (got %.9g ref %.9g)" % (
                label, r, err, tol, dst[r], ref)
            rb = make_row_buf(raw_rows[r])
            assert float(call_dot(lib, rb, act_buf, n, typ)) == float(dst[r])
            max_err = max(max_err, err)
        return max_err

    rng = random.Random(77)
    f32_raw = []
    f32_vals = []
    for _ in range(3):
        vals = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        f32_raw.append(struct.pack("<%df" % n, *vals))
        f32_vals.append(vals)
    max_f32 = check_rows(0, f32_raw, f32_vals, "f32")

    rng = random.Random(88)
    bf16_raw = []
    bf16_vals = []
    for _ in range(3):
        raw = bytearray()
        vals = []
        for _ in range(n):
            v = rng.uniform(-2.0, 2.0)
            bits = struct.unpack("<I", struct.pack("<f", v))[0]
            h = (bits >> 16) & 0xffff
            raw += struct.pack("<H", h)
            vals.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
        bf16_raw.append(bytes(raw))
        bf16_vals.append(vals)
    max_bf16 = check_rows(30, bf16_raw, bf16_vals, "bf16")

    rng = random.Random(99)
    q8_raw = []
    q8_vals = []
    for _ in range(3):
        raw = bytearray()
        vals = []
        for _blk in range(8):
            d = rng.uniform(-0.05, 0.05)
            h = struct.unpack("<H", struct.pack("<e", d))[0]
            d32 = struct.unpack("<e", struct.pack("<H", h))[0]
            raw += struct.pack("<H", h)
            qs = [rng.randint(-128, 127) for _ in range(32)]
            raw += struct.pack("<32b", *qs)
            vals.extend([float(q) * d32 for q in qs])
        q8_raw.append(bytes(raw))
        q8_vals.append(vals)
    max_q8 = check_rows(8, q8_raw, q8_vals, "q8_0")
    print("synthetic: f32 max_abs=%.6g bf16 max_abs=%.6g q8_0 max_abs=%.6g" % (max_f32, max_bf16, max_q8))


def test_real_rows(lib, oracle, gguf_path, read_rows=3):
    f, version, data_start, tensors = parse_gguf(gguf_path)
    selected = select_tensors(tensors)
    missing = [t for t in REQUIRED_TYPES if t not in selected]
    assert not missing, "model is missing required sample types: %r" % missing
    total_read = 0
    worst = (0.0, None)
    for typ in REQUIRED_TYPES:
        score, name, dims, typ2, off, rows, n, row_bytes = selected[typ]
        traits = oracle_traits(oracle, typ)
        if typ == 0:
            blck, tsize, to_float = 1, 4, None
            oname = "f32"
        else:
            assert traits is not None, "oracle lacks type %d" % typ
            oname, blck, tsize, to_float = traits
        assert oname == TYPE_NAMES[typ], "type name mismatch %d: %s" % (typ, oname)
        exp_blck, exp_bytes = EXPECTED_BLOCK[typ]
        assert blck == exp_blck and tsize == exp_bytes, (
            "ggml block mismatch type %d: got (%d,%d) expected (%d,%d)" % (typ, blck, tsize, exp_blck, exp_bytes))
        assert row_bytes == (n // blck) * tsize
        take = min(read_rows, rows)
        want = take * row_bytes
        f.seek(data_start + off)
        data = f.read(want)
        assert len(data) == want, "short row read for %s" % name
        total_read += want
        acts = make_acts(n, 1000 + typ)
        act_buf = (ctypes.c_float * n)(*acts)
        row_buf = make_row_buf(data)
        dst = (ctypes.c_float * take)()
        call_gemv(lib, row_buf, act_buf, n, typ, dst, take)
        max_err = 0.0
        max_ratio = 0.0
        for r in range(take):
            row_slice = data[r * row_bytes:(r + 1) * row_bytes]
            rb = make_row_buf(row_slice)
            dot_val = call_dot(lib, rb, act_buf, n, typ)
            assert float(dot_val) == float(dst[r]), (
                "gemv row mismatch type %d row %d: %.9g vs %.9g" % (typ, r, dot_val, dst[r]))
            weights = dequant_oracle(oracle, typ, rb, n)
            ref, abs_sum = ref_dot(weights, acts)
            err = abs(float(dot_val) - ref)
            ratio = err / max(abs_sum, 1e-12)
            max_err = max(max_err, err)
            max_ratio = max(max_ratio, ratio)
            tol = 2e-5 * max(abs_sum, 1.0) + 1e-6
            assert err <= tol, (
                "type %d row %d err %.6g tol %.6g (got %.9g ref %.9g)" % (
                    typ, r, err, tol, dot_val, ref))
        if max_err > worst[0]:
            worst = (max_err, typ)
        print("real type %2d %-8s %-38s dims=%-16s n=%4d rows_read=%d row_bytes=%4d "
              "max_abs=%.3g max_rel_sum=%.3g" % (
                  typ, TYPE_NAMES[typ], name, str(dims), n, take, row_bytes, max_err, max_ratio))
    f.close()
    print("real rows: types=%d total_bytes_read=%d worst_abs=%.6g(type %d)" % (
        len(REQUIRED_TYPES), total_read, worst[0], worst[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", action="append", default=[], help="GGUF file(s) to sample real rows from")
    parser.add_argument("--oracle", help="path to libggml-base.so oracle")
    parser.add_argument("--build-dir", help="directory for quant.o/libquant.so (default: temp dir)")
    args = parser.parse_args()
    if args.gguf and not args.oracle:
        parser.error("--gguf requires --oracle")

    source_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmp = None
    build_dir = args.build_dir
    if build_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="q4_quant_")
        build_dir = tmp.name
    else:
        os.makedirs(build_dir, exist_ok=True)
    try:
        so_path = build_library(source_dir, build_dir)
        lib = ctypes.CDLL(so_path)
        lib.q4_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.q4_dot.restype = ctypes.c_float
        lib.q4_gemv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32]
        lib.q4_gemv.restype = None

        test_fail_closed(lib)
        print("fail-closed: PASS")
        test_synthetic_f32_bf16_q8(lib)
        print("synthetic: PASS")
        if args.gguf:
            oracle = load_oracle(args.oracle)
            for path in args.gguf:
                test_real_rows(lib, oracle, path)
            print("real-row oracle cross-check: PASS")
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    main()
