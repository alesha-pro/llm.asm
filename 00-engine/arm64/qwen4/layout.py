#!/usr/bin/env python3
"""Build the Qwen4-35B-A3B GGUF loader layout tables (layout.inc).

Usage: layout.py MAIN.gguf PLE.gguf [--layers] > layout.inc

Reads GGUF metadata and tensor indices only.  The weight data section is
never read.  Validates the supported model layout: metadata values, split
metadata, tensor names/dimensions/types, byte bounds and PLE metadata.
Also checks the FNV-1a 64 hash of the metadata/header bytes.  Weight
contents are not read or verified here; SHA-256 of the model files must be
checked separately.  Emits position-independent assembler descriptors plus
the metadata hash for the runtime loader to check.  With --layers, emits
the GB10 whole-layer node tables instead; both outputs run the same input
validation and size/FNV checks.
"""
import math
import os
import struct
import sys

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3
MASK64 = (1 << 64) - 1

# Expected metadata/header FNV-1a 64 hash for the supported split model.
# Covers metadata and tensor index bytes only; check SHA-256 separately.
EXPECTED_MAIN_META_FNV = 0x85d9dfb678f5c6b6
EXPECTED_PLE_META_FNV = 0x181604025450f000
EXPECTED_MAIN_SIZE = 15537914144
EXPECTED_PLE_SIZE = 21760487616

# GGML type id -> (name, block elements, bytes per block)
TYPE_INFO = {
    0: ("F32", 1, 4),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

# GGUF scalar value type -> struct format / byte size
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
       6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
               10: 8, 11: 8, 12: 8}
MAX_KEEP_ARRAY = 4096

GTYPE_F32 = 0
GTYPE_Q8_0 = 8
GTYPE_Q4_K = 12
GTYPE_Q5_K = 13
GTYPE_Q6_K = 14
GTYPE_IQ2_XXS = 16
GTYPE_IQ2_XS = 17
GTYPE_IQ3_XXS = 18
GTYPE_IQ3_S = 21
GTYPE_IQ2_S = 22
GTYPE_IQ4_XS = 23
GTYPE_IQ1_M = 29
GTYPE_BF16 = 30

EXPS_GU_TYPES = {GTYPE_IQ2_XXS, GTYPE_IQ2_XS, GTYPE_IQ3_XXS,
                 GTYPE_IQ3_S, GTYPE_IQ2_S, GTYPE_IQ1_M}
EXPS_DOWN_TYPES = {GTYPE_IQ2_XXS, GTYPE_IQ2_XS, GTYPE_IQ3_XXS,
                   GTYPE_IQ3_S, GTYPE_IQ2_S}
QKV_TYPES = {GTYPE_Q4_K, GTYPE_Q5_K, GTYPE_IQ4_XS}
SSM_OUT_TYPES = {GTYPE_Q4_K, GTYPE_Q5_K, GTYPE_Q6_K, GTYPE_IQ4_XS}
ATTN_OUT_TYPES = {GTYPE_Q4_K, GTYPE_Q5_K, GTYPE_Q6_K}


class LayoutError(Exception):
    pass


def fail(msg):
    raise LayoutError(msg)


class Reader:
    """Bounded reader that hashes every consumed header byte."""

    def __init__(self, path):
        self.path = path
        try:
            self.f = open(path, "rb")
        except OSError as e:
            fail("%s: %s" % (path, e))
        self.size = os.fstat(self.f.fileno()).st_size
        self.pos = 0
        self.hash = FNV_OFFSET

    def close(self):
        self.f.close()

    def _hash_chunk(self, b):
        h = self.hash
        for x in b:
            h = ((h ^ x) * FNV_PRIME) & MASK64
        self.hash = h

    def read(self, n):
        if n < 0 or self.pos + n > self.size:
            fail("%s: truncated at offset %d" % (self.path, self.pos))
        b = self.f.read(n)
        if len(b) != n:
            fail("%s: truncated read at offset %d" % (self.path, self.pos))
        self.pos += n
        self._hash_chunk(b)
        return b

    def skip(self, n):
        if n < 0 or self.pos + n > self.size:
            fail("%s: truncated at offset %d" % (self.path, self.pos))
        left = n
        while left:
            chunk = self.f.read(min(left, 65536))
            if not chunk:
                fail("%s: truncated skip at offset %d" % (self.path, self.pos))
            self._hash_chunk(chunk)
            left -= len(chunk)
        self.pos += n

    def u16(self):
        return struct.unpack("<H", self.read(2))[0]

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        if n > (1 << 24):
            fail("%s: unreasonable string length %d" % (self.path, n))
        return self.read(n).decode("utf-8", "strict")

    def skip_string(self):
        n = self.u64()
        if n > (1 << 24):
            fail("%s: unreasonable string length %d" % (self.path, n))
        self.skip(n)


def read_value(r, t):
    if t in SCALAR_SIZE:
        b = r.read(SCALAR_SIZE[t])
        return struct.unpack("<" + FMT[t], b)[0]
    if t == 8:
        return r.string()
    if t == 9:
        et = r.u32()
        n = r.u64()
        if et == 8:
            if n > (r.size - r.pos) // 8:
                fail("truncated string array")
            if n <= 64:
                vals = [r.string() for _ in range(n)]
                return (et, n, vals)
            for _ in range(n):
                r.skip_string()
            return (et, n, None)
        if et not in SCALAR_SIZE:
            fail("unsupported array element type %d" % et)
        elemsz = SCALAR_SIZE[et]
        if n > (r.size - r.pos) // elemsz:
            fail("truncated array")
        if n <= MAX_KEEP_ARRAY:
            b = r.read(elemsz * n)
            vals = list(struct.unpack("<" + FMT[et] * n, b))
            return (et, n, vals)
        r.skip(elemsz * n)
        return (et, n, None)
    fail("unsupported metadata value type %d" % t)


def parse_gguf(path):
    r = Reader(path)
    if r.read(4) != b"GGUF":
        fail("%s: bad magic" % path)
    version = r.u32()
    nt = r.u64()
    nkv = r.u64()
    if version != 3:
        fail("%s: expected GGUF v3, got %d" % (path, version))
    if nt > 100000 or nkv > 100000:
        fail("%s: implausible header counts" % path)
    kv = {}
    for _ in range(nkv):
        k = r.string()
        if k in kv:
            fail("%s: duplicate metadata key %s" % (path, k))
        t = r.u32()
        kv[k] = (t, read_value(r, t))
    tensors = {}
    for _ in range(nt):
        name = r.string()
        if name in tensors:
            fail("%s: duplicate tensor %s" % (path, name))
        nd = r.u32()
        if nd < 1 or nd > 8:
            fail("%s: bad tensor ndim %d" % (path, nd))
        dims = tuple(r.u64() for _ in range(nd))
        typ = r.u32()
        off = r.u64()
        tensors[name] = (dims, typ, off)
    header_end = r.pos
    fnv = r.hash
    size = r.size
    r.close()
    if "general.alignment" in kv:
        at, av = kv["general.alignment"]
        if at != 4 or av != 32:
            fail("%s: unsupported alignment metadata" % path)
        align = av
    else:
        align = 32
    data_off = (header_end + align - 1) // align * align
    return {
        "kv": kv,
        "tensors": tensors,
        "header_end": header_end,
        "data_off": data_off,
        "size": size,
        "align": align,
        "fnv": fnv,
        "nt": nt,
        "nkv": nkv,
        "version": version,
    }


def tensor_bytes(dims, typ):
    if typ not in TYPE_INFO:
        fail("unsupported ggml type %d" % typ)
    _, blk, bb = TYPE_INFO[typ]
    n = 1
    for d in dims:
        if d == 0:
            fail("zero tensor dimension")
        n *= d
        if n > (1 << 62):
            fail("tensor dimensions overflow")
    if n % blk:
        fail("tensor elements %d not a multiple of block %d" % (n, blk))
    return n // blk * bb


def validate_bounds(info, label):
    data_size = info["size"] - info["data_off"]
    if data_size < 0:
        fail("%s: data offset beyond file size" % label)
    spans = []
    for name, (dims, typ, off) in info["tensors"].items():
        nb = tensor_bytes(dims, typ)
        if off % info["align"] != 0:
            fail("%s: tensor %s unaligned offset" % (label, name))
        if off > data_size or nb > data_size - off:
            fail("%s: tensor %s out of bounds" % (label, name))
        spans.append((off, off + nb, name))
    spans.sort()
    end = 0
    for a, b, name in spans:
        if a < end:
            fail("%s: tensor %s overlaps previous" % (label, name))
        end = b
    if end != data_size:
        fail("%s: file size %d does not match tensor bounds" % (label, info["size"]))


def req_scalar(kv, key, vtype, expected=None):
    if key not in kv:
        fail("missing metadata key %s" % key)
    t, v = kv[key]
    if t != vtype:
        fail("metadata key %s has type %d, expected %d" % (key, t, vtype))
    if expected is not None:
        if isinstance(expected, float):
            if not math.isfinite(v) or abs(v - expected) > max(1e-12, abs(expected) * 1e-9):
                fail("metadata key %s value mismatch" % key)
        elif v != expected:
            fail("metadata key %s value mismatch" % key)
    return v


def req_array(kv, key, elem_type, count, expected=None):
    if key not in kv:
        fail("missing metadata key %s" % key)
    t, v = kv[key]
    if t != 9:
        fail("metadata key %s has type %d, expected array" % (key, t))
    et, n, vals = v
    if et != elem_type or n != count:
        fail("metadata key %s array type/count mismatch" % key)
    if expected is not None:
        if vals is None or len(vals) != count or list(vals) != list(expected):
            fail("metadata key %s array values mismatch" % key)
    return vals


def req_string(kv, key, expected):
    v = req_scalar(kv, key, 8)
    if v != expected:
        fail("metadata key %s value mismatch" % key)
    return v


def validate_main_metadata(kv, ple_tensors_rows):
    req_string(kv, "general.architecture", "qwen4exp")
    req_string(kv, "general.type", "model")
    req_string(kv, "general.name", "Qwen4 35B A3B GSQ-RCO")
    req_string(kv, "general.basename", "Qwen4-35B-A3B")
    req_string(kv, "general.size_label", "256x23B")
    req_string(kv, "general.license", "apache-2.0")
    req_scalar(kv, "general.file_type", 4, 23)
    req_scalar(kv, "general.quantization_version", 4, 2)

    a = "qwen4exp."
    req_scalar(kv, a + "context_length", 4, 1048576)
    req_scalar(kv, a + "embedding_length", 4, 2048)
    req_scalar(kv, a + "attention.head_count", 4, 16)
    req_scalar(kv, a + "attention.head_count_kv", 4, 2)
    req_array(kv, a + "rope.dimension_sections", 5, 4, [11, 11, 10, 0])
    req_scalar(kv, a + "rope.freq_base", 6, 10000000.0)
    req_scalar(kv, a + "attention.layer_norm_rms_epsilon", 6, 1e-6)
    req_scalar(kv, a + "expert_count", 4, 256)
    req_scalar(kv, a + "expert_used_count", 4, 8)
    req_scalar(kv, a + "attention.key_length", 4, 256)
    req_scalar(kv, a + "attention.value_length", 4, 256)
    req_scalar(kv, a + "expert_feed_forward_length", 4, 512)
    req_scalar(kv, a + "expert_shared_feed_forward_length", 4, 512)
    req_scalar(kv, a + "ssm.conv_kernel", 4, 4)
    req_scalar(kv, a + "ssm.state_size", 4, 128)
    req_scalar(kv, a + "ssm.group_count", 4, 16)
    req_scalar(kv, a + "ssm.time_step_rank", 4, 32)
    req_scalar(kv, a + "ssm.inner_size", 4, 4096)
    req_scalar(kv, a + "full_attention_interval", 4, 4)
    req_scalar(kv, a + "rope.dimension_count", 4, 64)
    req_scalar(kv, a + "hyper_connection.count", 4, 4)
    req_scalar(kv, a + "hyper_connection.low_rank", 4, 256)
    req_scalar(kv, a + "attention.indexer.head_count", 4, 4)
    req_scalar(kv, a + "attention.indexer.key_length", 4, 128)
    req_scalar(kv, a + "attention.indexer.top_k", 4, 2048)

    ple_layers = req_array(kv, a + "ple.layers", 5, 1, [1])
    req_scalar(kv, a + "ple.ngram_size", 4, 3)
    req_scalar(kv, a + "ple.heads_per_ngram", 4, 8)
    req_scalar(kv, a + "ple.conv_kernel", 4, 4)
    req_scalar(kv, a + "ple.eos_token_id", 4, 248044)
    req_scalar(kv, a + "ple.image_token_id", 4, 248056)
    req_scalar(kv, a + "embedding_length_per_layer_input", 4, 128)
    mult = req_array(kv, a + "ple.layer_multipliers", 10, 3)
    off = req_array(kv, a + "ple.head_offsets", 10, 16)
    voc = req_array(kv, a + "ple.head_vocab_sizes", 10, 16)
    if any(x == 0 for x in mult):
        fail("zero PLE layer multiplier")
    if any(x <= 0 for x in voc):
        fail("bad PLE head vocab size")
    if any(o + v > ple_tensors_rows for o, v in zip(off, voc)):
        fail("PLE head range exceeds embedding rows")
    if any(off[i + 1] < off[i] for i in range(15)):
        fail("PLE head offsets not monotonic")

    req_scalar(kv, a + "block_count", 4, 41)
    req_scalar(kv, a + "nextn_predict_layers", 4, 1)
    expected_compress = [4 if (i % 4 == 3 or i == 40) else 0 for i in range(41)]
    req_array(kv, a + "attention.compress_ratios", 5, 41, expected_compress)
    expected_recurrent = [(i % 4 != 3 and i != 40) for i in range(41)]
    req_array(kv, a + "attention.recurrent_layers", 7, 41, expected_recurrent)

    req_string(kv, "tokenizer.ggml.model", "gpt2")
    req_string(kv, "tokenizer.ggml.pre", "qwen4")
    req_array(kv, "tokenizer.ggml.tokens", 8, 248320)
    req_array(kv, "tokenizer.ggml.token_type", 5, 248320)
    req_array(kv, "tokenizer.ggml.merges", 8, 247587)
    req_scalar(kv, "tokenizer.ggml.eos_token_id", 4, 248046)
    req_scalar(kv, "tokenizer.ggml.padding_token_id", 4, 248044)
    req_scalar(kv, "tokenizer.ggml.add_bos_token", 7, False)
    req_scalar(kv, "tokenizer.ggml.add_eos_token", 7, False)

    req_scalar(kv, "split.no", 2, 0)
    req_scalar(kv, "split.count", 2, 2)
    req_scalar(kv, "split.tensors.count", 5, 912)
    return (ple_layers, mult, off, voc)


def validate_ple_metadata(kv):
    if set(kv.keys()) != {"split.no", "split.count", "split.tensors.count"}:
        fail("PLE metadata key set mismatch")
    req_scalar(kv, "split.no", 2, 1)
    req_scalar(kv, "split.count", 2, 2)
    req_scalar(kv, "split.tensors.count", 5, 912)


def add_slot_schema(tensors, expected, layer, slot, suffix, dims, allowed_types):
    name = "blk.%d.%s" % (layer, suffix)
    expected.add(name)
    if name not in tensors:
        fail("missing tensor %s" % name)
    tdims, typ, off = tensors[name]
    if tdims != dims:
        fail("tensor %s dims %r, expected %r" % (name, tdims, dims))
    if typ not in allowed_types:
        fail("tensor %s type %d not allowed" % (name, typ))
    return typ


def validate_main_tensors(info, recurrent_layers, ple_layers):
    tensors = info["tensors"]
    expected = set()

    globals_schema = {
        "token_embd.weight": ((2048, 248320), {GTYPE_BF16}),
        "output.weight": ((2048, 248320), {GTYPE_Q6_K}),
        "output_hc_norm.weight": ((8192,), {GTYPE_F32}),
        "output_hc_down.weight": ((8192, 256), {GTYPE_BF16}),
        "output_hc_up.weight": ((256, 8192), {GTYPE_BF16}),
    }
    for name, (dims, types) in globals_schema.items():
        expected.add(name)
        if name not in tensors:
            fail("missing tensor %s" % name)
        tdims, typ, off = tensors[name]
        if tdims != dims:
            fail("tensor %s dims mismatch" % name)
        if typ not in types:
            fail("tensor %s type %d not allowed" % (name, typ))

    for l in range(41):
        # Common hyper-connection + MoE slots 0..13.
        common = [
            (0, "hc_attn_norm.weight", (8192,), {GTYPE_F32}),
            (1, "hc_attn_down_inject.weight", (8192, 260), {GTYPE_Q8_0}),
            (2, "hc_attn_up.weight", (256, 8192), {GTYPE_Q8_0}),
            (3, "hc_ffn_norm.weight", (8192,), {GTYPE_F32}),
            (4, "hc_ffn_down_inject.weight", (8192, 260), {GTYPE_Q8_0}),
            (5, "hc_ffn_up.weight", (256, 8192), {GTYPE_Q8_0}),
            (6, "ffn_gate_inp.weight", (2048, 256), {GTYPE_F32}),
            (7, "ffn_gate_exps.weight", (2048, 512, 256), EXPS_GU_TYPES),
            (8, "ffn_up_exps.weight", (2048, 512, 256), EXPS_GU_TYPES),
            (9, "ffn_down_exps.weight", (512, 2048, 256), EXPS_DOWN_TYPES),
            (10, "ffn_gate_inp_shexp.weight", (2048,), {GTYPE_F32}),
            (11, "ffn_gate_shexp.weight", (2048, 512), {GTYPE_Q8_0}),
            (12, "ffn_up_shexp.weight", (2048, 512), {GTYPE_Q8_0}),
            (13, "ffn_down_shexp.weight", (512, 2048), {GTYPE_Q8_0}),
        ]
        if l == 40:
            # MTP layer 40 is not used by the engine, but check its fixed
            # shape/type family as part of layout validation.
            common = [(s, n, d, {GTYPE_F32, GTYPE_Q4_K} if d != (2048, 256) and d != (2048,)
                       else {GTYPE_F32}) for (s, n, d, t) in common]
        for s, suffix, dims, types in common:
            gt = add_slot_schema(tensors, expected, l, s, suffix, dims, types)
            if s == 7:
                gate_type = gt
            if s == 8:
                if gt != gate_type:
                    fail("blk.%d gate/up expert types differ" % l)

        if recurrent_layers[l]:
            ssm = [
                (14, "attn_qkv_gate.weight", (2048, 12288), QKV_TYPES),
                (15, "ssm_beta_alpha.weight", (2048, 64), {GTYPE_BF16}),
                (16, "ssm_a", (32,), {GTYPE_F32}),
                (17, "ssm_dt.bias", (32,), {GTYPE_F32}),
                (18, "ssm_conv1d.weight", (4, 8192), {GTYPE_F32}),
                (19, "ssm_norm.weight", (128,), {GTYPE_F32}),
                (20, "ssm_out.weight", (4096, 2048), SSM_OUT_TYPES),
            ]
            for s, suffix, dims, types in ssm:
                add_slot_schema(tensors, expected, l, s, suffix, dims, types)
        else:
            attn = [
                (21, "attn_q.weight", (2048, 8192), QKV_TYPES),
                (22, "attn_k.weight", (2048, 512), {GTYPE_BF16}),
                (23, "attn_v.weight", (2048, 512), {GTYPE_BF16}),
                (24, "attn_q_norm.weight", (256,), {GTYPE_F32}),
                (25, "attn_k_norm.weight", (256,), {GTYPE_F32}),
                (26, "attn_output.weight", (4096, 2048), ATTN_OUT_TYPES),
            ]
            if l == 40:
                attn = [(s, n, d, {GTYPE_F32, GTYPE_Q4_K} if d not in ((256,),) else {GTYPE_F32})
                        for (s, n, d, t) in attn]
            for s, suffix, dims, types in attn:
                add_slot_schema(tensors, expected, l, s, suffix, dims, types)

        if l in ple_layers:
            ple = [
                (27, "ple_key.weight", (2048, 8192), {GTYPE_BF16}),
                (28, "ple_value.weight", (2048, 2048), {GTYPE_BF16}),
                (29, "ple_norm_key.weight", (8192,), {GTYPE_F32}),
                (30, "ple_norm_query.weight", (8192,), {GTYPE_F32}),
                (31, "ple_norm_conv.weight", (8192,), {GTYPE_F32}),
                (32, "ple_conv1d.weight", (4, 8192), {GTYPE_BF16}),
            ]
            for s, suffix, dims, types in ple:
                add_slot_schema(tensors, expected, l, s, suffix, dims, types)

    # Indexer weights exist on compressed (full attention) layers including 40.
    for l in range(41):
        if recurrent_layers[l]:
            continue
        idx = [
            ("indexer.q_proj.weight", (2048, 512), {GTYPE_BF16}),
            ("indexer.q_norm.weight", (128,), {GTYPE_F32}),
            ("indexer.k_proj.weight", (2048, 128), {GTYPE_BF16}),
            ("indexer.k_norm.weight", (128,), {GTYPE_F32}),
        ]
        for suffix, dims, types in idx:
            name = "blk.%d.%s" % (l, suffix)
            expected.add(name)
            if name not in tensors:
                fail("missing tensor %s" % name)
            tdims, typ, off = tensors[name]
            if tdims != dims:
                fail("tensor %s dims mismatch" % name)
            if typ not in types:
                fail("tensor %s type %d not allowed" % (name, typ))

    nextn = {
        "blk.40.nextn.eh_proj.weight": ((4096, 2048), {GTYPE_Q4_K}),
        "blk.40.nextn.enorm.weight": ((2048,), {GTYPE_F32}),
        "blk.40.nextn.hc_head_down.weight": ((8192, 256), {GTYPE_Q4_K}),
        "blk.40.nextn.hc_head_norm.weight": ((8192,), {GTYPE_F32}),
        "blk.40.nextn.hc_head_up.weight": ((256, 8192), {GTYPE_Q4_K}),
        "blk.40.nextn.hnorm.weight": ((8192,), {GTYPE_F32}),
    }
    for name, (dims, types) in nextn.items():
        expected.add(name)
        if name not in tensors:
            fail("missing tensor %s" % name)
        tdims, typ, off = tensors[name]
        if tdims != dims:
            fail("tensor %s dims mismatch" % name)
        if typ not in types:
            fail("tensor %s type %d not allowed" % (name, typ))

    if set(tensors.keys()) != expected:
        missing = sorted(expected - set(tensors.keys()))
        extra = sorted(set(tensors.keys()) - expected)
        fail("tensor set mismatch missing=%r extra=%r" % (missing[:4], extra[:4]))
    if len(expected) != 911:
        fail("expected tensor count mismatch")
    return expected


def validate_ple_tensors(info):
    tensors = info["tensors"]
    if set(tensors.keys()) != {"per_layer_token_embd.weight"}:
        fail("PLE tensor set mismatch")
    dims, typ, off = tensors["per_layer_token_embd.weight"]
    if dims != (128, 160003584):
        fail("PLE embedding dims mismatch")
    if typ != GTYPE_Q8_0:
        fail("PLE embedding type mismatch")
    return true_rows(dims)


def true_rows(dims):
    return dims[1] if len(dims) >= 2 else 1


def make_descriptor(info, name, flags):
    dims, typ, off = info["tensors"][name]
    if typ not in TYPE_INFO:
        fail("unsupported type for descriptor")
    _, blk, bb = TYPE_INFO[typ]
    cols = dims[0]
    if cols % blk:
        fail("descriptor cols not block aligned: %s" % name)
    row_bytes = cols // blk * bb
    if len(dims) == 1:
        rows = 1
        stride = 0
    elif len(dims) == 2:
        rows = dims[1]
        stride = 0
    elif len(dims) == 3:
        if dims[2] != 256:
            fail("unexpected expert count for %s" % name)
        rows = dims[1]
        stride = rows * row_bytes
    else:
        fail("unexpected descriptor ndim for %s" % name)
    abs_off = info["data_off"] + off
    if abs_off == 0:
        fail("zero descriptor offset")
    return (abs_off, typ, cols, rows, flags, stride)


def emit_layout(main, ple, ple_mult, ple_off, ple_voc):
    out = []
    w = out.append
    w("/* Generated by layout.py from GGUF metadata/indices. Do not edit. */")
    w(".section .rodata")
    w(".balign 8")
    w("q4_layout_meta:")
    for label, info in (("main", main), ("ple", ple)):
        w("    /* %s record */" % label)
        w("    .quad %d" % info["size"])
        w("    .quad %d" % info["header_end"])
        w("    .quad %d" % info["data_off"])
        w("    .quad 0x%016x" % info["fnv"])
        w("    .quad %d" % info["nt"])
        w("    .quad %d" % info["nkv"])
        w("    .quad 0x%08x" % 0x46554747)
        w("    .quad %d" % info["version"])
    w("")
    w(".balign 32")
    w("q4_layout_desc:")
    # 41 layers * 33 slots * 32 bytes
    for layer in range(41):
        for slot in range(33):
            desc = None
            if layer == 40:
                if slot == 0:
                    desc = make_descriptor(main, "token_embd.weight", 0)
                elif slot == 1:
                    desc = make_descriptor(main, "output.weight", 0)
                elif slot == 2:
                    desc = make_descriptor(main, "output_hc_norm.weight", 0)
                elif slot == 3:
                    desc = make_descriptor(main, "output_hc_down.weight", 0)
                elif slot == 4:
                    desc = make_descriptor(main, "output_hc_up.weight", 0)
                elif slot == 5:
                    desc = make_descriptor(ple, "per_layer_token_embd.weight", 1)
            else:
                name = slot_name(layer, slot, main)
                if name is not None:
                    desc = make_descriptor(main, name, 0)
            w("    /* layer %d slot %d */" % (layer, slot))
            if desc is None:
                w("    .quad 0, 0, 0, 0")
            else:
                off, typ, cols, rows, flags, stride = desc
                w("    .quad %d" % off)
                w("    .word %d" % typ)
                w("    .word %d" % cols)
                w("    .word %d" % rows)
                w("    .word %d" % flags)
                w("    .quad %d" % stride)
    w("")
    for label, vals in (("ple_mult", ple_mult), ("ple_off", ple_off), ("ple_voc", ple_voc)):
        w(".balign 8")
        w(".globl %s" % label)
        w(".type %s, @object" % label)
        w("%s:" % label)
        for v in vals:
            w("    .quad %d" % int(v))
        w(".size %s, %d" % (label, 8 * len(vals)))
    return "\n".join(out) + "\n"


SLOT_SUFFIX = {
    0: "hc_attn_norm.weight",
    1: "hc_attn_down_inject.weight",
    2: "hc_attn_up.weight",
    3: "hc_ffn_norm.weight",
    4: "hc_ffn_down_inject.weight",
    5: "hc_ffn_up.weight",
    6: "ffn_gate_inp.weight",
    7: "ffn_gate_exps.weight",
    8: "ffn_up_exps.weight",
    9: "ffn_down_exps.weight",
    10: "ffn_gate_inp_shexp.weight",
    11: "ffn_gate_shexp.weight",
    12: "ffn_up_shexp.weight",
    13: "ffn_down_shexp.weight",
    14: "attn_qkv_gate.weight",
    15: "ssm_beta_alpha.weight",
    16: "ssm_a",
    17: "ssm_dt.bias",
    18: "ssm_conv1d.weight",
    19: "ssm_norm.weight",
    20: "ssm_out.weight",
    21: "attn_q.weight",
    22: "attn_k.weight",
    23: "attn_v.weight",
    24: "attn_q_norm.weight",
    25: "attn_k_norm.weight",
    26: "attn_output.weight",
    27: "ple_key.weight",
    28: "ple_value.weight",
    29: "ple_norm_key.weight",
    30: "ple_norm_query.weight",
    31: "ple_norm_conv.weight",
    32: "ple_conv1d.weight",
}


def slot_name(layer, slot, main):
    name = "blk.%d.%s" % (layer, SLOT_SUFFIX[slot])
    return name if name in main["tensors"] else None


def main(argv):
    args = list(argv[1:])
    layers = False
    if "--layers" in args:
        args.remove("--layers")
        layers = True
    if len(args) != 2:
        sys.stderr.write("usage: layout.py MAIN.gguf PLE.gguf [--layers] > layout.inc\n")
        return 2
    main_path, ple_path = args[0], args[1]
    try:
        main_info = parse_gguf(main_path)
        ple_info = parse_gguf(ple_path)
        validate_ple_metadata(ple_info["kv"])
        ple_rows = validate_ple_tensors(ple_info)
        validate_bounds(ple_info, "ple")
        validate_bounds(main_info, "main")
        ple_layers, mult, off, voc = validate_main_metadata(main_info["kv"], ple_rows)
        validate_main_tensors(main_info,
                              req_array(main_info["kv"], "qwen4exp.attention.recurrent_layers",
                                        7, 41),
                              ple_layers)
        if main_info["size"] != EXPECTED_MAIN_SIZE:
            fail("main file size mismatch")
        if ple_info["size"] != EXPECTED_PLE_SIZE:
            fail("PLE file size mismatch")
        if main_info["nt"] != 911 or ple_info["nt"] != 1:
            fail("split tensor count mismatch")
        if main_info["nkv"] != 68:
            fail("main metadata key count mismatch")
        if main_info["fnv"] != EXPECTED_MAIN_META_FNV:
            fail("main metadata/header FNV hash mismatch")
        if ple_info["fnv"] != EXPECTED_PLE_META_FNV:
            fail("PLE metadata/header FNV hash mismatch")
        if layers:
            import gb10.layers
            out = gb10.layers.emit_layers(main_info, make_descriptor,
                                         slot_name, TYPE_INFO)
    except (LayoutError, OSError, ValueError, struct.error, ImportError) as e:
        sys.stderr.write("layout.py: %s\n" % e)
        return 1
    if not layers:
        out = emit_layout(main_info, ple_info, mult, off, voc)
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
