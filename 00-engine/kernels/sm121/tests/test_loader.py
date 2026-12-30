#!/usr/bin/env python3
"""Reproducible loader tests for 00-engine/kernels/sm121/qwen4/loader.S.

Usage: python3 tests/test_loader.py MAIN.gguf PLE.gguf

Builds layout.inc with layout.py, assembles loader.S + upstream syscalls.S
with a temporary harness (external q4_gemv stubbed), and checks valid,
swapped, truncated and malformed inputs.  No weight data is printed or
modified; malformed files are sparse header copies in a temporary dir.
"""
import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
LOADER_S = REPO / "00-engine/kernels/sm121/qwen4/loader.S"
LAYOUT_PY = REPO / "00-engine/kernels/sm121/qwen4/layout.py"
SYSCALLS_S = REPO / "01-qwen3-inference/arm64/syscalls.S"
UPSTREAM_INC = REPO / "01-qwen3-inference/arm64"

HARNESS_S = r'''
    .text
    .globl _start
    .globl q4_gemv

q4_gemv:
    adrp    x9, stub_count
    add     x9, x9, :lo12:stub_count
    ldr     x10, [x9]
    add     x10, x10, #1
    str     x10, [x9]
    adrp    x9, stub_raw
    add     x9, x9, :lo12:stub_raw
    str     x0, [x9]
    adrp    x9, stub_in
    add     x9, x9, :lo12:stub_in
    str     x1, [x9]
    adrp    x9, stub_cols
    add     x9, x9, :lo12:stub_cols
    str     w2, [x9]
    adrp    x9, stub_type
    add     x9, x9, :lo12:stub_type
    str     w3, [x9]
    adrp    x9, stub_dst
    add     x9, x9, :lo12:stub_dst
    str     x4, [x9]
    adrp    x9, stub_rows
    add     x9, x9, :lo12:stub_rows
    str     w5, [x9]
    ret

p_space:
    mov     x0, #1
    adrp    x1, str_space
    add     x1, x1, :lo12:str_space
    b       write_cstr

p_nl:
    mov     x0, #1
    adrp    x1, str_nl
    add     x1, x1, :lo12:str_nl
    b       write_cstr

/* print_arr(x0 = u64 fields, x1 = count): decimal values separated by
 * spaces, terminated by newline.  Preserves callee-saved regs. */
print_arr:
    stp     x29, x30, [sp, #-32]!
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lpa_loop:
    cbz     x20, .Lpa_done
    mov     x0, #1
    ldr     x1, [x19], #8
    bl      write_u64
    bl      p_space
    sub     x20, x20, #1
    b       .Lpa_loop
.Lpa_done:
    bl      p_nl
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

/* emit_desc(w0 = layer, w1 = slot): prints layer slot type cols rows stride ptr */
emit_desc:
    stp     x29, x30, [sp, #-16]!
    adrp    x9, tmp_desc
    add     x9, x9, :lo12:tmp_desc
    mov     w10, w0
    str     x10, [x9, #0]
    mov     w11, w1
    str     x11, [x9, #8]
    bl      q4_tensor
    adrp    x9, tmp_desc
    add     x9, x9, :lo12:tmp_desc
    str     x0, [x9, #48]
    mov     w10, w1
    str     x10, [x9, #16]
    mov     w10, w2
    str     x10, [x9, #24]
    mov     w10, w3
    str     x10, [x9, #32]
    str     x4, [x9, #40]
    mov     x0, x9
    mov     x1, #7
    bl      print_arr
    ldp     x29, x30, [sp], #16
    ret

/* emit_stub(x0 = tag): prints tag count raw in cols type dst rows dummy_in dummy_out */
emit_stub:
    stp     x29, x30, [sp, #-16]!
    adrp    x9, tmp_stub
    add     x9, x9, :lo12:tmp_stub
    str     x0, [x9, #0]
    adrp    x10, stub_count
    add     x10, x10, :lo12:stub_count
    ldr     x11, [x10]
    str     x11, [x9, #8]
    adrp    x10, stub_raw
    add     x10, x10, :lo12:stub_raw
    ldr     x11, [x10]
    str     x11, [x9, #16]
    adrp    x10, stub_in
    add     x10, x10, :lo12:stub_in
    ldr     x11, [x10]
    str     x11, [x9, #24]
    adrp    x10, stub_cols
    add     x10, x10, :lo12:stub_cols
    ldr     w11, [x10]
    str     w11, [x9, #32]
    adrp    x10, stub_type
    add     x10, x10, :lo12:stub_type
    ldr     w11, [x10]
    str     w11, [x9, #40]
    adrp    x10, stub_dst
    add     x10, x10, :lo12:stub_dst
    ldr     x11, [x10]
    str     x11, [x9, #48]
    adrp    x10, stub_rows
    add     x10, x10, :lo12:stub_rows
    ldr     w11, [x10]
    str     w11, [x9, #56]
    adrp    x11, dummy_in
    add     x11, x11, :lo12:dummy_in
    str     x11, [x9, #64]
    adrp    x11, dummy_out
    add     x11, x11, :lo12:dummy_out
    str     x11, [x9, #72]
    mov     x0, x9
    mov     x1, #10
    bl      print_arr
    ldp     x29, x30, [sp], #16
    ret

.macro CLR_REGS
    mov     x19, #0x19
    mov     x20, #0x20
    mov     x21, #0x21
    mov     x22, #0x22
    mov     x23, #0x23
    mov     x24, #0x24
    mov     x25, #0x25
    mov     x26, #0x26
    mov     x27, #0x27
    mov     x28, #0x28
.endm

.macro CHK_REGS fail
    mov     x9, #0x19
    cmp     x19, x9
    b.ne    \fail
    mov     x9, #0x20
    cmp     x20, x9
    b.ne    \fail
    mov     x9, #0x21
    cmp     x21, x9
    b.ne    \fail
    mov     x9, #0x22
    cmp     x22, x9
    b.ne    \fail
    mov     x9, #0x23
    cmp     x23, x9
    b.ne    \fail
    mov     x9, #0x24
    cmp     x24, x9
    b.ne    \fail
    mov     x9, #0x25
    cmp     x25, x9
    b.ne    \fail
    mov     x9, #0x26
    cmp     x26, x9
    b.ne    \fail
    mov     x9, #0x27
    cmp     x27, x9
    b.ne    \fail
    mov     x9, #0x28
    cmp     x28, x9
    b.ne    \fail
.endm

_start:
    mov     x29, xzr
    ldr     x0, [sp]
    add     x1, sp, #8
    cmp     x0, #4
    b.lo    .Lbadarg
    ldr     x2, [x1, #8]        /* argv1 */
    ldr     x3, [x1, #16]       /* argv2 */
    ldr     x4, [x1, #24]       /* argv3 mode */
    ldr     x5, [x1, #32]       /* argv4 */
    ldr     x6, [x1, #40]       /* argv5 */
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    str     x2, [x9, #0]
    str     x3, [x9, #8]
    str     x4, [x9, #16]
    str     x5, [x9, #24]
    str     x6, [x9, #32]
    ldrb    w7, [x4]
    cmp     w7, #'d'
    b.eq    .Lmode_dump
    cmp     w7, #'f'
    b.eq    .Lmode_fail
    cmp     w7, #'m'
    b.eq    .Lmode_mm
    cmp     w7, #'r'
    b.eq    .Lmode_reload
    mov     w0, #100
    b       .Lexit
.Lbadarg:
    mov     w0, #99
    b       .Lexit

.Lmode_dump:
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    bl      q4_load
    cbnz    w0, .Ldump_load_fail
    mov     w24, wzr
.Ldump_layer:
    mov     w25, wzr
.Ldump_slot:
    mov     w0, w24
    mov     w1, w25
    bl      q4_tensor
    cbz     x0, .Ldump_next
    adrp    x9, tmp_vals
    add     x9, x9, :lo12:tmp_vals
    str     x0, [x9, #0]
    str     w1, [x9, #8]
    str     w2, [x9, #12]
    str     w3, [x9, #16]
    str     x4, [x9, #24]
    mov     x0, #1
    mov     x1, x24
    bl      write_u64
    bl      p_space
    mov     x0, #1
    mov     x1, x25
    bl      write_u64
    bl      p_space
    adrp    x9, tmp_vals
    add     x9, x9, :lo12:tmp_vals
    mov     x0, #1
    ldr     w1, [x9, #8]
    bl      write_u64
    bl      p_space
    mov     x0, #1
    ldr     w1, [x9, #12]
    bl      write_u64
    bl      p_space
    mov     x0, #1
    ldr     w1, [x9, #16]
    bl      write_u64
    bl      p_space
    mov     x0, #1
    ldr     x1, [x9, #24]
    bl      write_u64
    bl      p_space
    mov     x0, #1
    ldr     x1, [x9, #0]
    bl      write_u64
    bl      p_nl
.Ldump_next:
    add     w25, w25, #1
    cmp     w25, #33
    b.lo    .Ldump_slot
    add     w24, w24, #1
    cmp     w24, #41
    b.lo    .Ldump_layer
    mov     w0, #0
    b       .Lexit
.Ldump_load_fail:
    mov     w0, #2
    b       .Lexit

.Lmode_fail:
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    bl      q4_load
    cbz     w0, .Lfail_accepted
    mov     w0, #0
    mov     w1, #0
    bl      q4_tensor
    cbnz    x0, .Lfail_tensor
    cbnz    w1, .Lfail_tensor
    cbnz    w2, .Lfail_tensor
    cbnz    w3, .Lfail_tensor
    cbnz    x4, .Lfail_tensor
    mov     w0, #0
    mov     w1, #0
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    bl      q4_mm
    adrp    x9, stub_count
    add     x9, x9, :lo12:stub_count
    ldr     x10, [x9]
    cbnz    x10, .Lfail_stub
    mov     w0, #0
    b       .Lexit
.Lfail_accepted:
    mov     w0, #11
    b       .Lexit
.Lfail_tensor:
    mov     w0, #12
    b       .Lexit
.Lfail_stub:
    mov     w0, #13
    b       .Lexit

.Lmode_reload:
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    bl      q4_load
    cbnz    w0, .Lreload_1
    mov     w0, #0
    mov     w1, #0
    bl      q4_tensor
    cbz     x0, .Lreload_2
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #24]
    ldr     x1, [x9, #32]
    bl      q4_load
    cbz     w0, .Lreload_3
    mov     w0, #0
    mov     w1, #0
    bl      q4_tensor
    cbnz    x0, .Lreload_4
    cbnz    w1, .Lreload_4
    cbnz    w2, .Lreload_4
    cbnz    w3, .Lreload_4
    cbnz    x4, .Lreload_4
    mov     w0, #0
    mov     w1, #0
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    bl      q4_mm
    adrp    x9, stub_count
    add     x9, x9, :lo12:stub_count
    ldr     x10, [x9]
    cbnz    x10, .Lreload_5
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    bl      q4_load
    cbnz    w0, .Lreload_6
    mov     w0, #0
    mov     w1, #0
    bl      q4_tensor
    cbz     x0, .Lreload_7
    mov     w0, #0
    b       .Lexit
.Lreload_1:
    mov     w0, #21
    b       .Lexit
.Lreload_2:
    mov     w0, #22
    b       .Lexit
.Lreload_3:
    mov     w0, #23
    b       .Lexit
.Lreload_4:
    mov     w0, #24
    b       .Lexit
.Lreload_5:
    mov     w0, #25
    b       .Lexit
.Lreload_6:
    mov     w0, #26
    b       .Lexit
.Lreload_7:
    mov     w0, #27
    b       .Lexit

.Lmode_mm:
    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    bl      q4_load
    cbnz    w0, .Lmm_load
    mov     w0, #0
    mov     w1, #7
    bl      emit_desc
    mov     w0, #0
    mov     w1, #13
    bl      emit_desc
    mov     w0, #40
    mov     w1, #5
    bl      emit_desc
    mov     w0, #0
    mov     w1, #21
    bl      emit_desc
    mov     w0, #0
    mov     w1, #27
    bl      emit_desc
    mov     w0, #1
    mov     w1, #21
    bl      emit_desc
    mov     w0, #3
    mov     w1, #14
    bl      emit_desc
    mov     w0, #40
    mov     w1, #6
    bl      emit_desc
    mov     w0, #41
    mov     w1, #0
    bl      emit_desc
    mov     w0, #0
    mov     w1, #33
    bl      emit_desc

    /* tag 1: MoE expert 5 on layer 0 slot 7 */
    mov     w0, #0
    mov     w1, #7
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #5
    bl      q4_mm
    mov     x0, #1
    bl      emit_stub

    /* tag 2: non-MoE expert 0 on layer 0 slot 13 */
    mov     w0, #0
    mov     w1, #13
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    bl      q4_mm
    mov     x0, #2
    bl      emit_stub

    /* tag 3: out-of-range expert 256 on MoE -> no call */
    mov     w0, #0
    mov     w1, #7
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #256
    bl      q4_mm
    mov     x0, #3
    bl      emit_stub

    /* tag 4: nonzero expert on non-MoE -> no call */
    mov     w0, #0
    mov     w1, #13
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #7
    bl      q4_mm
    mov     x0, #4
    bl      emit_stub

    /* tag 5: invalid slot -> no call */
    mov     w0, #0
    mov     w1, #21
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    bl      q4_mm
    mov     x0, #5
    bl      emit_stub

    /* tag 6: PLE embedding slot layer 40 slot 5 */
    mov     w0, #40
    mov     w1, #5
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    bl      q4_mm
    mov     x0, #6
    bl      emit_stub

    /* tag 7: max expert 255 on MoE */
    mov     w0, #0
    mov     w1, #7
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #255
    bl      q4_mm
    mov     x0, #7
    bl      emit_stub

    /* ABI callee-saved register preservation */
    mov     w0, #0
    mov     w1, #0
    CLR_REGS
    bl      q4_tensor
    CHK_REGS .Lmm_badabi
    cbz     x0, .Lmm_badabi

    mov     w0, #0
    mov     w1, #13
    adrp    x2, dummy_in
    add     x2, x2, :lo12:dummy_in
    adrp    x3, dummy_out
    add     x3, x3, :lo12:dummy_out
    mov     w4, #0
    CLR_REGS
    bl      q4_mm
    CHK_REGS .Lmm_badabi

    adrp    x9, save_argv
    add     x9, x9, :lo12:save_argv
    ldr     x0, [x9, #0]
    ldr     x1, [x9, #8]
    CLR_REGS
    bl      q4_load
    CHK_REGS .Lmm_badabi
    cbnz    w0, .Lmm_badabi

    mov     x0, #1
    adrp    x1, str_ok
    add     x1, x1, :lo12:str_ok
    bl      write_cstr
    mov     w0, #0
    b       .Lexit
.Lmm_load:
    mov     w0, #31
    b       .Lexit
.Lmm_badabi:
    mov     w0, #32
    b       .Lexit

.Lexit:
    mov     x8, #93
    svc     #0

    .section .rodata
str_space:
    .asciz " "
str_nl:
    .asciz "\n"
str_ok:
    .asciz "MMOK\n"

    .bss
    .balign 8
save_argv:
    .space 40
stub_count:
    .space 8
stub_raw:
    .space 8
stub_in:
    .space 8
stub_cols:
    .space 4
stub_type:
    .space 4
stub_dst:
    .space 8
stub_rows:
    .space 4
tmp_vals:
    .space 32
tmp_desc:
    .space 56
tmp_stub:
    .space 80
dummy_in:
    .space 64
dummy_out:
    .space 64
'''

TYPE_INFO = {
    0: (1, 4), 8: (32, 34), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56),
    30: (1, 2),
}

SLOT_SUFFIX = {
    0: "hc_attn_norm.weight", 1: "hc_attn_down_inject.weight",
    2: "hc_attn_up.weight", 3: "hc_ffn_norm.weight",
    4: "hc_ffn_down_inject.weight", 5: "hc_ffn_up.weight",
    6: "ffn_gate_inp.weight", 7: "ffn_gate_exps.weight",
    8: "ffn_up_exps.weight", 9: "ffn_down_exps.weight",
    10: "ffn_gate_inp_shexp.weight", 11: "ffn_gate_shexp.weight",
    12: "ffn_up_shexp.weight", 13: "ffn_down_shexp.weight",
    14: "attn_qkv_gate.weight", 15: "ssm_beta_alpha.weight",
    16: "ssm_a", 17: "ssm_dt.bias", 18: "ssm_conv1d.weight",
    19: "ssm_norm.weight", 20: "ssm_out.weight",
    21: "attn_q.weight", 22: "attn_k.weight", 23: "attn_v.weight",
    24: "attn_q_norm.weight", 25: "attn_k_norm.weight",
    26: "attn_output.weight", 27: "ple_key.weight",
    28: "ple_value.weight", 29: "ple_norm_key.weight",
    30: "ple_norm_query.weight", 31: "ple_norm_conv.weight",
    32: "ple_conv1d.weight",
}


def load_layout_module():
    spec = importlib.util.spec_from_file_location("q4_layout", str(LAYOUT_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def descriptor_expected(info, name, flags):
    dims, typ, off = info["tensors"][name]
    blk, bb = TYPE_INFO[typ]
    cols = dims[0]
    row_bytes = cols // blk * bb
    if len(dims) == 1:
        rows, stride = 1, 0
    elif len(dims) == 2:
        rows, stride = dims[1], 0
    else:
        rows, stride = dims[1], dims[1] * row_bytes
    return {
        "off": info["data_off"] + off,
        "type": typ, "cols": cols, "rows": rows,
        "stride": stride, "flags": flags,
    }


def expected_descriptors(layout_mod, main_info, ple_info):
    out = {}
    for l in range(40):
        for s in range(33):
            name = "blk.%d.%s" % (l, SLOT_SUFFIX[s])
            if name in main_info["tensors"]:
                out[(l, s)] = descriptor_expected(main_info, name, 0)
    names = ["token_embd.weight", "output.weight", "output_hc_norm.weight",
             "output_hc_down.weight", "output_hc_up.weight"]
    for s, name in enumerate(names):
        out[(40, s)] = descriptor_expected(main_info, name, 0)
    out[(40, 5)] = descriptor_expected(ple_info, "per_layer_token_embd.weight", 1)
    return out


def run(cmd, timeout=120):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, timeout=timeout)


def build_harness(tmp, main_path, ple_path):
    layout_inc = tmp / "layout.inc"
    res = run([sys.executable, "-B", str(LAYOUT_PY), str(main_path), str(ple_path)])
    assert res.returncode == 0, res.stderr
    layout_inc.write_text(res.stdout)
    (tmp / "harness.S").write_text(HARNESS_S)
    for src, obj in ((LOADER_S, "loader.o"), (SYSCALLS_S, "syscalls.o"),
                     (tmp / "harness.S", "harness.o")):
        r = run(["as", "--fatal-warnings", "-I", str(tmp), "-I", str(UPSTREAM_INC),
                 "-o", str(tmp / obj), str(src)])
        assert r.returncode == 0, r.stderr
    prog = tmp / "test_loader"
    r = run(["ld", "-static", "-z", "noexecstack", "-o", str(prog),
             str(tmp / "loader.o"), str(tmp / "syscalls.o"), str(tmp / "harness.o")])
    assert r.returncode == 0, r.stderr
    return prog


def read_header(path, n):
    with open(path, "rb") as f:
        return f.read(n)


def make_sparse_copy(src_info, src_path, dst_path, mutate=None):
    header = read_header(src_path, src_info["header_end"])
    if mutate is not None:
        header = bytearray(header)
        mutate(header)
        header = bytes(header)
    with open(dst_path, "wb") as f:
        f.truncate(src_info.get("file_size", src_info["size"]))
        f.seek(0)
        f.write(header)


def flip_byte(header, idx):
    header[idx] ^= 0x40


def find_key_value_offset(header, key):
    needle = struct.pack("<Q", len(key)) + key.encode()
    idx = header.find(needle)
    assert idx >= 0 and header.find(needle, idx + 1) < 0
    return idx + 8 + len(key) + 4


def find_tensor_field(header, name):
    needle = name.encode()
    idx = header.find(needle)
    assert idx >= 0
    end = idx + len(needle)
    nd = struct.unpack_from("<I", header, end)[0]
    return end + 4 + 8 * nd  # type field offset


def main():
    if len(sys.argv) != 3:
        sys.stderr.write("usage: test_loader.py MAIN.gguf PLE.gguf\n")
        return 2
    main_path = Path(sys.argv[1]).resolve()
    ple_path = Path(sys.argv[2]).resolve()
    layout_mod = load_layout_module()
    main_info = layout_mod.parse_gguf(str(main_path))
    ple_info = layout_mod.parse_gguf(str(ple_path))
    main_info["file_size"] = main_info["size"]
    ple_info["file_size"] = ple_info["size"]

    with tempfile.TemporaryDirectory(prefix="q4loader-") as td:
        tmp = Path(td)
        prog = build_harness(tmp, main_path, ple_path)
        exp = expected_descriptors(layout_mod, main_info, ple_info)

        # 1. Valid load + descriptors.
        r = run([str(prog), str(main_path), str(ple_path), "dump"])
        assert r.returncode == 0, (r.returncode, r.stderr)
        lines = [ln.split() for ln in r.stdout.strip().splitlines()]
        got = {}
        for ln in lines:
            assert len(ln) == 7, ln
            vals = [int(x) for x in ln]
            got[(vals[0], vals[1])] = vals[2:]
        assert set(got.keys()) == set(exp.keys()), (len(got), len(exp))
        main_base = None
        for key, d in exp.items():
            typ, cols, rows, stride, ptr = got[key]
            assert (typ, cols, rows, stride) == (d["type"], d["cols"], d["rows"], d["stride"]), (key, got[key], d)
            if d["flags"] == 0:
                base = ptr - d["off"]
                assert base > 0 and base % 4096 == 0, (key, base)
                if main_base is None:
                    main_base = base
                assert base == main_base, (key, base, main_base)
            else:
                assert (ptr - d["off"]) % 4096 == 0, (key, ptr)
        print("valid descriptors: %d matched" % len(got))

        # 2. q4_mm wrapper + stub + ABI register preservation.
        r = run([str(prog), str(main_path), str(ple_path), "mm"])
        assert r.returncode == 0, (r.returncode, r.stderr, r.stdout[-500:])
        assert "MMOK" in r.stdout.splitlines(), r.stdout[-500:]
        desc = {}
        stubs = {}
        for ln in r.stdout.splitlines():
            if ln == "MMOK":
                continue
            vals = [int(x) for x in ln.split()]
            if len(vals) == 7:
                desc[(vals[0], vals[1])] = vals[2:]
            elif len(vals) == 10:
                stubs[vals[0]] = vals[1:]
            else:
                raise AssertionError("unexpected harness line %r" % ln)
        for key in ((0, 21), (0, 27), (1, 21), (3, 14), (40, 6), (41, 0), (0, 33)):
            assert desc[key] == [0, 0, 0, 0, 0], (key, desc[key])
        d07 = desc[(0, 7)]
        d013 = desc[(0, 13)]
        d405 = desc[(40, 5)]
        t07 = d07[0:4]
        t013 = d013[0:4]
        t405 = d405[0:4]
        # tag -> (expected count, expected raw, expected fields)
        expect_stub = {
            1: (1, d07[4] + 5 * d07[3], t07),
            2: (2, d013[4], t013),
            3: (2, d013[4], t013),
            4: (2, d013[4], t013),
            5: (2, d013[4], t013),
            6: (3, d405[4], t405),
            7: (4, d07[4] + 255 * d07[3], t07),
        }
        for tag, (cnt, raw, fields) in expect_stub.items():
            s = stubs[tag]
            st_count, st_raw, st_in, st_cols, st_type, st_dst, st_rows, din, dout = s
            assert st_count == cnt, (tag, st_count, cnt)
            assert st_in == din and st_dst == dout, (tag, s)
            assert (st_cols, st_type, st_rows) == (fields[1], fields[0], fields[2]), (tag, s, fields)
            assert st_raw == raw, (tag, st_raw, raw)
        print("q4_mm wrapper + ABI register preservation: ok")

        # 3. Swapped, missing, truncated and malformed inputs at runtime.
        truncated_main = tmp / "trunc_main.gguf"
        with open(truncated_main, "wb") as f:
            f.truncate(main_info["file_size"] - 4096)
        truncated_ple = tmp / "trunc_ple.gguf"
        with open(truncated_ple, "wb") as f:
            f.truncate(ple_info["file_size"] - 4096)

        bad_magic = tmp / "bad_magic.gguf"
        make_sparse_copy(main_info, main_path, bad_magic,
                         lambda h: h.__setitem__(slice(0, 4), b"XXXX"))
        bad_ver = tmp / "bad_ver.gguf"
        make_sparse_copy(main_info, main_path, bad_ver,
                         lambda h: h.__setitem__(slice(4, 8), struct.pack("<I", 2)))

        bad_hash_main = tmp / "bad_hash_main.gguf"
        make_sparse_copy(main_info, main_path, bad_hash_main,
                         lambda h: flip_byte(h, 64))

        bad_split_main = tmp / "bad_split_main.gguf"
        split_off = find_key_value_offset(read_header(main_path, main_info["header_end"]), "split.no")
        make_sparse_copy(main_info, main_path, bad_split_main,
                         lambda h: h.__setitem__(slice(split_off, split_off + 2), struct.pack("<H", 1)))

        bad_type_main = tmp / "bad_type_main.gguf"
        hdr_main = read_header(main_path, main_info["header_end"])
        type_off = find_tensor_field(hdr_main, "blk.0.hc_attn_norm.weight")
        make_sparse_copy(main_info, main_path, bad_type_main,
                         lambda h: h.__setitem__(slice(type_off, type_off + 4), struct.pack("<I", 30)))

        bad_ple_hash = tmp / "bad_ple_hash.gguf"
        make_sparse_copy(ple_info, ple_path, bad_ple_hash,
                         lambda h: flip_byte(h, 44))

        cases = [
            ("swapped", str(ple_path), str(main_path)),
            ("missing main", str(tmp / "nope.gguf"), str(ple_path)),
            ("missing ple", str(main_path), str(tmp / "nope.gguf")),
            ("truncated main", str(truncated_main), str(ple_path)),
            ("truncated ple", str(main_path), str(truncated_ple)),
            ("bad magic", str(bad_magic), str(ple_path)),
            ("bad version", str(bad_ver), str(ple_path)),
            ("bad main metadata hash", str(bad_hash_main), str(ple_path)),
            ("bad split metadata", str(bad_split_main), str(ple_path)),
            ("bad tensor type", str(bad_type_main), str(ple_path)),
            ("bad ple metadata hash", str(main_path), str(bad_ple_hash)),
        ]
        for name, m, p in cases:
            r = run([str(prog), m, p, "fail"])
            assert r.returncode == 0, (name, r.returncode, r.stderr)
        print("runtime rejection + fail-closed: %d cases ok" % len(cases))

        # 4. Failed reload clears prior state, then valid reload succeeds.
        r = run([str(prog), str(main_path), str(ple_path), "reload",
                 str(bad_hash_main), str(ple_path)])
        assert r.returncode == 0, (r.returncode, r.stderr)
        print("failed reload fail-closed + valid reload: ok")

        # 5. layout.py validation rejects malformed/truncated/swapped inputs.
        bad_dims = tmp / "bad_dims.gguf"
        dims_off = type_off - 8  # at least one dimension before type
        make_sparse_copy(main_info, main_path, bad_dims,
                         lambda h: h.__setitem__(slice(dims_off, dims_off + 8),
                                                 struct.pack("<Q", 8191)))
        bad_bounds = tmp / "bad_bounds.gguf"
        make_sparse_copy(main_info, main_path, bad_bounds,
                         lambda h: h.__setitem__(slice(type_off + 4, type_off + 12),
                                                 struct.pack("<Q", main_info["size"])))
        bad_identity = tmp / "bad_identity.gguf"
        name_off = hdr_main.find(b"Qwen4 35B A3B GSQ-RCO")
        assert name_off > 0
        make_sparse_copy(main_info, main_path, bad_identity,
                         lambda h: flip_byte(h, name_off))
        layout_bad = [
            ("swapped", str(ple_path), str(main_path)),
            ("truncated", str(truncated_main), str(ple_path)),
            ("bad magic", str(bad_magic), str(ple_path)),
            ("bad hash", str(bad_hash_main), str(ple_path)),
            ("bad split", str(bad_split_main), str(ple_path)),
            ("bad type", str(bad_type_main), str(ple_path)),
            ("bad dims", str(bad_dims), str(ple_path)),
            ("bad bounds", str(bad_bounds), str(ple_path)),
            ("bad identity", str(bad_identity), str(ple_path)),
            ("bad ple", str(main_path), str(bad_ple_hash)),
        ]
        for name, m, p in layout_bad:
            r = run([sys.executable, "-B", str(LAYOUT_PY), m, p])
            assert r.returncode != 0 and not r.stdout, (name, r.returncode)
        print("layout.py rejection: %d cases ok" % len(layout_bad))

    print("ALL LOADER TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
