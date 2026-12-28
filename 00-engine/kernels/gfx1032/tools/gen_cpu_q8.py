#!/usr/bin/env python3
"""gen_cpu_q8.py - write cpu_q8_kernels.inc: the int8 (Q8_K-style activation) row
kernels of cm_batch (cpu_moe.asm), variants for token counts 1..4 and 8.

iq4_row{n}q(rsi = IQ4_XS row of 2048, r9 -> n int8 x pointers, then their n f32
  per-256 scale pointers) -> xmm0..xmm{n-1} = row . x_j
q4k_row{n}q(rsi = Q4_K row of 512, r9 -> n int8 h pointers, their n f32 per-256
  scale pointers, their n int16 per-32 sum pointers) -> xmm0..xmm{n-1} = row . h_j
Variants 1..4 keep rbx, rbp, r12..r15 and jump to cb_red4 (ymm6..9 -> xmm0..3).
Variants 8 (iq4_row8q, q4k_row8q) keep rbx, rbp, r12..r15 and reduce into xmm0..7.
"""
T = ["rdi", "rdx", "rcx", "rax"]
D = ["r12", "r13", "r14", "r15"]
o = []
a = o.append


def prologue(frame):
    a("    push    rbx\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    a(f"    sub     rsp, {frame}")
    for i in range(4):
        a(f"    mov     {T[i]}, [r9 + {8 * i}]")
        a(f"    mov     {D[i]}, [r9 + {32 + 8 * i}]")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")


def epilogue(frame, nt, rowb):
    a(f"    add     rsi, {rowb}")
    for i in range(nt):
        a(f"    add     {T[i]}, 256\n    add     {D[i]}, 4")
    a("    dec     r8d\n    jnz     .blk")
    a(f"    add     rsp, {frame}")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbx")
    a("    jmp     cb_red4\n")


def iq4(nt):
    a(f"iq4_row{nt}q:")
    prologue(48)
    a("    vbroadcasti128 ymm13, [iq4_lut]\n    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 8\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    a("    movzx   r9d, word [rsi + 2]\n    mov     r10d, [rsi + 4]")
    for ib in range(8):
        a(f"""    mov     r11d, r10d
    shr     r11d, {4 * ib}
    and     r11d, 15
    mov     ebx, r9d
    shr     ebx, {2 * ib}
    and     ebx, 3
    shl     ebx, 4
    or      r11d, ebx
    sub     r11d, 32
    mov     [rsp + {4 * ib}], r11d""")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for ib in range(8):
        a(f"""    vmovdqu xmm0, [rsi + {8 + 16 * ib}]
    vpsrlw  xmm1, xmm0, 4
    vinserti128 ymm0, ymm0, xmm1, 1
    vpand   ymm0, ymm0, ymm12
    vpshufb ymm10, ymm13, ymm0
    vpabsb  ymm11, ymm10
    vpbroadcastw ymm14, [rsp + {4 * ib}]""")
        for t in range(nt):
            a(f"""    vmovdqu ymm0, [{T[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0""")
    a("    movzx   r10d, word [rsi]\n    vmovd   xmm0, r10d\n    vcvtph2ps xmm0, xmm0")
    for t in range(nt):
        a(f"""    vmulss  xmm1, xmm0, [{D[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    epilogue(48, nt, 136)


def q4k(nt):
    a(f"q4k_row{nt}q:")
    prologue(88)
    a("    vmovdqu ymm0, [r9 + 64]\n    vmovdqu [rsp + 48], ymm0")
    a("    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 2\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    for j in range(8):
        if j < 4:
            a(f"""    movzx   r10d, byte [rsi + {4 + j}]
    and     r10d, 63
    movzx   r11d, byte [rsi + {8 + j}]
    and     r11d, 63""")
        else:
            a(f"""    movzx   r10d, byte [rsi + {8 + j}]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   ebx, byte [rsi + {j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r10d, ebx
    movzx   ebx, byte [rsi + {4 + j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r11d, ebx""")
        a(f"    mov     [rsp + {4 * j}], r10d\n    mov     [rsp + {32 + 2 * j}], r11w")
    for t in range(nt):
        a(f"    vpxor   ymm{2 + t}, ymm{2 + t}, ymm{2 + t}")
    for k in range(4):
        a(f"""    vmovdqu ymm0, [rsi + {16 + 32 * k}]
    vpand   ymm10, ymm0, ymm12
    vpsrlw  ymm11, ymm0, 4
    vpand   ymm11, ymm11, ymm12
    vpbroadcastw ymm14, [rsp + {8 * k}]
    vpbroadcastw ymm15, [rsp + {8 * k + 4}]""")
        for t in range(nt):
            a(f"""    vpmaddubsw ymm0, ymm10, [{T[t]} + {64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T[t]} + {64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
    a("""    movzx   r10d, word [rsi]
    vmovd   xmm10, r10d
    vcvtph2ps xmm10, xmm10
    movzx   r10d, word [rsi + 2]
    vmovd   xmm11, r10d
    vcvtph2ps xmm11, xmm11
    vmovdqu xmm14, [rsp + 32]""")
    for t in range(nt):
        a(f"""    mov     r10, [rsp + {48 + 8 * t}]
    vpmaddwd xmm0, xmm14, [r10]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [{D[t]}]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm{6 + t}, ymm0, ymm15
    vmulss  xmm1, xmm10, [{D[t]}]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1
    add     qword [rsp + {48 + 8 * t}], 16""")
    epilogue(88, nt, 144)


def iq4_8():
    # iq4_row8q(rsi = IQ4_XS row of 2048, r9 -> 8 xq ptrs [+0..63], 8 xd ptrs [+64..127])
    # -> xmm0..xmm7 = row . x_j (for 8 tokens in ONE pass over weights!)
    a("iq4_row8q:")
    a("    push    rbx\n    push    rbp\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    # frame = 400 bytes:
    #   +0..31:   8 scales (dwords)
    #   +32..159: acc_f[4..7] (4 x 32B)
    #   +160..287: acc_i[4..7] (4 x 32B)
    #   +288..351: xq[4..7] (4 x 8B) + xd[4..7] (4 x 8B)
    #   +352..383: xd[0..3] (4 x 8B)
    a("    sub     rsp, 400")
    for i in range(4):
        a(f"    mov     {T[i]}, [r9 + {8 * i}]")
        a(f"    mov     {D[i]}, [r9 + {64 + 8 * i}]")
        a(f"    mov     [rsp + {352 + 8 * i}], {D[i]}")
    for i in range(4):
        a(f"    mov     rbp, [r9 + {32 + 8 * i}]")
        a(f"    mov     [rsp + {288 + 8 * i}], rbp")
        a(f"    mov     rbp, [r9 + {96 + 8 * i}]")
        a(f"    mov     [rsp + {320 + 8 * i}], rbp")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")
        a(f"    vmovups [rsp + {32 + 32 * i}], ymm6")
    a("    vbroadcasti128 ymm13, [iq4_lut]\n    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 8\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    a("    movzx   r9d, word [rsi + 2]\n    mov     r10d, [rsi + 4]")
    for ib in range(8):
        a(f"""    mov     r11d, r10d
    shr     r11d, {4 * ib}
    and     r11d, 15
    mov     ebx, r9d
    shr     ebx, {2 * ib}
    and     ebx, 3
    shl     ebx, 4
    or      r11d, ebx
    sub     r11d, 32
    mov     [rsp + {4 * ib}], r11d""")
    a("    vpxor   ymm2, ymm2, ymm2\n    vpxor   ymm3, ymm3, ymm3\n    vpxor   ymm4, ymm4, ymm4\n    vpxor   ymm5, ymm5, ymm5")
    for i in range(4):
        a(f"    vmovdqu [rsp + {160 + 32 * i}], ymm2")
    # Load xq[4..7] into r12..r15 during the ib loop (xd[0..3] are saved in [rsp+352..383]!)
    for i in range(4):
        a(f"    mov     {D[i]}, [rsp + {288 + 8 * i}]")
    for ib in range(8):
        a(f"""    vmovdqu xmm0, [rsi + {8 + 16 * ib}]
    vpsrlw  xmm1, xmm0, 4
    vinserti128 ymm0, ymm0, xmm1, 1
    vpand   ymm0, ymm0, ymm12
    vpshufb ymm10, ymm13, ymm0
    vpabsb  ymm11, ymm10
    vpbroadcastw ymm14, [rsp + {4 * ib}]""")
        for t in range(4):
            a(f"""    vmovdqu ymm0, [{T[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0""")
        for t in range(4):
            a(f"""    vmovdqu ymm0, [{D[t]} + {32 * ib}]
    vpsignb ymm0, ymm0, ymm10
    vpmaddubsw ymm0, ymm11, ymm0
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm0, ymm0, [rsp + {160 + 32 * t}]
    vmovdqu [rsp + {160 + 32 * t}], ymm0""")
    a("    movzx   r10d, word [rsi]\n    vmovd   xmm0, r10d\n    vcvtph2ps xmm0, xmm0")
    for t in range(4):
        a(f"""    mov     rbp, [rsp + {352 + 8 * t}]
    vmulss  xmm1, xmm0, [rbp]
    add     rbp, 4
    mov     [rsp + {352 + 8 * t}], rbp
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1""")
    for t in range(4):
        a(f"""    mov     rbp, [rsp + {320 + 8 * t}]
    vmulss  xmm1, xmm0, [rbp]
    add     rbp, 4
    mov     [rsp + {320 + 8 * t}], rbp
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm2, [rsp + {160 + 32 * t}]
    vmovups ymm3, [rsp + {32 + 32 * t}]
    vfmadd231ps ymm3, ymm2, ymm1
    vmovups [rsp + {32 + 32 * t}], ymm3""")
    a("    add     rsi, 136")
    for i in range(4):
        a(f"    add     {T[i]}, 256")
        a(f"    add     qword [rsp + {288 + 8 * i}], 256")
    a("    dec     r8d\n    jnz     .blk")
    # Horizontal reduce ymm6..ymm9 -> xmm0..xmm3, and [rsp+32..159] -> xmm4..xmm7
    for i in range(4):
        a(f"    vextractf128 xmm10, ymm{6 + i}, 1\n    vaddps  xmm{i}, xmm{6 + i}, xmm10\n    vhaddps xmm{i}, xmm{i}, xmm{i}\n    vhaddps xmm{i}, xmm{i}, xmm{i}")
    for i in range(4):
        a(f"    vmovups ymm11, [rsp + {32 + 32 * i}]\n    vextractf128 xmm10, ymm11, 1\n    vaddps  xmm{4 + i}, xmm11, xmm10\n    vhaddps xmm{4 + i}, xmm{4 + i}, xmm{4 + i}\n    vhaddps xmm{4 + i}, xmm{4 + i}, xmm{4 + i}")
    a("    add     rsp, 400")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbp\n    pop     rbx\n    ret\n")


def q4k_8():
    # q4k_row8q(rsi = Q4_K row of 512, r9 -> 8 hq [+0..63], 8 hd [+64..127], 8 hbs [+128..191])
    # -> xmm0..xmm7 = row . h_j (for 8 tokens in ONE pass over weights!)
    a("q4k_row8q:")
    a("    push    rbx\n    push    rbp\n    push    r12\n    push    r13\n    push    r14\n    push    r15")
    # frame = 480 bytes:
    #   +0..31:    sc[0..7] (dwords)
    #   +32..47:   m[0..7] (words)
    #   +48..175:  acc_f[4..7] (4 x 32B)
    #   +176..303: acc_i[4..7] (4 x 32B)
    #   +304..335: hq[4..7] (4 x 8B)
    #   +336..399: hd[0..7] (8 x 8B)
    #   +400..463: hbs[0..7] (8 x 8B)
    a("    sub     rsp, 480")
    for i in range(4):
        a(f"    mov     {T[i]}, [r9 + {8 * i}]")
    for i in range(4):
        a(f"    mov     rbp, [r9 + {32 + 8 * i}]\n    mov     [rsp + {304 + 8 * i}], rbp")
    for i in range(8):
        a(f"    mov     rbp, [r9 + {64 + 8 * i}]\n    mov     [rsp + {336 + 8 * i}], rbp")
        a(f"    mov     rbp, [r9 + {128 + 8 * i}]\n    mov     [rsp + {400 + 8 * i}], rbp")
    for i in range(4):
        a(f"    vxorps  ymm{6 + i}, ymm{6 + i}, ymm{6 + i}")
        a(f"    vmovups [rsp + {48 + 32 * i}], ymm6")
    a("    vmovdqa ymm12, [nib_mask32]\n    mov     r8d, 2\n.blk:")
    a("    prefetcht0 [rsi + PF_DIST]\n    prefetcht0 [rsi + PF_DIST + 64]\n    prefetcht0 [rsi + PF_DIST + 128]")
    for j in range(8):
        if j < 4:
            a(f"""    movzx   r10d, byte [rsi + {4 + j}]
    and     r10d, 63
    movzx   r11d, byte [rsi + {8 + j}]
    and     r11d, 63""")
        else:
            a(f"""    movzx   r10d, byte [rsi + {8 + j}]
    mov     r11d, r10d
    and     r10d, 15
    shr     r11d, 4
    movzx   ebx, byte [rsi + {j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r10d, ebx
    movzx   ebx, byte [rsi + {4 + j}]
    shr     ebx, 6
    shl     ebx, 4
    or      r11d, ebx""")
        a(f"    mov     [rsp + {4 * j}], r10d\n    mov     [rsp + {32 + 2 * j}], r11w")
    a("    vpxor   ymm2, ymm2, ymm2\n    vpxor   ymm3, ymm3, ymm3\n    vpxor   ymm4, ymm4, ymm4\n    vpxor   ymm5, ymm5, ymm5")
    for i in range(4):
        a(f"    vmovdqu [rsp + {176 + 32 * i}], ymm2")
    for i in range(4):
        a(f"    mov     {D[i]}, [rsp + {304 + 8 * i}]")
    for k in range(4):
        a(f"""    vmovdqu ymm0, [rsi + {16 + 32 * k}]
    vpand   ymm10, ymm0, ymm12
    vpsrlw  ymm11, ymm0, 4
    vpand   ymm11, ymm11, ymm12
    vpbroadcastw ymm14, [rsp + {8 * k}]
    vpbroadcastw ymm15, [rsp + {8 * k + 4}]""")
        for t in range(4):
            a(f"""    vpmaddubsw ymm0, ymm10, [{T[t]} + {64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm0
    vpmaddubsw ymm1, ymm11, [{T[t]} + {64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm{2 + t}, ymm{2 + t}, ymm1""")
        for t in range(4):
            a(f"""    vpmaddubsw ymm0, ymm10, [{D[t]} + {64 * k}]
    vpmaddwd ymm0, ymm0, ymm14
    vpmaddubsw ymm1, ymm11, [{D[t]} + {64 * k + 32}]
    vpmaddwd ymm1, ymm1, ymm15
    vpaddd  ymm0, ymm0, ymm1
    vpaddd  ymm0, ymm0, [rsp + {176 + 32 * t}]
    vmovdqu [rsp + {176 + 32 * t}], ymm0""")
    a("""    movzx   r10d, word [rsi]
    vmovd   xmm10, r10d
    vcvtph2ps xmm10, xmm10
    movzx   r10d, word [rsi + 2]
    vmovd   xmm11, r10d
    vcvtph2ps xmm11, xmm11
    vmovdqu xmm14, [rsp + 32]""")
    for t in range(4):
        a(f"""    mov     r10, [rsp + {400 + 8 * t}]
    mov     rbp, [rsp + {336 + 8 * t}]
    vpmaddwd xmm0, xmm14, [r10]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [rbp]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm{6 + t}, ymm0, ymm15
    vmulss  xmm1, xmm10, [rbp]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm{2 + t}, ymm{2 + t}
    vfmadd231ps ymm{6 + t}, ymm{2 + t}, ymm1
    add     qword [rsp + {400 + 8 * t}], 16
    add     qword [rsp + {336 + 8 * t}], 4""")
    for t in range(4):
        a(f"""    mov     r10, [rsp + {432 + 8 * t}]
    mov     rbp, [rsp + {368 + 8 * t}]
    vmovups ymm3, [rsp + {48 + 32 * t}]
    vpmaddwd xmm0, xmm14, [r10]
    vcvtdq2ps ymm0, ymm0
    vmulss  xmm15, xmm11, [rbp]
    vbroadcastss ymm15, xmm15
    vfnmadd231ps ymm3, ymm0, ymm15
    vmulss  xmm1, xmm10, [rbp]
    vbroadcastss ymm1, xmm1
    vcvtdq2ps ymm2, [rsp + {176 + 32 * t}]
    vfmadd231ps ymm3, ymm2, ymm1
    vmovups [rsp + {48 + 32 * t}], ymm3
    add     qword [rsp + {432 + 8 * t}], 16
    add     qword [rsp + {368 + 8 * t}], 4""")
    a("    add     rsi, 144")
    for i in range(4):
        a(f"    add     {T[i]}, 256")
        a(f"    add     qword [rsp + {304 + 8 * i}], 256")
    a("    dec     r8d\n    jnz     .blk")
    for i in range(4):
        a(f"    vextractf128 xmm10, ymm{6 + i}, 1\n    vaddps  xmm{i}, xmm{6 + i}, xmm10\n    vhaddps xmm{i}, xmm{i}, xmm{i}\n    vhaddps xmm{i}, xmm{i}, xmm{i}")
    for i in range(4):
        a(f"    vmovups ymm11, [rsp + {48 + 32 * i}]\n    vextractf128 xmm10, ymm11, 1\n    vaddps  xmm{4 + i}, xmm11, xmm10\n    vhaddps xmm{4 + i}, xmm{4 + i}, xmm{4 + i}\n    vhaddps xmm{4 + i}, xmm{4 + i}, xmm{4 + i}")
    a("    add     rsp, 480")
    a("    pop     r15\n    pop     r14\n    pop     r13\n    pop     r12\n    pop     rbp\n    pop     rbx\n    ret\n")


a("; generated by tools/gen_cpu_q8.py")
for line in __doc__.strip().splitlines()[2:]:
    a("; " + line if line else ";")
for n in (1, 2, 3, 4):
    iq4(n)
    q4k(n)
iq4_8()
q4k_8()
a("section .rodata\nalign 8")
a("iq4_tab:    dq " + ", ".join(f"iq4_row{n}q" for n in (1, 2, 3, 4)))
a("q4k_tab:    dq " + ", ".join(f"q4k_row{n}q" for n in (1, 2, 3, 4)))
a("section .text")
print("\n".join(o))
