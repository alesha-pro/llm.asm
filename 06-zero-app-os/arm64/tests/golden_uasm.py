#!/usr/bin/env python3
"""golden_uasm.py — generate uasm_golden.h for the native uasm test harness.

Each test: uasm source (x86-flavored micro-asm, the language uasm.S assembles)
-> expected A64 word list, computed with the gas-verified encoders from
uasm_enc_ref.py.  The C harness (uasm_test.c) assembles the same sources with
uasm.S and compares byte-for-byte.

Run:  python3 tests/golden_uasm.py   ->  writes tests/uasm_golden.h
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uasm_enc_ref import (
    SF, shifted, mov_reg, mov_zero, movn, mvn, neg, tst, cmp_reg,
    movz, movk, mov_imm, addsub_imm, ldr_u, str_u, ldur, stur,
    ldr_reg, str_reg, mem_ld_st, madd, msub, udiv_sdiv, div_seq,
    ubfm, sbfm, lsl_imm, lsr_imm, asr_imm, sxtw, sxtx, var_shift,
    b, bl, bcond, svc, stp_pre, ldp_post, RET, NOP, WFE, UDF, COND,
)

# register numbers (identity mapping x86 enc -> A64)
RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
R12, R13, R14, R15 = 12, 13, 14, 15

# Convention-X call/ret (uasm.S .enc_call/.enc_ret): x86 semantics — each
# call pushes ITS return address (adr x30,#12 ; stp x30,xzr,[sp,#-16]! ; b),
# each ret pops it (ldr x30,[sp],#16 ; ret).  Plain bl/ret clobbers the
# caller's x30 for non-leaf callers.
ENCALL_ADR = 0x1000007E    # adr  x30, #12
ENCALL_STP = 0xA9BF7FFE    # stp  x30, xzr, [sp, #-16]!
ENCRET_POP = 0xF84107FE    # ldr  x30, [sp], #16


class Asm:
    """Mirrors uasm.S emission: fixed 4-byte words, forward-label fixups,
    reserved `exit` epilogue, trailing UDF guard."""

    def __init__(self):
        self.words = []
        self.labels = {}
        self.fixups = []          # (word_index, kind, cond, label)

    def emit(self, *ws):
        for w in ws:
            self.words.append(w & 0xFFFFFFFF)

    def label(self, name):
        self.labels[name] = len(self.words)

    def branch(self, kind, cond, label):
        if kind == "bl":
            # Convention-X call: adr x30,#12 ; stp x30,xzr,[sp,#-16]! ; b lbl
            # (push the return address, then branch — matches uasm.S .enc_call)
            self.emit(ENCALL_ADR, ENCALL_STP)
            idx = len(self.words)
            self.words.append(0)                      # b lbl placeholder
            if label in self.labels:
                self.patch(idx, "b", None, label)
            else:
                self.fixups.append((idx, "b", None, label))
            return
        idx = len(self.words)
        self.words.append(0)
        if label in self.labels:                      # backward: direct
            self.patch(idx, kind, cond, label)
        else:
            self.fixups.append((idx, kind, cond, label))

    def patch(self, idx, kind, cond, label):
        off = self.labels[label] - idx          # word offsets
        if kind == "b":
            self.words[idx] = 0x14000000 | (off & 0x03FFFFFF)
        elif kind == "bl":
            self.words[idx] = 0x94000000 | (off & 0x03FFFFFF)
        else:
            self.words[idx] = 0x54000000 | ((off & 0x7FFFF) << 5) | (COND[cond] & 0xF)

    def finalize(self):
        # reserved `exit` label -> appended svc 0 epilogue
        for idx, kind, cond, label in self.fixups:
            if label == "exit" and label not in self.labels:
                self.labels[label] = len(self.words)
                self.words.append(svc(0))
        for idx, kind, cond, label in self.fixups:
            assert label in self.labels, f"undefined label {label}"
            self.patch(idx, kind, cond, label)
        self.words.append(UDF)                        # success guard
        return self.words


TESTS = []          # (name, source, expected_words, expect_err, err_line, err_msg)


def T(name, src, fn, err=None, err_line=None, err_msg=None):
    TESTS.append((name, src, fn, err, err_line, err_msg))


# ---------------------------------------------------------------- T1: MOV
def t1():
    a = Asm()
    a.emit(mov_reg(RAX, RBX))                       # mov rax, rbx
    a.emit(*mov_imm(RAX, 5))                        # mov rax, 5
    a.emit(mov_reg(RAX, RCX, w=True))               # mov eax, ecx
    a.emit(*mov_imm(RAX, 0x1234, w=True))           # mov eax, 0x1234
    a.emit(*mem_ld_st(64, RAX, RBP, -8, False))     # mov rax, [rbp-8]
    a.emit(*mem_ld_st(64, RAX, RBP, -8, True))      # mov [rbp-8], rax
    a.emit(*mov_imm(17, 7, w=True))                # mov dword [rbp+4], 7
    a.emit(*mem_ld_st(32, 17, RBP, 4, True))       # (x17; x16 reserved for a
                                                   #  large-disp offset)
    a.emit(*mem_ld_st(32, RAX, RBP, 8, False))      # mov eax, [rbp+8]
    a.emit(*mem_ld_st(32, RAX, RBP, 12, True))      # mov [rbp+12], eax
    a.emit(*mov_imm(RAX, 0))                        # mov rax, 0
    a.emit(*mov_imm(RAX, (1 << 64) - 1))            # mov rax, -1
    return a.finalize()

SRC1 = """\
mov rax, rbx
mov rax, 5
mov eax, ecx
mov eax, 0x1234
mov rax, [rbp-8]
mov [rbp-8], rax
mov dword [rbp+4], 7
mov eax, [rbp+8]
mov [rbp+12], eax
mov rax, 0
mov rax, -1
"""
T("mov_family", SRC1, t1)


# ---------------------------------------------------------------- T2: ALU
def t2():
    a = Asm()
    a.emit(shifted("add", RAX, RAX, RBX))           # add rax, rbx
    a.emit(addsub_imm("add", RAX, RAX, 5))          # add rax, 5
    a.emit(*mov_imm(16, 5000))                      # add rax, 5000
    a.emit(shifted("add", RAX, RAX, 16))
    a.emit(shifted("sub", RAX, RAX, RBX))           # sub rax, rbx
    a.emit(addsub_imm("sub", RAX, RAX, 1))          # sub rax, 1
    a.emit(shifted("eor", RAX, RAX, RAX))           # xor rax, rax
    a.emit(*mov_imm(16, 0xF0))                      # and rax, 0xF0
    a.emit(shifted("and", RAX, RAX, 16))
    a.emit(shifted("orr", RAX, RAX, RCX))           # or rax, rcx
    a.emit(cmp_reg(RAX, RBX))                       # cmp rax, rbx
    a.emit(addsub_imm("subs", 31, RAX, 5))          # cmp rax, 5
    a.emit(tst(RAX, RAX))                           # test rax, rax
    a.emit(*mem_ld_st(64, 16, RBP, -8, False))      # add [rbp-8], rax
    a.emit(shifted("add", 16, 16, RAX))
    a.emit(*mem_ld_st(64, 16, RBP, -8, True))
    a.emit(*mem_ld_st(64, 16, RBP, -8, False))      # add rax, [rbp-8]
    a.emit(shifted("add", RAX, RAX, 16))
    a.emit(*mem_ld_st(32, 16, RBP, 4, False))       # add dword [rbp+4], 9
    a.emit(addsub_imm("add", 16, 16, 9, w=True))
    a.emit(*mem_ld_st(32, 16, RBP, 4, True))
    a.emit(*mem_ld_st(64, 16, RBP, 8, False))       # cmp [rbp+8], rax
    a.emit(shifted("subs", 16, 16, RAX))            # (no store)
    return a.finalize()

SRC2 = """\
add rax, rbx
add rax, 5
add rax, 5000
sub rax, rbx
sub rax, 1
xor rax, rax
and rax, 0xF0
or rax, rcx
cmp rax, rbx
cmp rax, 5
test rax, rax
add [rbp-8], rax
add rax, [rbp-8]
add dword [rbp+4], 9
cmp [rbp+8], rax
"""
T("alu", SRC2, t2)


# ------------------------------------------------------- T3: branches/labels
def t3():
    a = Asm()
    a.emit(shifted("eor", RAX, RAX, RAX, w=True))   # xor eax, eax
    a.branch("b", None, ".fwd")                     # jmp .fwd
    a.emit(NOP)                                     # nop
    a.label(".fwd")
    a.branch("bcond", "eq", ".fwd")                 # je .fwd (backward)
    a.emit(NOP)
    a.branch("bl", None, ".helper")                 # call .helper
    a.branch("b", None, ".done")                    # jmp .done
    a.label(".helper")
    a.emit(ENCRET_POP, RET)                          # ret (pop + ret)
    a.label(".done")
    a.branch("b", None, ".done")                    # jmp .done (backward)
    return a.finalize()

SRC3 = """\
xor eax, eax
jmp .fwd
nop
.fwd:
je .fwd
nop
call .helper
jmp .done
.helper:
ret
.done:
jmp .done
"""
T("branches", SRC3, t3)


# --------------------------------------------- T4: stack/mul/div/shift/misc
def t4():
    a = Asm()
    a.emit(stp_pre(RAX, 31, 31, -16))               # push rax (sp=x31)
    a.emit(ldp_post(RCX, 31, 31, 16))               # pop rcx
    a.emit(stp_pre(RBP, 31, 31, -16))               # push rbp
    a.emit(ldp_post(RBP, 31, 31, 16))               # pop rbp
    a.emit(stp_pre(RAX, 31, 31, -16, w=True))       # push eax
    a.emit(ldp_post(RCX, 31, 31, 16, w=True))       # pop ecx
    a.emit(madd(RAX, RAX, RBX, 31))                 # imul rax, rbx
    a.emit(*mov_imm(16, 5))                         # imul rax, rbx, 5
    a.emit(madd(RAX, RBX, 16, 31))
    a.emit(*div_seq("udiv", RAX, RBX))              # div rbx
    a.emit(*div_seq("sdiv", RAX, RBX))              # idiv rbx
    a.emit(*div_seq("udiv", RAX, RBX, w=True))      # div ebx
    a.emit(lsl_imm(RAX, RAX, 4))                    # shl rax, 4
    a.emit(lsr_imm(RAX, RAX, 3))                    # shr rax, 3
    a.emit(asr_imm(RAX, RAX, 2))                    # sar rax, 2
    a.emit(lsl_imm(RAX, RAX, 4, w=True))            # shl eax, 4
    a.emit(addsub_imm("adds", RCX, RCX, 1))         # inc rcx (x86 inc sets flags)
    a.emit(addsub_imm("subs", RCX, RCX, 1))         # dec rcx (x86 dec sets flags)
    a.emit(mvn(RAX, RAX))                           # not rax
    a.emit(neg(RAX, RAX))                           # neg rax
    a.emit(sxtw(2, RAX))                            # cdq
    a.emit(sxtx(2, RAX))                            # cqo
    return a.finalize()

SRC4 = """\
push rax
pop rcx
push rbp
pop rbp
push eax
pop ecx
imul rax, rbx
imul rax, rbx, 5
div rbx
idiv rbx
div ebx
shl rax, 4
shr rax, 3
sar rax, 2
shl eax, 4
inc rcx
dec rcx
not rax
neg rax
cdq
cqo
"""
T("stack_mul_div_shift", SRC4, t4)


# --------------------------------------------------- T5: lea/movzx/movsxd
def t5():
    a = Asm()
    a.emit(addsub_imm("sub", RAX, RBP, 16))         # lea rax, [rbp-16]
    a.emit(mov_reg(RAX, RBP))                       # lea rax, [rbp]
    a.emit(addsub_imm("add", RAX, RBP, 32))         # lea rax, [rbp+32]
    a.emit(mov_reg(16, RBX))                        # lea rdi, [rdi+rbx*4]
    a.emit(lsl_imm(16, 16, 2))
    a.emit(shifted("add", RDI, RDI, 16))
    a.emit(shifted("add", RAX, RBP, RBX))           # lea rax, [rbp+rbx]
    a.emit(mov_reg(RAX, RBX))                       # lea rax, [rbx]
    a.emit(*mem_ld_st(8, RAX, R14, 0x31, False))    # movzx eax, byte [r14+0x31]
    a.emit(*mem_ld_st(8, RAX, R14, 0, False))       # movzx rax, byte [r14]
    a.emit(*mem_ld_st(16, RAX, R14, 0, False))      # movzx eax, word [r14]
    a.emit(sxtw(RAX, RAX))                          # movsxd rax, eax
    return a.finalize()

SRC5 = """\
lea rax, [rbp-16]
lea rax, [rbp]
lea rax, [rbp+32]
lea rdi, [rdi+rbx*4]
lea rax, [rbp+rbx]
lea rax, [rbx]
movzx eax, byte [r14+0x31]
movzx rax, byte [r14]
movzx eax, word [r14]
movsxd rax, eax
"""
T("lea_movzx_movsxd", SRC5, t5)


# ------------------------------------------------- T6: exit/int/specials
def t6():
    a = Asm()
    a.emit(*mov_imm(7, 0, w=True))                  # exit
    a.emit(*mov_imm(RAX, 0, w=True))
    a.emit(svc(0))
    a.emit(*mov_imm(7, 3, w=True))                  # exit 3
    a.emit(*mov_imm(RAX, 0, w=True))
    a.emit(svc(0))
    a.emit(svc(0x80))                               # int 0x80
    a.emit(UDF)                                     # ud2
    a.emit(NOP)                                     # nop
    a.emit(WFE)                                     # pause
    a.emit(ENCRET_POP, RET)                          # ret (pop + ret)
    a.branch("b", None, "exit")                     # jmp exit (epilogue)
    return a.finalize()

SRC6 = """\
exit
exit 3
int 0x80
ud2
nop
pause
ret
jmp exit
"""
T("exit_specials", SRC6, t6)


# ------------------------------------------------------- T7: error cases
SRC7a = "foobar rax\n"                              # unknown mnemonic
SRC7b = "jmp nowhere\n"                             # undefined label
SRC7c = "add\n"                                     # bad operands
SRC7d = """\
mov rax, 1
mov rbx, 2
foobar
"""                                                  # err line 3


def t7():
    return None

T("err_unknown_mnem", SRC7a, t7, err=True, err_line=1, err_msg="unknown mnemonic")
T("err_undef_label", SRC7b, t7, err=True, err_line=1, err_msg="undefined label")
T("err_bad_operands", SRC7c, t7, err=True, err_line=1, err_msg="invalid operand")
T("err_line3", SRC7d, t7, err=True, err_line=3, err_msg="unknown mnemonic")


# --------------------------------------- T8: MEM INDEXED [base+idx*scale]
# regression for the emit_word-clobbers-w2 scale bug (uasm.S mem_ldst kept
# the scale in w2 across the x16-materialize emit, so [base+idx*4] stores
# and loads silently lost the x4 scale; snake ring-buffer corruption).
def t8():
    a = Asm()
    a.emit(*mem_ld_st(32, RDX, RDI, 0, True, index=RCX, scale=4))   # mov dword [rdi+rcx*4], edx
    a.emit(*mem_ld_st(32, RAX, R15, 0, False, index=RCX, scale=4))  # mov eax, [r15+rcx*4]
    a.emit(*mem_ld_st(32, RDX, RDI, 0, True, index=RCX, scale=2))   # mov dword [rdi+rcx*2], edx
    a.emit(*mem_ld_st(32, RDX, RDI, 0, True, index=RCX, scale=8))   # mov dword [rdi+rcx*8], edx
    a.emit(*mem_ld_st(32, RDX, RDI, 0, True, index=RCX, scale=1))   # mov dword [rdi+rcx], edx
    return a.finalize()

SRC8 = """\
mov dword [rdi + rcx*4], edx
mov eax, [r15 + rcx*4]
mov dword [rdi + rcx*2], edx
mov dword [rdi + rcx*8], edx
mov dword [rdi + rcx], edx
"""
T("mem_indexed_scaled", SRC8, t8)


# ---------------------------------------------------------------- emit .h
def main():
    out = []
    out.append("/* uasm_golden.h — generated by golden_uasm.py; do not edit */")
    out.append("#ifndef UASM_GOLDEN_H")
    out.append("#define UASM_GOLDEN_H")
    out.append("#include <stdint.h>")
    out.append("")
    for i, (name, src, fn, err, err_line, err_msg) in enumerate(TESTS):
        words = fn() if not err else []
        arr = f"exp_{i}"
        out.append(f"static const uint32_t {arr}[] = {{")
        if not words:
            words = [0]                  # dummy: empty arrays not constant
        row = []
        for w in words:
            row.append(f"0x{w:08X}u")
            if len(row) == 8:
                out.append("    " + ", ".join(row) + ",")
                row = []
        if row:
            out.append("    " + ", ".join(row) + ",")
        out.append("};")
        # C-escape the source
        esc = src.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        out.append(f'static const char src_{i}[] = "{esc}";')
        out.append(f"static const char err_msg_{i}[] = "
                   f'"{err_msg if err_msg else ""}";')
        out.append("")
    out.append("typedef struct {")
    out.append("    const char *name;")
    out.append("    const char *src;")
    out.append("    const uint32_t *exp;")
    out.append("    int exp_n;")
    out.append("    int expect_err;")
    out.append("    int err_line;")
    out.append("    const char *err_msg;")
    out.append("} golden_t;")
    out.append("")
    out.append("static const golden_t golden_tests[] = {")
    for i, (name, src, fn, err, err_line, err_msg) in enumerate(TESTS):
        out.append(f'    {{"{name}", src_{i}, exp_{i}, {len(fn() if not err else [])}, '
                   f'{1 if err else 0}, {err_line if err_line else 0}, err_msg_{i}}},')
    out.append("};")
    out.append(f"#define N_TESTS {len(TESTS)}")
    out.append("")
    out.append("#endif /* UASM_GOLDEN_H */")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uasm_golden.h")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    total = sum(len(fn()) for _, _, fn, err, _, _ in TESTS if not err)
    print(f"wrote {path}: {len(TESTS)} tests, {total} golden words")


if __name__ == "__main__":
    main()