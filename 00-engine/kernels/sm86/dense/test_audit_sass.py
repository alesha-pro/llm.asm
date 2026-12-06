"""audit_sass.py --sm120 decoder and late-read checks on hand-written SASS lines."""
from audit_sass import check_late_reads, decode

NONE = 7


def stream(*lines):
    """lines: (text, write barrier, read barrier, wait mask) in pc order."""
    instructions, raw = {}, bytearray()
    for pc, (text, write, read, wait) in enumerate(lines):
        instructions[pc * 16] = text
        raw += bytes(8) + (write << 46 | read << 49 | wait << 52).to_bytes(8, "little")
    return instructions, bytes(raw)


def late_reads(*lines):
    instructions, raw = stream(*lines)
    return check_late_reads(instructions, raw, 0, len(raw))


def rejects(text, fragment):
    try:
        decode(text)
    except ValueError as error:
        assert fragment in str(error), (text, str(error))
        return
    raise AssertionError(f"accepted {text!r}")


def test_atomg_predicate_destination():
    op, dests, sources, written = decode("@P0 ATOMG.E.INC.STRONG.GPU PT, R85, desc[UR4][R76.64], R84")
    assert (op, dests, sources, written) == ("ATOMG.E.INC.STRONG.GPU", [85], [76, 77, 84], set())
    assert decode("ATOMG.E.ADD.64.STRONG.GPU P1, R4, [R2.64+0x10], R6")[1:] == ([4, 5], [2, 3, 6, 7], {"P1"})
    assert decode("ATOMG.E.CAS.STRONG.GPU PT, R8, [R2.64], R4, R5")[1:3] == ([8], [2, 3, 4, 5])
    assert decode("ATOMS.ADD R3, [R2+0x40], R4")[1:3] == ([3], [2, 4])
    assert decode("REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR4][R2.64], R5")[1:3] == ([], [2, 3, 5])
    assert decode("SHFL.IDX PT, R86, R85, RZ, 0x1f")[1:3] == ([86], [85])
    assert decode("LOP3.LUT P0, R5, R2, 0x1, RZ, 0xc0, !PT")[1:4] == ([5], [2], {"P0"})
    assert decode("LOP3.LUT P1, RZ, R2, 0x1, RZ, 0xc0, !PT")[1:4] == ([], [2], {"P1"})
    assert decode("ISETP.GE.U32.AND P0, P1, R2, 0x3, PT")[1:4] == ([], [2], {"P0", "P1"})


def test_atomg_operands_are_late_reads():
    # The atomic's address and data stay pending until its write barrier (sb0).
    atomg = ("ATOMG.E.INC.STRONG.GPU PT, R85, desc[UR4][R76.64], R84", 0, NONE, 0)
    hazard = late_reads(atomg, ("MOV R84, RZ", NONE, NONE, 0), ("EXIT", NONE, NONE, 0))
    assert hazard == [(0x0, 0x10, 84)], hazard
    assert late_reads(atomg, ("MOV R84, RZ", NONE, NONE, 1), ("EXIT", NONE, NONE, 0)) == []
    # The destination is a write: overwriting a register a pending STG still reads.
    store = ("STG.E desc[UR4][R2.64], R85", NONE, 1, 0)
    hazard = late_reads(store, atomg, ("EXIT", NONE, NONE, 0))
    assert hazard == [(0x0, 0x10, 85)], hazard
    assert late_reads(store, (atomg[0], 0, NONE, 2), ("EXIT", NONE, NONE, 0)) == []


def test_same_pc_loop_carried_reuse():
    # 0x10 reads R4 as its address and writes R4 when it returns; the back edge
    # brings the previous iteration's pending read of R4 back to the same pc.
    loop = (("MOV R4, RZ", NONE, NONE, 0),
            ("LDS R4, [R4]", 0, NONE, 0),
            ("@P0 BRA 0x10", NONE, NONE, 0),
            ("EXIT", NONE, NONE, 0))
    assert late_reads(*loop) == [(0x10, 0x10, 4)], late_reads(*loop)
    waited = list(loop)
    waited[1] = ("LDS R4, [R4]", 0, NONE, 1)
    assert late_reads(*waited) == []
    # A same-pc pair that only exists on the first pass is not loop-carried.
    straight = (("LDS R4, [R4]", 0, NONE, 0), ("EXIT", NONE, NONE, 0))
    assert late_reads(*straight) == []


def test_unrecognised_syntax_fails():
    rejects("FOO.BAR R1, {R2}", "unrecognised operand '{R2}'")
    rejects("LDG.E R2, desc[UR4][R4.64*2]", "unrecognised operand")
    rejects("IADD3 R2, R3, %r4, RZ", "unrecognised operand '%r4'")
    rejects("FMUL P0, R2, R3", "unrecognised leading predicate operand 'P0'")
    rejects("LDGSTS.E [R2], desc[UR4][R4.64]", "destination position")
    rejects("ATOMG.E.ADD.STRONG.GPU PT, UR4, [R2.64], R5", "unrecognised destination after")
    rejects("BRA `(.L_x_1)", "unrecognised operand")
    rejects("BRX R2 -0x10", "unrecognised operand")
    rejects("RET.REL.NODEC R20 0x0", "unrecognised operand")
    instructions, raw = stream(("MOV R1, RZ", NONE, NONE, 0), ("IADD3 R2, R3, %r4, RZ", NONE, NONE, 0),
                               ("EXIT", NONE, NONE, 0))
    try:
        check_late_reads(instructions, raw, 0, len(raw))
    except ValueError as error:
        assert str(error).startswith("0x10: IADD3 R2, R3, %r4, RZ: IADD3: unrecognised operand"), error
    else:
        raise AssertionError("check_late_reads accepted %r4")


def test_known_syntax_passes():
    for text in ("LDC R1, c[0x0][0x37c]", "S2R R11, SR_TID.X", "LDC.64 R2, c[0x0][0x388]",
                 "LDCU.64 UR4, c[0x0][0x358]", "IMAD.WIDE.U32 R4, R11.reuse, 0x4, R4",
                 "LDG.E.128.CONSTANT R8, desc[UR4][R2.64+0x100]", "STS.128 [R3+UR5+0x40], R8",
                 "HFMA2.MMA R2, -RZ, RZ, 0, 0", "FFMA R2, |R3|, -0.5, R4", "FMUL R2, R3, 1.4426950216293334961",
                 "FSEL R2, R3, +INF, !P0", "FMNMX R2, R3, -QNAN, PT", "MUFU.EX2 R2, R3",
                 "F2FP.F16.F32.PACK_AB R2, R3, R2", "HMMA.16816.F32 R4, R8, R12, R4",
                 "LDSM.16.M88.4 R8, [R2+0x200]", "BAR.SYNC.DEFER_BLOCKING 0x0", "DEPBAR.LE SB0, 0x0",
                 "BSSY B0, 0x120", "BSYNC B0", "WARPSYNC 0xffffffff", "@!P1 BRA 0x80", "NOP", "EXIT",
                 "CCTL.IVALL", "MEMBAR.ALL.GPU", "ERRBAR", "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0",
                 "VOTE.ANY R2, PT, P0", "IADD3 R2, P0, PT, R3, R4, RZ", "R2UR UR4, R2", "CS2R R4, SRZ",
                 "P2R R2, PR, RZ, 0x7f", "FADD R2, R3, 1e-05", "IMAD.X R5, RZ, RZ, R7, P0"):
        decode(text)
    assert decode("IMAD.WIDE.U32 R4, R11.reuse, 0x4, R4")[1:3] == ([4, 5], [11, 4, 5])
    assert decode("STS.128 [R3+UR5+0x40], R8")[1:3] == ([], [3, 8, 9, 10, 11])


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
