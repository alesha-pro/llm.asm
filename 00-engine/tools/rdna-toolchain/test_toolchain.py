"""Golden-corpus round-trip tests for the gfx1100 (RDNA3) ISA codec.

Every record in golden.jsonl was captured from llvm-mc -mcpu=gfx1100.  The
test decodes each machine word, re-encodes the disassembly, and requires the
bytes to match exactly.  A few hand-picked instructions outside the corpus
are checked against known machine words as well.
"""
import unittest
from pathlib import Path

import isa

GOLDEN = Path(__file__).parent / 'golden.jsonl'


class GoldenRoundTripTests(unittest.TestCase):
    def test_full_corpus_round_trips(self):
        report = isa.verify_golden(str(GOLDEN))
        self.assertEqual(report['fail'], 0, msg='\n'.join(
            f'{c}: {m}' for c, m in report['failures'][:10]))
        self.assertEqual(report['ok'], report['total'])
        self.assertGreaterEqual(report['total'], 195)

    def test_corpus_covers_every_format(self):
        formats = set()
        for rec in isa.load_golden(str(GOLDEN)):
            words = isa._golden_words(rec)
            lsw = words[0]
            if (lsw >> 28) & 0xF == 0xB:
                top5 = (lsw >> 23) & 0x1F
                formats.add({0x1D: 'SOP1', 0x1E: 'SOPC', 0x1F: 'SOPP'}.get(top5, 'SOPK'))
            elif (lsw >> 30) & 0x3 == 0b10:
                formats.add('SOP2')
            elif (lsw >> 26) & 0x3F == 0x35:
                formats.add('VOP3')
            elif (lsw >> 24) & 0xFF == 0xCC:
                formats.add('VOP3P')
            elif (lsw >> 25) & 0x7F == 0x3F:
                formats.add('VOP1')
            elif (lsw >> 25) & 0x7F == 0x3E:
                formats.add('VOPC')
            elif lsw >> 31 == 0:
                formats.add('VOP2')
            elif (lsw >> 26) & 0x3F == 0x36:
                formats.add('DS')
            elif (lsw >> 26) & 0x3F == 0x38:
                formats.add('MUBUF')
            elif (lsw >> 26) & 0x3F == 0x37:
                formats.add('FLAT')
            elif (lsw >> 26) & 0x3F == 0x3D:
                formats.add('SMEM')
        self.assertEqual(formats, {'SOP1', 'SOP2', 'SOPC', 'SOPK', 'SOPP',
                                   'SMEM', 'VOP1', 'VOP2', 'VOP3', 'VOP3P',
                                   'VOPC', 'DS', 'MUBUF', 'FLAT'})


class KnownWordTests(unittest.TestCase):
    """Instructions outside the corpus, checked against hand-verified words."""

    def test_encode_decode_spot_checks(self):
        cases = [
            ('s_cbranch_scc1 8', bytes.fromhex('0800a2bf')),
            ('s_barrier', bytes.fromhex('0000bdbf')),
            # gfx1100 spells the f16 source's half selector (Src bit 7) as an
            # explicit .l/.h suffix, so it is part of the canonical text.
            ('v_cvt_f32_f16_e32 v0, v1.l', bytes.fromhex('0117007e')),
            ('v_cvt_f32_f16_e32 v0, v1.h', bytes.fromhex('8117007e')),
        ]
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(isa.encode(text), expected)
                words = [int.from_bytes(expected[i * 4:(i + 1) * 4], 'little')
                         for i in range(len(expected) // 4)]
                self.assertEqual(isa.decode(words), text)

    def test_gfx1100_kernel_gap_instructions(self):
        # Encodings captured from llvm-mc 23 gfx1100 for the kernel-side gaps.
        cases = [
            ('v_cndmask_b32_e64 v0, v1, v2, src_scc',
             bytes.fromhex('000001d50105f603')),
            ('v_cndmask_b32_e32 v0, v1, v2',
             bytes.fromhex('01050002')),
            ('s_mov_b32 m0, 0x1234',
             bytes.fromhex('ff00fdbe34120000')),
            ('s_mov_b32 m0, 0',
             bytes.fromhex('8000fdbe')),
            ('s_setprio 1',
             bytes.fromhex('0100b5bf')),
            ('v_nop',
             bytes.fromhex('0000007e')),
            ('ds_swizzle_b32 v0, v1',
             bytes.fromhex('0000d4d801000000')),
            ('s_getreg_b32 s0, hwreg(9,8,1)',
             bytes.fromhex('090280b8')),
            ('ds_bpermute_b32 v5, v6, v7',
             bytes.fromhex('0000ccda06070005')),
            ('ds_permute_b32 v5, v6, v7',
             bytes.fromhex('0000c8da06070005')),
        ]
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(isa.encode(text), expected)
                words = [int.from_bytes(expected[i * 4:(i + 1) * 4], 'little')
                         for i in range(len(expected) // 4)]
                self.assertEqual(isa.decode(words), text)

    def test_alias_spellings_encode_to_canonical_words(self):
        # Spellings llvm-mc accepts but that decode renders canonically, so
        # they are checked encode-only against llvm-mc words.
        for text, expected in [
            # s_waitcnt counter lists are optional; an omitted counter keeps
            # its max value.
            ('s_waitcnt vmcnt(0) expcnt(7) lgkmcnt(0)', bytes.fromhex('070089bf')),
            ('s_waitcnt vmcnt(0) lgkmcnt(0)', bytes.fromhex('070089bf')),
            ('s_waitcnt lgkmcnt(0)', bytes.fromhex('07fc89bf')),
            ('s_waitcnt vmcnt(3) lgkmcnt(5)', bytes.fromhex('570c89bf')),
            # vcc is implied by the e32 cndmask form and never encoded.
            ('v_cndmask_b32_e32 v0, v1, v2, vcc_lo', bytes.fromhex('01050002')),
            # llvm-mc prints these e32 mnemonics under their _nc_ canonicals.
            ('v_add_u32_e32 v0, v1, v2', bytes.fromhex('0105004a')),
            ('v_sub_u32_e32 v0, v1, v2', bytes.fromhex('0105004c')),
        ]:
            with self.subTest(text):
                self.assertEqual(isa.encode(text), expected)

    def test_hwreg_named_ids(self):
        # Bare named form defaults to offset=0, size=32 -> SIMM16 = 0xF800 | id
        # (llvm-mc verified).  The explicit triple form uses size-1 in bits 12:11.
        for name, simm in isa._HWREG.items():
            hwid = simm & 0x3F
            self.assertEqual(simm, 0xF800 | hwid, msg=name)
            self.assertEqual(isa._hwreg_simm(name), simm, msg=name)
            self.assertEqual(isa._hwreg_simm(f'{hwid},8,1'), 0x0200 | hwid, msg=name)
        cases = [
            ('s_getreg_b32 s0, hwreg(HW_REG_HW_ID1)', bytes.fromhex('17f880b8')),
            ('s_getreg_b32 s0, hwreg(HW_REG_SH_MEM_BASES)', bytes.fromhex('0ff880b8')),
            ('s_getreg_b32 s0, hwreg(HW_REG_SHADER_CYCLES)', bytes.fromhex('1df880b8')),
            ('s_getreg_b32 s0, hwreg(15,8,1)', bytes.fromhex('0f0280b8')),
        ]
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(isa.encode(text), expected)

    def test_literal_constants_use_second_word(self):
        # SOP1 literal: src field 255, value in the following word.
        self.assertEqual(isa.encode('s_mov_b32 s0, 0x1234'),
                         bytes.fromhex('ff0080be34120000'))
        # VOP1 literal.
        self.assertEqual(isa.encode('v_mov_b32_e32 v0, 0x12345678'),
                         bytes.fromhex('ff02007e78563412'))

    def test_unknown_mnemonic_rejected(self):
        with self.assertRaises(ValueError):
            isa.encode('not_an_instruction v0')


class FlatStoreLoadTests(unittest.TestCase):
    """FLAT global load/store operand fields, verified against llvm-mc.

    A store names its data register first and its address as a pair; a load
    names its destination group first and takes a plain vaddr.  The two field
    layouts are swapped, and a load's destination is VDST rather than DATA, so
    a codec that gets either wrong still round-trips against itself.  Every
    corpus record used v0 as the load destination, which is why the VDST bug
    stayed hidden until a non-zero destination was added.
    """

    def test_store_and_load_field_layout(self):
        cases = [
            ('global_store_b32 v1, v2, s[4:5]', bytes.fromhex('00006adc01020400')),
            ('global_store_b64 v3, v[8:9], s[4:5]', bytes.fromhex('00006edc03080400')),
            ('global_store_b128 v3, v[8:11], s[4:5]', bytes.fromhex('000076dc03080400')),
            ('global_load_b64 v[8:9], v3, s[4:5]', bytes.fromhex('000056dc03000408')),
            ('global_load_b128 v[8:11], v3, s[4:5]', bytes.fromhex('00005edc03000408')),
        ]
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(isa.encode(text), expected)
                words = [int.from_bytes(expected[i * 4:(i + 1) * 4], 'little')
                         for i in range(len(expected) // 4)]
                self.assertEqual(isa.decode(words), text)

    def test_store_cache_modifier_order(self):
        # llvm-objdump prints FLAT modifiers as glc, slc, dlc.
        text = isa.decode([0xDC6EE000, 0x00000002])
        self.assertEqual(text, 'global_store_b64 v2, v[0:1], s[0:1] glc slc dlc')

    def test_rdna3_smoke_kernel_words(self):
        # The bare-metal drivers/amd_rdna3/rdna3_smoke.inc completion signal:
        # the store must carry GLC *and* DLC so it reaches L2 rather than one
        # WGP's L0, since the host CPU polls the value it writes.
        words = [0x7E0002FF, 0xCAFEBABE, 0x7E0202FF, 0xDEADBEEF, 0x7E040280,
                 0xDC6E6000, 0x00000002, 0xBF8903F7, 0xBFB00000]
        self.assertEqual(isa.encode('v_mov_b32_e32 v0, 0xcafebabe'),
                         bytes.fromhex('ff02007e' 'bebafeca'))
        self.assertEqual(isa.encode('v_mov_b32_e32 v1, 0xdeadbeef'),
                         bytes.fromhex('ff02027e' 'efbeadde'))
        self.assertEqual(isa.encode('v_mov_b32_e32 v2, 0'),
                         bytes.fromhex('8002047e'))
        self.assertEqual(isa.encode('global_store_b64 v2, v[0:1], s[0:1] glc dlc'),
                         bytes.fromhex('00606edc' '02000000'))
        self.assertEqual(isa.encode('s_waitcnt vmcnt(0)'), bytes.fromhex('f70389bf'))
        self.assertEqual(isa.encode('s_endpgm'), bytes.fromhex('0000b0bf'))
        # Round-trip the whole image through the decoder.
        self.assertEqual(isa.decode(words[5:7]),
                         'global_store_b64 v2, v[0:1], s[0:1] glc dlc')


class FieldSemanticsTests(unittest.TestCase):
    """Operand-field semantics, every word captured from llvm-mc 18 and 20.

    These are the cases the golden corpus could not expose: it used low register
    numbers, small constants and zero destinations, so a codec that confuses a Src
    field with a register field, truncates a VGPR index, or puts a PC-op pair in
    the wrong field still round-tripped against itself.  Both llvm versions agree
    on every word here.  Each case is checked in both directions against the tool:
    decoding llvm's bytes must give llvm's own disassembly, and encoding that
    disassembly must give llvm's bytes back.

    Encode is compared to llvm's bytes with bits 18-26 of the second word masked:
    that is the unused SRC2 slot of a two-source VOP3 op, which the hardware
    ignores and which llvm-mc fills differently by version (0 on 18/20, inline 0
    on 23).  kernels/gfx1032/verify_isa.sh exempts the same field for the same
    reason, so this is not hiding a real difference.
    """

    # Bits 18-26 of word 1: the unused SRC2 slot of a two-source VOP3 op.
    _SRC2 = (0x1FF << 18) & 0xFFFFFFFF

    def check(self, text, word, src2=True):
        """Round-trip one llvm-verified instruction.

        src2 is False for formats whose second word has real fields in the
        SRC2 bit range (FLAT keeps SADDR there), so nothing is masked for them.
        """
        words = [int.from_bytes(word[i * 4:(i + 1) * 4], 'little')
                 for i in range(len(word) // 4)]
        # Decoding llvm's bytes must give llvm's own disassembly.
        self.assertEqual(isa.decode(words), text)
        # Encoding it must give llvm's bytes back, modulo the ignored SRC2 slot.
        got = isa.encode(text)
        self.assertEqual(len(got), len(word))
        for i in range(len(word) // 4):
            g = int.from_bytes(got[i * 4:(i + 1) * 4], 'little')
            w = words[i]
            if i == 1 and src2:
                g &= ~self._SRC2 & 0xFFFFFFFF
                w &= ~self._SRC2 & 0xFFFFFFFF
            self.assertEqual(g, w, msg=f'word {i} of {text}')

    def test_scalar_src_fields_are_not_registers(self):
        # A Src field below 128 is an SGPR, but a hardwired constant shares the same
        # field, so s_add_u32 s0, s1, 1 must encode constant 1 (Src 129), not a read
        # from s1. Constants above 64 need a literal word, and llvm prints them
        # unpadded.
        for text, expected in [
            ('s_add_u32 s5, s2, -1', bytes.fromhex('02c10580')),
            ('s_add_u32 s5, s2, -16', bytes.fromhex('02d00580')),
            ('s_lshl_b32 s14, s2, 8', bytes.fromhex('02880e84')),
            ('s_mov_b32 s5, 0x41', bytes.fromhex('ff0085be41000000')),
            ('s_mov_b32 s5, 0xff', bytes.fromhex('ff0085beff000000')),
            ('s_mov_b32 s5, 2', bytes.fromhex('820085be')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_pc_ops_use_their_real_fields(self):
        # s_setpc_b64 takes its pair in SSRC0 with SDST zero; putting it in SDST
        # jumps through s[0:1] instead. s_swappc_b64 takes both fields.
        for text, expected in [
            ('s_getpc_b64 s[4:5]', bytes.fromhex('004784be')),
            ('s_setpc_b64 s[4:5]', bytes.fromhex('044880be')),
            ('s_swappc_b64 s[4:5], s[6:7]', bytes.fromhex('064984be')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_signed_sopp_displacements(self):
        # A backward branch must not silently become a displacement of zero. llvm-mc
        # prints the raw SIMM16 field, so decode is checked against llvm's own
        # spelling.
        for text, expected in [
            ('s_branch 65535', bytes.fromhex('ffffa0bf')),
            ('s_cbranch_scc1 65532', bytes.fromhex('fcffa2bf')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_vop2_src0_is_a_src_and_vsrc1_is_a_vgpr(self):
        # SRC0 is nine bits and can name an SGPR or a constant; VSRC1 is eight bits
        # and is always a VGPR index. Bit 7 is the top index bit here, not a half
        # selector, so masking it would decode v128 as v0.
        for text, expected in [
            ('v_add_f32_e32 v0, s1, v2', bytes.fromhex('01040006')),
            ('v_add_f32_e32 v0, 2, v2', bytes.fromhex('82040006')),
            ('v_not_b32_e32 v0, s1', bytes.fromhex('016e007e')),
            ('v_mov_b32_e32 v0, v128', bytes.fromhex('8003007e')),
            ('v_mov_b32_e32 v0, s5', bytes.fromhex('0502007e')),
            ('v_mov_b32_e32 v0, 0x1234', bytes.fromhex('ff02007e34120000')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_u64_compare_keeps_full_pair_indices(self):
        # 64-bit compares pack the pair's low register in each field. llvm-mc keeps
        # odd low registers as written, so nothing may be masked off.
        for text, expected in [
            ('v_cmp_eq_u64_e32 vcc_lo, v[2:3], v[4:5]', bytes.fromhex('0209b47c')),
            ('v_cmp_eq_u64_e32 vcc_lo, v[133:134], v[135:136]', bytes.fromhex('850fb57c')),
            ('v_cmp_eq_u64_e64 vcc_lo, v[2:3], v[4:5]', bytes.fromhex('6a005ad402090200')),
            ('v_cmp_eq_u64_e64 vcc_lo, v[132:133], v[134:135]', bytes.fromhex('6a005ad4840d0300')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_vop3_destination_type_follows_the_operand_spec(self):
        # A compare (c1) writes a scalar destination, so field 106 is vcc_lo and
        # null/m0/exec_lo/ttmp all have a spelling; an arithmetic (v1) destination
        # is always a plain VGPR, so v106 must never be read back as VCC.
        for text, expected in [
            ('v_cmp_eq_f32_e64 vcc_lo, v1, v2', bytes.fromhex('6a0012d401050200')),
            ('v_cmp_eq_f32_e64 vcc_hi, v1, v2', bytes.fromhex('6b0012d401050200')),
            ('v_cmp_eq_f32_e64 null, v1, v2', bytes.fromhex('7c0012d401050200')),
            ('v_cmp_eq_f32_e64 m0, v1, v2', bytes.fromhex('7d0012d401050200')),
            ('v_cmp_eq_f32_e64 exec_lo, v1, v2', bytes.fromhex('7e0012d401050200')),
            ('v_cmp_eq_f32_e64 ttmp3, v1, v2', bytes.fromhex('6f0012d401050200')),
            ('v_cmp_eq_f32_e64 s5, v1, v2', bytes.fromhex('050012d401050200')),
            ('v_add_f32_e64 v106, v1, v2', bytes.fromhex('6a0003d501050200')),
            ('v_add_f32_e64 v128, v1, v2', bytes.fromhex('800003d501050200')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_vop3_sources_are_src_fields(self):
        # VOP3 sources are Src fields, so they can name SGPRs, special registers and
        # hardwired constants, not only VGPRs. A literal is a third word, not the
        # operand word.
        for text, expected in [
            ('v_add_f32_e64 v0, s5, v2', bytes.fromhex('000003d505040200')),
            ('v_add_f32_e64 v0, 2, v2', bytes.fromhex('000003d582040200')),
            ('v_add_f32_e64 v0, -5, v2', bytes.fromhex('000003d5c5040200')),
            ('v_add_f32_e64 v0, vcc_lo, v2', bytes.fromhex('000003d56a040200')),
            ('v_add_f32_e64 v0, ttmp3, v2', bytes.fromhex('000003d56f040200')),
            ('v_add_f32_e64 v0, src_scc, v2', bytes.fromhex('000003d5fd040200')),
            ('v_add_f32_e64 v0, 0x11111111, v2', bytes.fromhex('000003d5ff04020011111111')),
            ('v_add_f32_e64 v0, v1, 0x22222222', bytes.fromhex('000003d501ff010022222222')),
            ('v_readlane_b32 s0, v1, s2', bytes.fromhex('000060d701050000')),
            ('v_readlane_b32 s0, v1, 4', bytes.fromhex('000060d701090100')),
            ('v_bfe_u32 v0, v1, 8, 4', bytes.fromhex('000010d601111102')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_cndmask_keeps_an_explicit_mask(self):
        # Defaulting SRC2 to src_scc would silently change which lanes a select uses
        # when the caller asked for vcc_lo.
        for text, expected in [
            ('v_cndmask_b32_e64 v0, v1, v2, src_scc', bytes.fromhex('000001d50105f603')),
            ('v_cndmask_b32_e64 v0, v1, v2, vcc_lo', bytes.fromhex('000001d50105aa01')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

    def test_flat_loads_and_stores_use_their_own_layouts(self):
        # A FLAT load keeps its destination in VDST (bits 63:56) with DATA zero,
        # while a store or an atomic puts the address in ADDR (39:32) and the data
        # group in DATA (47:40).  The opcode number cannot tell them apart: the
        # global_load_d16 variants (30..35) are numbered between the stores
        # (24..29) and the d16_hi stores (36..37), and atomics take the store
        # layout even though they return a value.  The golden corpus only used
        # plain loads and stores, so it never exposed the misclassified range.
        for text, expected in [
            ('global_load_d16_b16 v8, v3, s[4:5]', bytes.fromhex('000082dc03000408')),
            ('global_load_d16_hi_b16 v8, v3, s[4:5]', bytes.fromhex('00008edc03000408')),
            ('global_load_d16_u8 v4, v10, s[2:3] glc', bytes.fromhex('00407adc0a000204')),
            ('global_load_b64 v[8:9], v3, s[4:5]', bytes.fromhex('000056dc03000408')),
            ('global_load_b32 v8, v3, s[4:5] offset:8 slc',
             bytes.fromhex('088052dc03000408')),
            ('global_store_d16_hi_b8 v1, v2, s[4:5]', bytes.fromhex('000092dc01020400')),
            ('global_store_b64 v3, v[8:9], s[4:5]', bytes.fromhex('00006edc03080400')),
            ('global_store_b32 v8, v3, s[4:5] glc slc dlc',
             bytes.fromhex('00e06adc08030400')),
            ('global_atomic_add_u32 v0, v1, s[2:3]', bytes.fromhex('0000d6dc00010200')),
            ('global_atomic_swap_b32 v0, v1, s[2:3]', bytes.fromhex('0000cedc00010200')),
        ]:
            with self.subTest(text):
                # FLAT keeps SADDR and VDST in the SRC2 bit range, so nothing there
                # may be masked.
                self.check(text, expected, src2=False)

    def test_mubuf_addressing_and_soffset_survive_round_trip(self):
        # OFFEN/IDXEN decide how VADDR is used, so dropping them changes the
        # address the instruction computes; a VGPR pair needs both, a lone VGPR
        # needs exactly one, and `off` means the descriptor alone.  SOFFSET is a
        # full Src field, so it can name vcc, m0, exec or a TTMP, and SRSRC
        # counts groups of four SGPRs, which is how ttmp[4:7] reaches field 28.
        # llvm prints idxen before offen, and glc before slc before dlc.
        for text, expected in [
            ('buffer_load_b32 v0, v1, s[4:7], s2 offen', bytes.fromhex('000050e001004102')),
            ('buffer_load_b32 v0, v1, s[4:7], s2 idxen', bytes.fromhex('000050e001008102')),
            ('buffer_load_b32 v0, v[1:2], s[4:7], s2 idxen offen', bytes.fromhex('000050e00100c102')),
            ('buffer_load_b32 v0, v0, s[4:7], s2 offen', bytes.fromhex('000050e000004102')),
            ('buffer_load_b32 v0, off, s[4:7], s2', bytes.fromhex('000050e000000102')),
            ('buffer_load_b64 v[0:1], v[2:3], s[4:7], s2 idxen offen', bytes.fromhex('000054e00200c102')),
            ('buffer_load_b128 v[8:11], v1, s[4:7], s2 offen', bytes.fromhex('00005ce001084102')),
            ('buffer_store_b32 v9, v7, s[4:7], s2 offen', bytes.fromhex('000068e007094102')),
            ('buffer_store_b32 v1, v[2:3], s[4:7], s2 idxen offen', bytes.fromhex('000068e00201c102')),
            ('buffer_load_b32 v0, off, s[4:7], null', bytes.fromhex('000050e00000017c')),
            ('buffer_load_b32 v0, off, s[4:7], m0', bytes.fromhex('000050e00000017d')),
            ('buffer_load_b32 v0, off, s[4:7], exec_lo', bytes.fromhex('000050e00000017e')),
            ('buffer_load_b32 v0, off, s[4:7], exec_hi', bytes.fromhex('000050e00000017f')),
            ('buffer_load_b32 v0, off, s[4:7], vcc_lo', bytes.fromhex('000050e00000016a')),
            ('buffer_load_b32 v0, off, s[4:7], vcc_hi', bytes.fromhex('000050e00000016b')),
            ('buffer_load_b32 v0, off, s[4:7], ttmp3', bytes.fromhex('000050e00000016f')),
            ('buffer_load_b32 v0, v1, s[4:7], vcc_hi idxen', bytes.fromhex('000050e00100816b')),
            ('buffer_load_b32 v0, off, s[8:11], s2', bytes.fromhex('000050e000000202')),
            ('buffer_load_b32 v0, off, ttmp[0:3], s2', bytes.fromhex('000050e000001b02')),
            ('buffer_load_b32 v0, off, ttmp[4:7], s2', bytes.fromhex('000050e000001c02')),
            ('buffer_load_b32 v0, off, ttmp[12:15], s2', bytes.fromhex('000050e000001e02')),
            ('buffer_load_b32 v0, v1, ttmp[4:7], s2 offen', bytes.fromhex('000050e001005c02')),
            ('buffer_load_b32 v0, v1, s[4:7], s2 offen glc slc dlc', bytes.fromhex('007050e001004102')),
            ('buffer_load_b32 v0, off, s[4:7], null offset:8 glc slc dlc', bytes.fromhex('087050e00000017c')),
            ('buffer_load_b32 v0, v1, s[4:7], s2 offen offset:255', bytes.fromhex('ff0050e001004102')),
            ('buffer_load_b32 v0, off, s[4:7], s2 offset:4095', bytes.fromhex('ff0f50e000000102')),
            ('buffer_load_b32 v0, v1, s[4:7], s2 idxen offset:8', bytes.fromhex('080050e001008102')),
        ]:
            with self.subTest(text):
                # MUBUF keeps SRSRC, OFFEN, IDXEN and SOFFSET in the SRC2 range.
                self.check(text, expected, src2=False)

    def test_smem_offsets_and_cache_flags(self):
        # SMEM OFFSET is a 21-bit *signed* field, so -0x100000 is legal and
        # 0x100000 is not; llvm prints it as hex, and as `offset:N` after a
        # register SOFFSET.  RDNA3 keeps DLC in bit 13 and GLC in bit 14 (the
        # CDNA layout uses 14/16), and accepts them on s_load_* only.
        for text, expected in [
            ('s_load_b32 s0, s[2:3], 0x8', bytes.fromhex('010000f4080000f8')),
            ('s_load_b32 s0, s[2:3], 0x10000', bytes.fromhex('010000f4000001f8')),
            ('s_load_b32 s0, s[2:3], 0xfffff', bytes.fromhex('010000f4ffff0ff8')),
            ('s_load_b32 s0, s[2:3], -0x100000', bytes.fromhex('010000f4000010f8')),
            ('s_load_b32 s0, s[2:3], -0x4', bytes.fromhex('010000f4fcff1ff8')),
            ('s_load_b32 s0, s[2:3], s2 offset:0x8', bytes.fromhex('010000f408000004')),
            ('s_load_b32 s0, s[2:3], s2 offset:-0x4', bytes.fromhex('010000f4fcff1f04')),
            ('s_load_b32 s0, s[2:3], vcc_lo', bytes.fromhex('010000f4000000d4')),
            ('s_load_b32 s0, s[2:3], vcc_hi', bytes.fromhex('010000f4000000d6')),
            ('s_load_b32 s0, s[2:3], m0', bytes.fromhex('010000f4000000fa')),
            ('s_load_b32 s0, s[2:3], exec_lo', bytes.fromhex('010000f4000000fc')),
            ('s_load_b32 s0, s[2:3], ttmp3', bytes.fromhex('010000f4000000de')),
            ('s_load_b32 s0, s[2:3], null glc dlc', bytes.fromhex('016000f4000000f8')),
            ('s_load_b32 s0, s[2:3], 0x10000 glc', bytes.fromhex('014000f4000001f8')),
            ('s_load_b64 s[0:1], s[2:3], null', bytes.fromhex('010004f4000000f8')),
            ('s_load_b128 s[0:3], s[2:3], null', bytes.fromhex('010008f4000000f8')),
        ]:
            with self.subTest(text):
                self.check(text, expected, src2=False)

    def test_memory_modifier_ranges_rejected(self):
        # Silently widening or dropping a modifier changes which address or
        # which cache policy the instruction uses, so out-of-range and
        # unsupported spellings must raise instead.
        for text in [
            # 21-bit signed SMEM OFFSET.
            's_load_b32 s0, s[2:3], 0x100000',
            's_load_b32 s0, s[2:3], -0x100004',
            # slc is not an SMEM modifier, and s_store takes no cache modifier.
            's_load_b32 s0, s[2:3], null slc',
            's_store_b32 s0, s[2:3], null glc',
            # 12-bit MUBUF OFFSET.
            'buffer_load_b32 v0, off, s[4:7], s2 offset:4096',
            # A pair address needs both flags, a lone VGPR needs one.
            'buffer_load_b32 v0, v[1:2], s[4:7], s2 offen',
            'buffer_load_b32 v0, v1, s[4:7], s2 offen idxen',
            'buffer_load_b32 v0, off, s[4:7], s2 offen',
            # llvm-mc has no tfe spelling for gfx1100 MUBUF.
            'buffer_load_b32 v0, off, s[4:7], s2 tfe',
        ]:
            with self.subTest(text):
                with self.assertRaises(ValueError):
                    isa.encode(text)

    def test_vop1_f16_destination_half(self):
        # v_cvt_f16_f32_e32 writes one f16 and leaves the other half alone, so
        # its destination carries the half selector in VDST bit 7 (bit 24).
        # Encoding only the register index silently overwrites the wrong half.
        # The selector costs the op its high VGPRs: llvm-mc refuses v128 here
        # even though every other VOP1 takes VDST as a full 8-bit index.
        #
        # Only llvm-mc 21+ spells the destination half; 18 and 20 refuse the
        # spelling and cannot disassemble the resulting word at all (they print
        # .long), exactly like the .l/.h source selector that
        # kernels/gfx1032/verify_isa.sh already probes at runtime.  These words
        # came from llvm-mc 23.  Nothing here invokes llvm-mc, so an older tool
        # cannot fail this test.
        for text, expected in [
            ('v_cvt_f16_f32_e32 v0.h, v1', bytes.fromhex('0115007f')),
            ('v_cvt_f16_f32_e32 v0.l, v1', bytes.fromhex('0115007e')),
            ('v_cvt_f16_f32_e32 v33.l, v1', bytes.fromhex('0115427e')),
            ('v_cvt_f16_f32_e32 v127.h, v1', bytes.fromhex('0115fe7f')),
            ('v_cvt_f16_f32_e32 v0.h, s1', bytes.fromhex('0114007f')),
            ('v_cvt_f16_f32_e32 v0.h, 0x1234', bytes.fromhex('ff14007f34120000')),
            ('v_cvt_f16_f32_e32 v0.l, 0x1234', bytes.fromhex('ff14007e34120000')),
        ]:
            with self.subTest(text):
                self.check(text, expected)

        # A plain index is not a legal destination for this op, and bit 7 of a
        # high index must not be mistaken for the selector.
        for text in ['v_cvt_f16_f32_e32 v128, v1',
                     'v_cvt_f16_f32_e32 v255.h, v1',
                     'v_cvt_f16_f32_e32 v200.l, v1']:
            with self.subTest(text):
                with self.assertRaises(ValueError):
                    isa.encode(text)

    def test_out_of_range_displacement_rejected(self):
        # SIMM16 is a 16-bit field, so llvm accepts up to 65535 and refuses past
        # that.  The codec must reject rather than silently truncate to zero.
        self.assertEqual(isa.encode('s_branch 65535'), bytes.fromhex('ffffa0bf'))
        with self.assertRaises(ValueError):
            isa.encode('s_branch 70000')

    def test_truncated_literal_rejected(self):
        # A VOP3 literal is a third word after the two instruction words; a
        # truncated instruction is rejected instead of inventing a value.
        with self.assertRaises(ValueError):
            isa.decode([0xD5030000, 0x000204FF])


if __name__ == '__main__':
    unittest.main()
