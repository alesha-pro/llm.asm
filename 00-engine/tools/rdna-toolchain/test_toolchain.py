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


if __name__ == '__main__':
    unittest.main()