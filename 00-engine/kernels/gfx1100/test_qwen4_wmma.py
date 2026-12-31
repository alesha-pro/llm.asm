#!/usr/bin/env python3
"""Static hazard, FP16 saturation clamp, and IEEE-754 math-proof unit tests for RDNA3 WMMA kernels."""

import math
import re
import struct
import unittest
from pathlib import Path

GFX1100_DIR = Path(__file__).resolve().parent
WMMA_DIR = GFX1100_DIR / "wmma"

FP16_MAX_HEX = 0x477FE000
FP16_MAX_F32 = 65504.0

TRANS_RE = re.compile(r"^v_(?:exp|log|rcp|rsq|sqrt|sin|cos)_")
VALU_RE = re.compile(r"^v_")
DEPCTR_CLEAR_RE = re.compile(
    r"^(?:s_waitcnt_depctr\b.*va_vdst\(0\)|s_wait_alu\b.*va_vdst\(0\)|"
    r"s_delay_alu\b|s_barrier(?:_wait)?\b|s_endpgm\b)"
)
LABEL_RE = re.compile(r"^\.[A-Za-z0-9_]+:")
VGPR_RANGE_RE = re.compile(r"\bv\[(\d+):(\d+)\]")
VGPR_SINGLE_RE = re.compile(r"\bv(\d+)\b")
SMOV_CONST_RE = re.compile(r"^s_mov_b32\s+s(\d+)\s*,\s*(0x[0-9a-fA-F]+|\d+)")
MED3_CLAMP_RE = re.compile(
    r"^v_med3(?:_num)?_f32\s+v(\d+)\s*,\s*v(\d+)\s*,\s*-s(\d+)\s*,\s*s(\d+)"
)
CVT_F16_RE = re.compile(r"^v_cvt_(?:f16_f32|pkrtz_f16_f32)\s+v(\d+)\s*,\s*(.+)$")


def f32_to_f16_rtne(x: float) -> float:
    """IEEE-754 binary32 -> binary16 (RTNE) -> float using pure Python stdlib."""
    if not math.isfinite(x):
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def expand_vgprs(op: str) -> set[int]:
    out: set[int] = set()
    for lo, hi in VGPR_RANGE_RE.findall(op):
        out.update(range(int(lo), int(hi) + 1))
    stripped = VGPR_RANGE_RE.sub("", op)
    for idx in VGPR_SINGLE_RE.findall(stripped):
        out.add(int(idx))
    return out


def strip_comment(raw: str) -> str:
    return raw.split("//", 1)[0].split(";", 1)[0].strip()


def scan_valu_trans_use_hazards(text: str) -> list[str]:
    """Detect GFX11+ VALUTransUseHazard sites (trans VGPR read by non-trans VALU too soon)."""
    pending: dict[int, tuple[int, str, int, int]] = {}
    hazards: list[str] = []

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = strip_comment(raw)
        if not line:
            continue
        if LABEL_RE.match(line) or DEPCTR_CLEAR_RE.match(line):
            pending.clear()
            continue
        if line.startswith("."):
            continue
        is_trans = bool(TRANS_RE.match(line))
        is_valu = bool(VALU_RE.match(line))
        if not is_valu:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        ops = [o.strip() for o in parts[1].split(",")]
        dst_vs = expand_vgprs(ops[0])
        src_vs: set[int] = set()
        for op in ops[1:]:
            src_vs |= expand_vgprs(op)

        if not is_trans:
            for v in sorted(src_vs):
                if v in pending:
                    dline, dinstr, nt_cnt, tr_cnt = pending[v]
                    if nt_cnt < 6 and tr_cnt < 2:
                        hazards.append(
                            f"L{lineno} '{line}' consumes v{v} from L{dline} '{dinstr}' "
                            f"(non_trans={nt_cnt}, trans={tr_cnt})"
                        )

        for v in list(pending):
            dline, dinstr, nt_cnt, tr_cnt = pending[v]
            if is_trans:
                tr_cnt += 1
            else:
                nt_cnt += 1
            if nt_cnt >= 6 or tr_cnt >= 2:
                del pending[v]
            else:
                pending[v] = (dline, dinstr, nt_cnt, tr_cnt)

        for v in dst_vs:
            pending.pop(v, None)
        if is_trans:
            for v in dst_vs:
                pending[v] = (lineno, line, 0, 0)

    return hazards


def scan_fp16_clamp_guards(text: str) -> tuple[int, int, list[str]]:
    """Verify every v_cvt_f16_f32 input is guarded by a +-65504 v_med3 clamp or bounded v_exp_f32."""
    clamp_sgprs: set[int] = set()
    guarded_vgprs: set[int] = set()
    cvt_count = 0
    clamped_count = 0
    unguarded: list[str] = []

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = strip_comment(raw)
        if not line:
            continue
        if LABEL_RE.match(line):
            guarded_vgprs.clear()
            continue

        m_smov = SMOV_CONST_RE.match(line)
        if m_smov:
            sreg = int(m_smov.group(1))
            val = int(m_smov.group(2), 0)
            if val == FP16_MAX_HEX:
                clamp_sgprs.add(sreg)
            else:
                clamp_sgprs.discard(sreg)
            continue

        m_med3 = MED3_CLAMP_RE.match(line)
        if m_med3:
            vd, _vs, s_neg, s_pos = map(int, m_med3.groups())
            if s_neg == s_pos and s_pos in clamp_sgprs:
                guarded_vgprs.add(vd)
                clamped_count += 1
            else:
                guarded_vgprs.discard(vd)
            continue

        m_cvt = CVT_F16_RE.match(line)
        if m_cvt:
            cvt_count += 1
            dst_v = int(m_cvt.group(1))
            src_vs = expand_vgprs(m_cvt.group(2))
            for sv in sorted(src_vs):
                if sv not in guarded_vgprs:
                    unguarded.append(f"L{lineno}: '{line}' converts unguarded v{sv}")
            guarded_vgprs.discard(dst_v)
            continue

        if line.startswith("v_exp_f32 "):
            parts = line.split(None, 1)
            ops = [o.strip() for o in parts[1].split(",")]
            guarded_vgprs |= expand_vgprs(ops[0])
            continue

        if line.startswith(("v_", "ds_load", "ds_swizzle", "global_load", "buffer_load")):
            parts = line.split(None, 1)
            if len(parts) == 2:
                dst = parts[1].split(",", 1)[0]
                guarded_vgprs -= expand_vgprs(dst)

    return cvt_count, clamped_count, unguarded


class WmmaStaticAndMathTests(unittest.TestCase):
    def test_hazard_scanner_catches_unmitigated_trans_use(self) -> None:
        bad_asm = "\n".join([
            "  v_exp_f32 v4, v4",
            "  v_add_f32 v4, 1.0, v4",
        ])
        self.assertTrue(scan_valu_trans_use_hazards(bad_asm))

        good_asm = "\n".join([
            "  v_exp_f32 v4, v4",
            "  s_waitcnt_depctr depctr_va_vdst(0)",
            "  v_add_f32 v4, 1.0, v4",
        ])
        self.assertEqual(scan_valu_trans_use_hazards(good_asm), [])

    def test_clamp_scanner_catches_unguarded_cvt(self) -> None:
        bad_asm = "\n".join([
            "  global_load_b32 v16, v0, s[4:5]",
            "  v_cvt_f16_f32 v16, v16",
        ])
        _, _, unguarded = scan_fp16_clamp_guards(bad_asm)
        self.assertTrue(unguarded)

        good_asm = "\n".join([
            "  s_mov_b32 s56, 0x477fe000",
            "  v_med3_f32 v16, v16, -s56, s56",
            "  v_cvt_f16_f32 v16, v16",
        ])
        cvt_n, clamp_n, unguarded = scan_fp16_clamp_guards(good_asm)
        self.assertEqual((cvt_n, clamp_n, unguarded), (1, 1, []))

    def test_zero_valu_trans_use_hazard_in_wmma_kernels(self) -> None:
        s_files = sorted(WMMA_DIR.glob("*.s"))
        self.assertGreater(len(s_files), 0, f"no WMMA .s kernels found in {WMMA_DIR}")
        for path in s_files:
            with self.subTest(kernel=path.name):
                hazards = scan_valu_trans_use_hazards(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    hazards,
                    [],
                    f"VALUTransUseHazard detected in {path.name}:\n" + "\n".join(hazards[:10]),
                )

    def test_fp16_saturation_clamps_in_wmma_kernels(self) -> None:
        s_files = sorted(WMMA_DIR.glob("*.s"))
        self.assertGreater(len(s_files), 0, f"no WMMA .s kernels found in {WMMA_DIR}")
        total_clamped = 0
        for path in s_files:
            with self.subTest(kernel=path.name):
                cvt_n, clamp_n, unguarded = scan_fp16_clamp_guards(path.read_text(encoding="utf-8"))
                self.assertEqual(
                    unguarded,
                    [],
                    f"unguarded v_cvt_f16_f32 in {path.name}:\n" + "\n".join(unguarded[:10]),
                )
                total_clamped += clamp_n
        self.assertGreater(total_clamped, 0, "expected at least one +-65504 FP16 clamp")

    def test_fp16_clamp_math_proof_prevents_inf_times_zero_nan(self) -> None:
        # Verify IEEE-754 bit pattern 0x477fe000 == 65504.0f == max finite FP16 (0x7bff).
        decoded = struct.unpack("<f", struct.pack("<I", FP16_MAX_HEX))[0]
        max_f16 = struct.unpack("<e", struct.pack("<H", 0x7BFF))[0]
        self.assertEqual(decoded, FP16_MAX_F32)
        self.assertEqual(max_f16, FP16_MAX_F32)

        # Unclamped +-1e5 overflows FP16 -> +-Inf, causing Inf * 0.0 -> NaN in WMMA dot products.
        outliers = [1e5, -1e5, 65520.0, -65520.0]
        for x in outliers:
            u = f32_to_f16_rtne(x)
            self.assertTrue(math.isinf(u))
            self.assertTrue(math.isnan(u * 0.0))

        # Clamped with v_med3_f32(..., -65504.0, +65504.0) stays finite +-65504 and yields 0.0.
        expected_clamped = [65504.0, -65504.0, 65504.0, -65504.0]
        for x, exp in zip(outliers, expected_clamped):
            c = f32_to_f16_rtne(max(-FP16_MAX_F32, min(FP16_MAX_F32, x)))
            self.assertTrue(math.isfinite(c))
            self.assertEqual(c, exp)
            self.assertEqual(c * 0.0, 0.0)

        # Interior, boundary, and subnormal values survive clamping identically.
        for x in (-65504.0, -123.5, -1e-7, -0.0, 0.0, 1e-7, 123.5, 65504.0):
            clamped = f32_to_f16_rtne(max(-FP16_MAX_F32, min(FP16_MAX_F32, x)))
            direct = f32_to_f16_rtne(x)
            self.assertEqual(clamped, direct)


if __name__ == "__main__":
    unittest.main(verbosity=2)
