#!/usr/bin/env python3
"""gen_moe_wmma.py - generate RDNA3 (gfx1100) 16-token WMMA grouped MoE kernels.

Usage:
  tools/gen_moe_wmma.py iq4xs    # wmma/gemm_iq4xs_moe_wmma_kernel.{s,inc}
  tools/gen_moe_wmma.py q4k512   # wmma/gemm_q4k_moe512_wmma_kernel.{s,inc}
  tools/gen_moe_wmma.py all      # both

Groups up to 16 tokens sharing the same routed expert into a 128-byte descriptor
so each expert's weights are read from VRAM once for up to 16 tokens (~2.2x less
VRAM traffic than 4-token grouping) and computed on RDNA3 Matrix Cores
(`v_wmma_f32_16x16x16_f16`).

Descriptor layouts for #669 contiguous GPU pairs (g = g0 + j, j in 0..count-1):
  GU (128 B at desc_base + group_id * 128):
    +0x00 u64 W_va      repacked expert [Q | SC | D] base pointer (0 => write zeros)
    +0x08 u32 count     active tokens in this group (1..16)
    +0x0C u32 g0        first contiguous GPU pair index in m_gp_h
    +0x10 u32 tok[16]   token index t in pf_hx (repeat last valid for j >= count)
                        GU x_off = tok << 13 (m_gp_x in KA_PUBLIC VRAM), GU y_off = (g0 + j) << 11
  DN (16 B at desc_base + group_id * 16):
    +0x00 u64 W_va      repacked expert [Q | S | D] base pointer (0 => write zeros)
    +0x08 u32 count     active tokens in this group (1..16)
    +0x0C u32 g0        first contiguous GPU pair index in m_gp_h / m_gp_y
                        DN x_off = (g0 + min(j, count-1)) << 11, DN y_off = (g0 + j) << 13

Kernarg layout (32 bytes):
  +0x00 u64 desc_base
  +0x08 u64 x_base
  +0x10 u64 y_base
  +0x18 u32 K           2048 (iq4xs) or 512 (q4k512)
  +0x1C u32 N           1024 (iq4xs) or 2048 (q4k512)
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def src_rdna3(v):
    if v >= 256:
        return f"V({v - 256})"
    named = {106: "R_VCC_LO", 107: "R_VCC_HI", 124: "R_NULL", 125: "R_M0",
             126: "R_EXEC_LO", 255: "LIT"}
    if v in named:
        return named[v]
    if 128 <= v <= 192:
        return f"IK({v - 128})"
    return str(v)


def sdst_rdna3(v):
    return {106: "R_VCC_LO", 107: "R_VCC_HI", 124: "R_NULL", 125: "R_M0",
            126: "R_EXEC_LO"}.get(v, str(v))


def defined_rdna3():
    out = {}
    text = (HERE / "rdna3.inc").read_text()
    for m in re.finditer(r"^%define\s+(\w+)\s+(0x[0-9A-Fa-f]+|\d+)\b", text, re.M):
        out[m.group(1)] = int(m.group(2), 0)
    return out


def name_of_rdna3(prefix, mnem):
    m = mnem.lower()
    for suf in ("_e32", "_e64"):
        if m.endswith(suf):
            m = m[: -len(suf)]
    if prefix == "VOPC":
        m = m.replace("v_cmp_", "", 1)
    elif prefix == "DS":
        m = m.replace("ds_load_", "ds_read_", 1).replace("ds_store_", "ds_write_", 1)
        m = re.sub(r"^ds_", "", m)
    else:
        m = re.sub(r"^(v_|s_|global_|ds_)", "", m)
    return f"{prefix}_{m.upper()}"


class TrRDNA3:
    def __init__(self, defined):
        self.defined = defined
        self.missing = {}

    def op(self, prefix, mnem, value):
        n = name_of_rdna3(prefix, mnem)
        if n not in self.defined:
            self.missing[n] = value
        elif self.defined[n] != value:
            sys.exit(f"gen_moe_wmma: {n} is {self.defined[n]:#x} in rdna3.inc, llvm-mc says {value:#x}")
        return n

    def line(self, mnem, ops, b, label):
        d0 = int.from_bytes(b[0:4], "little")
        d1 = int.from_bytes(b[4:8], "little") if len(b) >= 8 else None
        top9, top7, top6 = d0 >> 23, d0 >> 25, d0 >> 26
        if top9 == 0x17F:  # SOPP
            op, imm = (d0 >> 16) & 0x7F, d0 & 0xFFFF
            m = mnem.lower()
            if m == "s_endpgm":
                return "S_ENDPGM", None
            if m == "s_barrier":
                return "S_BARRIER", None
            if m == "s_waitcnt":
                exp = imm & 0x7
                lgkm = (imm >> 4) & 0x3F
                vm = (imm >> 10) & 0x3F
                return f"S_WAITCNT {vm}, {exp}, {lgkm}", None
            if label:
                return f"S_CBRANCH {self.op('SOPP', mnem, op)}, {label}", None
            return f"S_SOPP {self.op('SOPP', mnem, op)}, {imm:#x}", None
        if top9 == 0x17D:  # SOP1
            s0 = d0 & 0xFF
            r = f"S_SOP1 {self.op('SOP1', mnem, (d0 >> 8) & 0xFF)}, {sdst_rdna3((d0 >> 16) & 0x7F)}, {src_rdna3(s0)}"
            return r, (d1 if s0 == 255 else None)
        if top9 == 0x17E:  # SOPC
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = f"S_SOPC {self.op('SOPC', mnem, (d0 >> 16) & 0x7F)}, {src_rdna3(s0)}, {src_rdna3(s1)}"
            return r, (d1 if 255 in (s0, s1) else None)
        if d0 >> 28 == 0xB:  # SOPK
            return (f"S_SOPK {self.op('SOPK', mnem, (d0 >> 23) & 0x1F)}, "
                    f"{sdst_rdna3((d0 >> 16) & 0x7F)}, {d0 & 0xFFFF:#x}"), None
        if d0 >> 30 == 2:  # SOP2
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = (f"S_SOP2 {self.op('SOP2', mnem, (d0 >> 23) & 0x7F)}, {sdst_rdna3((d0 >> 16) & 0x7F)}, "
                 f"{src_rdna3(s0)}, {src_rdna3(s1)}")
            return r, (d1 if 255 in (s0, s1) else None)
        if top6 == 0x3D:  # SMEM
            op = self.op("SMEM", mnem, (d0 >> 18) & 0x3F)
            sdst_n = (d0 >> 6) & 0x7F
            sbase = (d0 & 0x3F) * 2
            off = d1 & 0x1FFFFF
            soff = (d1 >> 25) & 0x7F
            if soff == 124:
                return f"S_LOAD {op}, {sdst_n}, {sbase}, {off:#x}", None
            return f"S_LOAD_SO {op}, {sdst_n}, {sbase}, {soff}, {off:#x}", None
        if top7 == 0x3F:  # VOP1
            s0 = d0 & 0x1FF
            r = f"V_VOP1 {self.op('VOP1', mnem, (d0 >> 9) & 0xFF)}, {(d0 >> 17) & 0xFF}, {src_rdna3(s0)}"
            return r, (d1 if s0 == 255 else None)
        if top7 == 0x3E:  # VOPC
            s0 = d0 & 0x1FF
            r = f"V_VOPC {self.op('VOPC', mnem, (d0 >> 17) & 0xFF)}, {src_rdna3(s0)}, {(d0 >> 9) & 0xFF}"
            return r, (d1 if s0 == 255 else None)
        if d0 >> 31 == 0:  # VOP2
            s0 = d0 & 0x1FF
            r = (f"V_VOP2 {self.op('VOP2', mnem, (d0 >> 25) & 0x3F)}, {(d0 >> 17) & 0xFF}, "
                 f"{src_rdna3(s0)}, {(d0 >> 9) & 0xFF}")
            return r, (d1 if s0 == 255 or len(b) == 8 else None)
        if top6 == 0x33:  # VOP3P
            op = self.op("VOP3P", mnem, (d0 >> 16) & 0x7F)
            vdst, mods_hi = d0 & 0xFF, (d0 >> 8) & 0xFF
            s0, s1, s2 = d1 & 0x1FF, (d1 >> 9) & 0x1FF, (d1 >> 18) & 0x1FF
            mods_lo = (d1 >> 27) & 0x1F
            return (f"V_VOP3P {op}, {vdst}, {src_rdna3(s0)}, {src_rdna3(s1)}, "
                    f"{src_rdna3(s2)}, {mods_hi:#x}, {mods_lo:#x}"), None
        if top6 == 0x35:  # VOP3
            op = self.op("VOP3", mnem, (d0 >> 16) & 0x3FF)
            s0, s1, s2 = d1 & 0x1FF, (d1 >> 9) & 0x1FF, (d1 >> 18) & 0x1FF
            return (f"V_VOP3 {op}, {d0 & 0xFF}, {src_rdna3(s0)}, {src_rdna3(s1)}, "
                    f"{src_rdna3(s2)}, {(d0 >> 8) & 0xFF:#x}, {d1 >> 27:#x}"), None
        if top6 == 0x36:  # DS
            op = self.op("DS", mnem, (d0 >> 18) & 0xFF)
            off = d0 & 0xFFFF
            addr, data0, data1, vdst = d1 & 0xFF, (d1 >> 8) & 0xFF, (d1 >> 16) & 0xFF, (d1 >> 24) & 0xFF
            ml = mnem.lower()
            if ml.startswith(("ds_store", "ds_write")) and data1 == 0 and vdst == 0:
                return f"DS_WRITE {op}, {addr}, {data0}, {off:#x}", None
            if ml.startswith(("ds_load", "ds_read")) and data0 == 0 and data1 == 0:
                return f"DS_READ {op}, {vdst}, {addr}, {off:#x}", None
            if ml == "ds_swizzle_b32":
                return f"DS_SWIZZLE {vdst}, {addr}, {off:#x}", None
            return f"DS_OP {op}, {vdst}, {addr}, {data0}, {data1}, {off:#x}", None
        if top6 == 0x37:  # GLOBAL
            glc = (d0 >> 14) & 1
            op = self.op("GLOBAL", mnem, (d0 >> 18) & 0x3F)
            off = d0 & 0x1FFF
            off = off - 0x2000 if off & 0x1000 else off
            addr, vdata, saddr, vdst = d1 & 0xFF, (d1 >> 8) & 0xFF, (d1 >> 16) & 0x7F, (d1 >> 24) & 0xFF
            suf = "_GLC" if glc else ""
            if mnem.lower().startswith("global_store"):
                return f"G_STOREX{suf} {op}, {addr}, {vdata}, {saddr}, {off}", None
            return f"G_LOADX{suf} {op}, {vdst}, {addr}, {saddr}, {off}", None
        sys.exit(f"gen_moe_wmma: unknown RDNA3 encoding {d0:#010x} for {mnem} {ops}")


def s_to_inc_rdna3(s_path: Path) -> str:
    text = s_path.read_text()
    kd = re.search(r"^//\s*kd:\s*(.*)$", text, re.M)
    kv = dict(x.split("=", 1) for x in kd.group(1).split())
    name = kv["name"]
    docs = re.findall(r"^//\s*doc:\s?(.*)$", text, re.M)
    enc = subprocess.run(
        ["llvm-mc", "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1100",
         "-mattr=+wavefrontsize32,-real-true16", "-show-encoding", str(s_path)],
        check=True, capture_output=True, text=True,
    ).stdout
    tr = TrRDNA3(defined_rdna3())
    body, maxv = [], -1
    for raw in enc.splitlines():
        s = raw.strip()
        if not s or (s.startswith((".text", ".section", ".amdgcn_target", "//", ";")) and "encoding" not in s):
            continue
        m = re.match(r"^\.L(\w+):", s)
        if m:
            body.append(f".{m.group(1)}:")
            continue
        m = re.match(r"^(\S+)\s*(.*?)\s*;\s*encoding:\s*\[(.*?)\]", s)
        if not m:
            continue
        mnem, ops, bytestr = m.groups()
        label = None
        lm = re.search(r"\.L(\w+)", ops)
        if lm and "A" in bytestr:
            label = "." + lm.group(1)
        b = bytes(0 if x.strip() == "A" else int(x, 16) for x in bytestr.split(","))
        for v in re.findall(r"\bv\[?(\d+)(?::(\d+))?\]?", ops):
            maxv = max(maxv, int(v[1] or v[0]))
        macro, lit = tr.line(mnem, ops, b, label)
        if lit is None and len(b) == 8 and macro.split()[0] in ("S_SOP1", "S_SOP2", "S_SOPC", "V_VOP1", "V_VOP2", "V_VOPC"):
            lit = int.from_bytes(b[4:8], "little")
        mac, _, args = macro.partition(" ")
        body.append(f"    {mac:<11} {args:<48} ; {mnem} {ops}".rstrip())
        if lit is not None:
            body.append(f"    dd          0x{lit:08X}")
    if tr.missing:
        sys.stderr.write("gen_moe_wmma: add to rdna3.inc:\n")
        for n, v in sorted(tr.missing.items()):
            sys.stderr.write(f"%define {n:<28} {v:#04x}\n")
        sys.exit(1)
    vg = int(kv["vgprs"])
    if maxv + 1 > vg:
        sys.exit(f"gen_moe_wmma: kernel uses v{maxv}, but kd says vgprs={vg}")
    rsrc2 = kv.get("rsrc2", "RSRC2_KARG_TGIDX")
    up = name.upper()
    out = [f"; {name}_kernel.inc - RDNA3 (gfx1100) 16-token WMMA grouped MoE kernel."]
    for d in docs:
        out.append(f";   {d}".rstrip())
    out.append(f"; Generated from {s_path.name} by tools/gen_moe_wmma.py; verify_isa.sh checks the bytes.")
    out.append("")
    out.append(f"AMD_KD amd_{name}_kd, amd_{name}_code, {kv['karg']}, {kv['lds']}, RSRC1_GFX11({vg}), {rsrc2}")
    out.append(f"amd_{name}_code:")
    out.extend(body)
    out.append(f"amd_{name}_code_end:")
    out.append("    S_CODE_END_PAD")
    out.append(f"amd_{name}_end:")
    out.append(f"%define AMD_{up}_SIZE (amd_{name}_end - amd_{name}_kd)")
    return "\n".join(out) + "\n"


def emit_rne_pack8(e, base_v, s_clamp="s44", clamp=True):
    """Clamp to finite FP16 range [-65504, +65504] (when clamp=True) then unbiased RNE f32->f16 pack."""
    if clamp:
        for i in range(8):
            e(f"v_med3_f32 v{base_v + i}, v{base_v + i}, -{s_clamp}, {s_clamp}")
    for i in range(8):
        e(f"v_cvt_f16_f32 v{base_v + i}, v{base_v + i}")
    for i in range(4):
        e(f"v_pack_b32_f16 v{base_v + i}, v{base_v + 2 * i}, v{base_v + 2 * i + 1}")


def gen_iq4xs_moe_wmma() -> str:
    """Emit gemm_iq4xs_moe_wmma_kernel.s: 16-token grouped Gate|Up + fused SwiGLU.
    Workgroup: 64 threads (2 waves): Wave 0 = 16 Gate rows, Wave 1 = 16 matching Up rows.
    Shared cooperative X staging in LDS (16 x 80 B = 1280 B); reused in epilogue for SwiGLU.
    Grid: n_groups * 32 * 64 (32 WGs/group x 64 threads/WG = 512 Gate + 512 Up rows).
    VGPRs: 64, LDS: 1280 B, Kernarg: 32 B.
    """
    lines = [
        "// kd: name=gemm_iq4xs_moe_wmma karg=32 lds=1280 vgprs=64 rsrc2=RSRC2_KARG_TGIDX",
        "// doc:   tools/gen_moe_wmma.py iq4xs",
        "// doc: RDNA3 16-token WMMA grouped IQ4_XS Gate|Up + fused SwiGLU (N=1024, K=2048).",
        "// doc: 2 waves (64 threads)/WG: Wave 0 = Gate r0..r0+15, Wave 1 = Up r0+512..r0+527.",
        "// doc: Grid = n_groups * 32 * 64, wg = 64, lds = 1280 B, 128-byte group descriptor.",
        "// doc: Kernarg (32 B): +0 desc_base, +8 x_base, +16 y_base, +24 K, +28 N.",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    # s[4:5]=desc_base, s[6:7]=x_base, s[8:9]=y_base, s10=K, s11=N
    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s12, v1")           # wid (0=Gate, 1=Up)
    e("s_lshr_b32 s13, s2, 5")                 # group_id = tgid_x / 32
    e("s_and_b32 s14, s2, 31")
    e("s_lshl_b32 s14, s14, 4")                # r0 = (tgid_x % 32) * 16 (0..496)
    e("v_and_b32 v1, 15, v0")                  # lane16 (0..15)
    e("v_bfe_u32 v2, v0, 4, 1")                # half16 (0..1)

    # Cooperative X loader coordinates: x_tok = v0 >> 2 (0..15), x_col = v0 & 3 (0..3)
    e("v_lshrrev_b32 v20, 2, v0")              # x_tok
    e("v_and_b32 v21, 3, v0")                  # x_col
    e("s_movk_i32 s38, 80")
    e("v_mul_u32_u24 v7, s38, v20")
    e("v_lshlrev_b32 v22, 4, v21")
    e("v_add_nc_u32 v7, v7, v22")              # v7 = v_xlds_w = x_tok*80 + x_col*16
    e("v_mul_u32_u24 v12, s38, v1")            # v12 = v_xlds_r = lane16*80

    # IQ4_XS +128-biased unsigned byte LUT in v8..v11
    e("v_mov_b32 v8, 0x3f2d1801")
    e("v_mov_b32 v9, 0x766a5d4f")
    e("v_mov_b32 v10, 0xa6998d81")
    e("v_mov_b32 v11, 0xf1d9c5b5")
    for r in range(56, 64):
        e(f"v_mov_b32 v{r}, 0")

    e("s_mov_b32 s27, 0x0f0f0f0f")
    e("s_mov_b32 s28, 0x07070707")
    e("s_mov_b32 s29, 0x01010101")
    e("s_mov_b32 s30, 0xd800d800")             # -128.0f16 x 2
    e("s_movk_i32 s31, 128")                   # X advance per K=32 step (128 B)
    e("s_mov_b32 s44, 0x477fe000")             # +65504.0f (FP16 max finite clamp)

    e("s_waitcnt lgkmcnt(0)")
    # Load 128-byte descriptor at desc_base + (group_id << 7)
    e("s_lshl_b32 s22, s13, 7")
    e("s_lshr_b32 s23, s13, 25")
    e("s_add_u32 s22, s4, s22")
    e("s_addc_u32 s23, s5, s23")
    e("s_load_b128 s[40:43], s[22:23], 0x0")   # s[40:41]=W_va, s42=count, s43=g0
    # Load tok[x_tok] per thread to compute v3 = v_xaddr = (tok<<14) + (x_col<<5)
    e("v_lshlrev_b32 v22, 2, v20")
    e("global_load_b32 v3, v22, s[22:23] offset:16")
    e("s_waitcnt lgkmcnt(0) vmcnt(0)")

    e("s_mov_b32 s20, s42")                    # s20 = count (1..16)
    e("v_lshlrev_b32 v3, 13, v3")              # tok * 8192 (m_gp_x in KA_PUBLIC VRAM)
    e("v_lshlrev_b32 v22, 5, v21")             # x_col * 32
    e("v_add_nc_u32 v3, v3, v22")              # v3 = v_xaddr

    e("s_mov_b64 s[4:5], s[40:41]")            # W_va
    e("s_cmp_eq_u64 s[4:5], 0")
    e("s_cbranch_scc1 .Lzero_out")

    # Compute SC base (s[16:17]) and D base (s[18:19]): Q=N*K/2, SC=N*K/32, D=N*K/128
    e("s_mul_i32 s24, s11, s10")               # N * K
    e("s_lshr_b32 s25, s24, 1")
    e("s_add_u32 s16, s4, s25")
    e("s_addc_u32 s17, s5, 0")                 # SC base
    e("s_lshr_b32 s25, s24, 5")
    e("s_add_u32 s18, s16, s25")
    e("s_addc_u32 s19, s17, 0")                # D base

    # Wave's first row = r0 + wid * (N / 2)
    e("s_lshr_b32 s25, s11, 1")                # N / 2 (512)
    e("s_mul_i32 s25, s12, s25")               # wid * (N / 2)
    e("s_add_u32 s25, s14, s25")               # wave_row0

    # Advance Q, SC, D bases to wave_row0
    e("s_lshr_b32 s32, s10, 1")                # Q row stride = K / 2 (1024)
    e("s_mul_i32 s24, s25, s32")
    e("s_add_u32 s4, s4, s24")
    e("s_addc_u32 s5, s5, 0")
    e("s_lshr_b32 s33, s10, 5")                # SC row stride = K / 32 (64)
    e("s_mul_i32 s24, s25, s33")
    e("s_add_u32 s16, s16, s24")
    e("s_addc_u32 s17, s17, 0")
    e("s_lshr_b32 s34, s10, 7")                # D row stride = K / 128 (16)
    e("s_mul_i32 s24, s25, s34")
    e("s_add_u32 s18, s18, s24")
    e("s_addc_u32 s19, s19, 0")

    # Per-lane row offsets (lane16 = 0..15)
    e("v_mul_lo_u32 v4, v1, s32")              # v_qaddr
    e("v_mul_lo_u32 v5, v1, s33")              # v_scaddr
    e("v_mul_lo_u32 v6, v1, s34")              # v_daddr_base

    e("s_mov_b32 s21, 0")                      # sub-block index b = 0 .. (K/32)-1
    e("s_lshr_b32 s35, s10, 5")                # total sub-blocks = K / 32 (64)

    def unpack_iq4_16(high_nib: bool):
        for w in range(4):
            o0, o1 = 40 + 2 * w, 41 + 2 * w
            if high_nib:
                e(f"v_lshrrev_b32 v20, 4, v{24 + w}")
                e("v_and_b32 v20, s27, v20")
            else:
                e(f"v_and_b32 v20, s27, v{24 + w}")
            e("v_and_b32 v21, s28, v20")
            e("v_perm_b32 v22, v9, v8, v21")
            e("v_perm_b32 v23, v11, v10, v21")
            e("v_lshrrev_b32 v21, 3, v20")
            e("v_and_b32 v21, s29, v21")
            e("v_lshlrev_b32 v15, 8, v21")
            e("v_sub_nc_u32 v15, v15, v21")
            e("v_bfi_b32 v22, v15, v23, v22")
            e(f"v_cvt_f32_ubyte0 v{o0}, v22")
            e("v_cvt_f32_ubyte1 v15, v22")
            e(f"v_cvt_pk_rtz_f16_f32 v{o0}, v{o0}, v15")
            e(f"v_cvt_f32_ubyte2 v{o1}, v22")
            e("v_cvt_f32_ubyte3 v15, v22")
            e(f"v_cvt_pk_rtz_f16_f32 v{o1}, v{o1}, v15")
            e(f"v_pk_add_f16 v{o0}, v{o0}, s30")
            e(f"v_pk_add_f16 v{o1}, v{o1}, s30")

    lbl(".Lloop")
    e("s_lshr_b32 s36, s21, 3")
    e("s_lshl_b32 s36, s36, 1")                # (b >> 3) * 2
    e("v_add_nc_u32 v15, s36, v6")             # v_daddr_cur
    e("global_load_b128 v[16:19], v3, s[6:7] offset:0")
    e("global_load_b128 v[20:23], v3, s[6:7] offset:16")
    e("global_load_b128 v[24:27], v4, s[4:5]")
    e("global_load_i8 v13, v5, s[16:17]")
    e("global_load_u16 v14, v15, s[18:19]")
    e("v_add_nc_u32 v3, s31, v3")
    e("v_add_nc_u32 v4, 16, v4")
    e("v_add_nc_u32 v5, 1, v5")
    e("s_waitcnt vmcnt(3)")
    # Convert cooperative X (8 f32 -> 4 RNE f16x2) and stage in X_lds while W finishes loading!
    emit_rne_pack8(e, 16)
    e("ds_store_b128 v7, v[16:19]")
    e("s_waitcnt lgkmcnt(0) vmcnt(0)")
    e("s_barrier")

    # K_lo (k = 0..15): load X_lo from LDS, unpack W_lo, fire WMMA #1
    e("ds_load_b128 v[32:35], v12 offset:0")
    e("ds_load_b128 v[36:39], v12 offset:16")
    unpack_iq4_16(False)
    for r in range(48, 56):
        e(f"v_mov_b32 v{r}, 0")
    e("s_waitcnt lgkmcnt(0)")
    e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")

    # K_hi (k = 16..31): load X_hi from LDS, unpack W_hi, compute scale, fire WMMA #2
    e("ds_load_b128 v[32:35], v12 offset:32")
    e("ds_load_b128 v[36:39], v12 offset:48")
    unpack_iq4_16(True)
    e("v_cvt_f32_i32 v13, v13")
    e("v_cvt_f32_f16 v14, v14")
    e("v_mul_f32 v15, v13, v14")               # scale = sc * d
    e("s_waitcnt lgkmcnt(0)")
    e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")

    for i in range(8):
        e(f"v_fmac_f32 v{56 + i}, v15, v{48 + i}")

    e("s_barrier")
    e("s_add_u32 s21, s21, 1")
    e("s_cmp_lt_u32 s21, s35")
    e("s_cbranch_scc1 .Lloop")

    # ---------------- Fused SwiGLU epilogue via LDS [0..1023] ----------------
    # Wave 1 (Up) stores v[56:63] to LDS[i*128 + (v0 & 31)*4]; Wave 0 computes silu(G)*U and stores
    e("v_and_b32 v20, 31, v0")
    e("v_lshlrev_b32 v20, 2, v20")
    e("s_cmp_eq_u32 s12, 1")
    e("s_cbranch_scc0 .Lwait_up")
    for i in range(8):
        e(f"ds_store_b32 v20, v{56 + i} offset:{128 * i}")
    e("s_waitcnt lgkmcnt(0)")
    lbl(".Lwait_up")
    e("s_barrier")
    e("s_cmp_eq_u32 s12, 0")
    e("s_cbranch_scc0 .Ldone")
    for i in range(8):
        e(f"ds_load_b32 v{48 + i}, v20 offset:{128 * i}")
    e("s_mov_b32 s26, 0xbfb8aa3b")
    e("s_waitcnt lgkmcnt(0)")
    for i in range(8):
        g, u = 56 + i, 48 + i
        e(f"v_mul_f32 v21, s26, v{g}")
        e("v_exp_f32 v21, v21")
        e("s_waitcnt_depctr depctr_va_vdst(0)")
        e("v_add_f32 v21, 1.0, v21")
        e("v_rcp_f32 v21, v21")
        e("s_waitcnt_depctr depctr_va_vdst(0)")
        e(f"v_mul_f32 v{g}, v{g}, v21")
        e(f"v_mul_f32 v{g}, v{g}, v{u}")

    lbl(".Lzero_out")
    e("s_cmp_eq_u32 s12, 0")
    e("s_cbranch_scc0 .Ldone")
    e("v_add_nc_u32 v15, s14, v1")
    e("v_lshlrev_b32 v15, 2, v15")             # (r0 + lane16) * 4
    e("v_mov_b32 v20, v2")                     # tok = half16 (i=0)
    for i in range(8):
        e("v_cmp_lt_u32 vcc_lo, v20, s20")
        e("s_and_b32 exec_lo, exec_lo, vcc_lo")
        e("s_cbranch_execz .Ldone")
        e("v_add_nc_u32 v21, s43, v20")        # g = g0 + tok
        e("v_lshlrev_b32 v21, 11, v21")        # g * 2048 (m_gp_h)
        e("v_add_nc_u32 v21, v15, v21")
        e(f"global_store_b32 v21, v{56 + i}, s[8:9]")
        if i < 7:
            e("v_add_nc_u32 v20, 2, v20")

    lbl(".Ldone")
    e("s_endpgm")
    return "\n".join(lines) + "\n"


def gen_q4k_moe512_wmma() -> str:
    """Emit gemm_q4k_moe512_wmma_kernel.s: 16-token grouped Q4_K Down (N=2048, K=512).
    Workgroup: 64 threads (2 waves): Wave 0 = rows r0..r0+15, Wave 1 = rows r0+16..r0+31.
    Shared cooperative X staging + Xsum[16] in LDS (1344 B). Zero-centers q4 - 8 in exact f16.
    Grid: n_groups * 64 * 64 (64 WGs/group x 64 threads/WG = 2048 rows).
    VGPRs: 64, LDS: 1344 B, Kernarg: 32 B.
    """
    lines = [
        "// kd: name=gemm_q4k_moe512_wmma karg=32 lds=1344 vgprs=64 rsrc2=RSRC2_KARG_TGIDX",
        "// doc:   tools/gen_moe_wmma.py q4k512",
        "// doc: RDNA3 16-token WMMA grouped Q4_K Down projection (N=2048, K=512).",
        "// doc: 2 waves (64 threads)/WG: 32 output rows x 16 tokens; W_va==0 fast-zeros Y8.",
        "// doc: Grid = n_groups * 64 * 64, wg = 64, lds = 1344 B, 128-byte group descriptor.",
        "// doc: Kernarg (32 B): +0 desc_base, +8 x_base, +16 y_base, +24 K, +28 N.",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    # s[4:5]=desc_base, s[6:7]=x_base, s[8:9]=y_base, s10=K, s11=N
    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s12, v1")           # wid (0..1)
    e("s_lshr_b32 s13, s2, 6")                 # group_id = tgid_x / 64
    e("s_and_b32 s14, s2, 63")
    e("s_lshl_b32 s14, s14, 5")                # wg_row0 = (tgid_x % 64) * 32
    e("s_lshl_b32 s15, s12, 4")                # wid * 16
    e("s_add_u32 s14, s14, s15")               # wave_row0 = wg_row0 + wid*16 (0..2032)
    e("v_and_b32 v1, 15, v0")                  # lane16
    e("v_bfe_u32 v2, v0, 4, 1")                # half16

    # Cooperative X loader coordinates: x_tok = v0 >> 2 (0..15), x_col = v0 & 3 (0..3)
    e("v_lshrrev_b32 v20, 2, v0")              # x_tok
    e("v_and_b32 v21, 3, v0")                  # x_col
    e("s_movk_i32 s38, 80")
    e("v_mul_u32_u24 v7, s38, v20")
    e("v_lshlrev_b32 v22, 4, v21")
    e("v_add_nc_u32 v7, v7, v22")              # v7 = v_xlds_w
    e("v_mul_u32_u24 v12, s38, v1")            # v12 = v_xlds_r
    e("v_lshlrev_b32 v8, 2, v20")              # v8 = x_tok * 4 (Xsum write offset)
    e("v_lshlrev_b32 v9, 2, v2")               # v9 = half16 * 4 (Xsum read base)
    e("v_mov_b32 v10, v21")                    # save x_col in v10 for x_col==0 Xsum store

    for r in range(56, 64):
        e(f"v_mov_b32 v{r}, 0")

    e("s_mov_b32 s27, 0x0f0f0f0f")
    e("s_mov_b32 s30, 0xc800c800")             # -8.0f16 x 2 (zero-centers q4 in [-8, +7])
    e("s_movk_i32 s31, 128")                   # X advance per K=32 step
    e("s_mov_b32 s44, 0x477fe000")             # +65504.0f (FP16 max finite clamp)

    e("s_waitcnt lgkmcnt(0)")
    # Load 16-byte descriptor at desc_base + (group_id << 4)
    e("s_lshl_b32 s22, s13, 4")
    e("s_lshr_b32 s23, s13, 28")
    e("s_add_u32 s22, s4, s22")
    e("s_addc_u32 s23, s5, s23")
    e("s_load_b128 s[40:43], s[22:23], 0x0")   # s[40:41]=W_va, s42=count, s43=g0
    e("s_waitcnt lgkmcnt(0)")

    e("s_mov_b32 s20, s42")                    # count (1..16)
    e("s_sub_u32 s22, s20, 1")
    e("v_min_u32 v3, v20, s22")                # clamp x_tok to count-1
    e("v_add_nc_u32 v3, s43, v3")              # g = g0 + min(x_tok, count-1)
    e("v_lshlrev_b32 v3, 11, v3")              # DN x_off = g * 2048 (m_gp_h)
    e("v_lshlrev_b32 v22, 5, v21")             # x_col * 32
    e("v_add_nc_u32 v3, v3, v22")              # v3 = v_xaddr

    e("s_mov_b64 s[4:5], s[40:41]")            # W_va
    e("s_cmp_eq_u64 s[4:5], 0")
    e("s_cbranch_scc1 .Lstore")                # W_va == 0: fast-zero Y8 with v[56:63]=0!

    # Repacked Q4_K layout: Q (N*K/2), S (N*K/16), D (N*K/64)
    e("s_mul_i32 s24, s11, s10")
    e("s_lshr_b32 s25, s24, 1")
    e("s_add_u32 s16, s4, s25")
    e("s_addc_u32 s17, s5, 0")                 # S base
    e("s_lshr_b32 s25, s24, 4")
    e("s_add_u32 s18, s16, s25")
    e("s_addc_u32 s19, s17, 0")                # D base

    # Advance Q, S, D bases to wave_row0 (s14)
    e("s_lshr_b32 s32, s10, 1")                # Q row stride = K / 2 (256)
    e("s_mul_i32 s24, s14, s32")
    e("s_add_u32 s4, s4, s24")
    e("s_addc_u32 s5, s5, 0")
    e("s_lshr_b32 s33, s10, 4")                # S row stride = K / 16 (32)
    e("s_mul_i32 s24, s14, s33")
    e("s_add_u32 s16, s16, s24")
    e("s_addc_u32 s17, s17, 0")
    e("s_lshr_b32 s34, s10, 6")                # D row stride = K / 64 (8)
    e("s_mul_i32 s24, s14, s34")
    e("s_add_u32 s18, s18, s24")
    e("s_addc_u32 s19, s19, 0")

    e("v_mul_lo_u32 v4, v1, s32")              # v_qaddr
    e("v_mul_lo_u32 v5, v1, s33")              # v_saddr
    e("v_mul_lo_u32 v6, v1, s34")              # v_daddr_base

    e("s_mov_b32 s21, 0")                      # sub-block index b = 0 .. (K/32)-1
    e("s_lshr_b32 s35, s10, 5")                # total sub-blocks = K / 32 (16)

    def unpack_q4_16(high_nib: bool):
        for w in range(4):
            o0, o1 = 40 + 2 * w, 41 + 2 * w
            if high_nib:
                e(f"v_lshrrev_b32 v20, 4, v{24 + w}")
                e("v_and_b32 v20, s27, v20")
            else:
                e(f"v_and_b32 v20, s27, v{24 + w}")
            e(f"v_cvt_f32_ubyte0 v{o0}, v20")
            e("v_cvt_f32_ubyte1 v15, v20")
            e(f"v_cvt_pk_rtz_f16_f32 v{o0}, v{o0}, v15")
            e(f"v_cvt_f32_ubyte2 v{o1}, v20")
            e("v_cvt_f32_ubyte3 v15, v20")
            e(f"v_cvt_pk_rtz_f16_f32 v{o1}, v{o1}, v15")
            e(f"v_pk_add_f16 v{o0}, v{o0}, s30")
            e(f"v_pk_add_f16 v{o1}, v{o1}, s30")

    lbl(".Lloop")
    e("s_lshr_b32 s36, s21, 3")
    e("s_lshl_b32 s36, s36, 2")                # (b >> 3) * 4 (d | dmin)
    e("v_add_nc_u32 v15, s36, v6")
    e("global_load_b128 v[16:19], v3, s[6:7] offset:0")
    e("global_load_b128 v[20:23], v3, s[6:7] offset:16")
    e("global_load_b128 v[24:27], v4, s[4:5]")
    e("global_load_u16 v13, v5, s[16:17]")
    e("global_load_b32 v14, v15, s[18:19]")
    e("v_add_nc_u32 v3, s31, v3")
    e("v_add_nc_u32 v4, 16, v4")
    e("v_add_nc_u32 v5, 2, v5")
    e("s_waitcnt vmcnt(3)")

    # Clamp X (SwiGLU output) to [-65504, +65504] consistent across Xsum and FP16 WMMA
    for i in range(8):
        e(f"v_med3_f32 v{16 + i}, v{16 + i}, -s44, s44")
    # Exact f32 sum(X) across 4 threads per token -> LDS[1280 + x_tok*4]
    e("v_add_f32 v28, v16, v17")
    e("v_add_f32 v29, v18, v19")
    e("v_add_f32 v30, v20, v21")
    e("v_add_f32 v31, v22, v23")
    e("v_add_f32 v28, v28, v29")
    e("v_add_f32 v30, v30, v31")
    e("v_add_f32 v28, v28, v30")
    e("ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,2)")
    e("s_waitcnt lgkmcnt(0)")
    e("v_add_f32 v28, v28, v29")
    e("ds_swizzle_b32 v29, v28 offset:swizzle(SWAP,1)")
    e("s_waitcnt lgkmcnt(0)")
    e("v_add_f32 v28, v28, v29")
    # Convert already-clamped cooperative X -> RNE f16x2 & store to X_lds
    emit_rne_pack8(e, 16, clamp=False)
    e("ds_store_b128 v7, v[16:19]")
    e("v_cmp_eq_u32 vcc_lo, 0, v10")
    e("s_and_saveexec_b32 s37, vcc_lo")
    e("ds_store_b32 v8, v28 offset:1280")
    e("s_mov_b32 exec_lo, s37")
    e("s_waitcnt lgkmcnt(0) vmcnt(0)")
    e("s_barrier")

    # K_lo (k = 0..15)
    e("ds_load_b128 v[32:35], v12 offset:0")
    e("ds_load_b128 v[36:39], v12 offset:16")
    unpack_q4_16(False)
    for r in range(48, 56):
        e(f"v_mov_b32 v{r}, 0")
    e("s_waitcnt lgkmcnt(0)")
    e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")

    # K_hi (k = 16..31)
    e("ds_load_b128 v[32:35], v12 offset:32")
    e("ds_load_b128 v[36:39], v12 offset:48")
    unpack_q4_16(True)
    e("s_waitcnt lgkmcnt(0)")
    e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")

    # Load Xsum[2*i + half16] into v[32..39] & compute exact f32 dsc and (8*dsc - dmin*m)
    for i in range(8):
        e(f"ds_load_b32 v{32 + i}, v9 offset:{1280 + 8 * i}")
    e("v_cvt_f32_f16 v15, v14")                # d
    e("v_cvt_f32_ubyte0 v20, v13")             # sc
    e("v_mul_f32 v15, v15, v20")               # dsc = d * sc
    e("v_lshrrev_b32 v21, 16, v14")
    e("v_cvt_f32_f16 v21, v21")                # dmin
    e("v_cvt_f32_ubyte1 v22, v13")             # m
    e("v_mul_f32 v21, v21, v22")               # dmin * m
    e("v_mul_f32 v20, 0x41000000, v15")        # 8.0 * dsc
    e("v_sub_f32 v20, v20, v21")               # bias = 8*dsc - dmin*m
    e("s_waitcnt lgkmcnt(0)")
    for i in range(8):
        e(f"v_fmac_f32 v{56 + i}, v15, v{48 + i}")
        e(f"v_fmac_f32 v{56 + i}, v20, v{32 + i}")

    e("s_barrier")
    e("s_add_u32 s21, s21, 1")
    e("s_cmp_lt_u32 s21, s35")
    e("s_cbranch_scc1 .Lloop")

    # ---------------- Coalesced store to Y8[p[tok]][r0 + lane16] ----------------
    lbl(".Lstore")
    e("v_add_nc_u32 v15, s14, v1")
    e("v_lshlrev_b32 v15, 2, v15")             # (wave_row0 + lane16) * 4
    e("v_mov_b32 v20, v2")                     # tok = half16 (i=0)
    for i in range(8):
        e("v_cmp_lt_u32 vcc_lo, v20, s20")
        e("s_and_b32 exec_lo, exec_lo, vcc_lo")
        e("s_cbranch_execz .Ldone")
        e("v_add_nc_u32 v21, s43, v20")        # g = g0 + tok
        e("v_lshlrev_b32 v21, 13, v21")        # DN y_off = g * 8192 (m_gp_y)
        e("v_add_nc_u32 v21, v15, v21")
        e(f"global_store_b32 v21, v{56 + i}, s[8:9]")
        if i < 7:
            e("v_add_nc_u32 v20, 2, v20")

    lbl(".Ldone")
    e("s_endpgm")
    return "\n".join(lines) + "\n"


def emit_one(kind: str):
    gens = {
        "iq4xs": ("gemm_iq4xs_moe_wmma", gen_iq4xs_moe_wmma),
        "q4k512": ("gemm_q4k_moe512_wmma", gen_q4k_moe512_wmma),
    }
    name, fn = gens[kind]
    out_dir = HERE / "wmma"
    out_dir.mkdir(exist_ok=True)
    s_path = out_dir / f"{name}_kernel.s"
    inc_path = out_dir / f"{name}_kernel.inc"
    s_path.write_text(fn())
    inc_path.write_text(s_to_inc_rdna3(s_path))
    print(f"Wrote wmma/{s_path.name} and wmma/{inc_path.name}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for k in ("iq4xs", "q4k512"):
            emit_one(k)
    elif which in ("iq4xs", "q4k512"):
        emit_one(which)
    else:
        sys.exit(f"usage: {sys.argv[0]} [iq4xs|q4k512|all]")


if __name__ == "__main__":
    main()
