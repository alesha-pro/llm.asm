#!/usr/bin/env python3
"""gen_wmma.py - generate RDNA3 (gfx1100) Matrix Core (WMMA) prefill kernels for asm-llm-qwen4.

Usage:
  tools/gen_wmma.py q8     # wmma/gemm_q8_wmma_kernel.{s,inc}
  tools/gen_wmma.py q5k    # wmma/gemm_q5k_wmma_kernel.{s,inc}
  tools/gen_wmma.py hcup   # wmma/hcup_wmma_kernel.{s,inc}
  tools/gen_wmma.py f16    # wmma/gemm_f16_wmma_kernel.{s,inc}
  tools/gen_wmma.py bf16   # wmma/gemm_bf16_wmma_kernel.{s,inc}
  tools/gen_wmma.py all    # all five

Upgraded software-pipelined RDNA3 WMMA suite:
- gemm_q8_wmma:   64x64 8-wave K=128-coalesced software-pipelined Q8_0-SoA GEMM + fused Split-K
- gemm_q5k_wmma:  64x64 8-wave K=256-coalesced software-pipelined repacked Q5_K GEMM
- hcup_wmma:      64x32 8-wave ping-pong software-pipelined 4-stream Q6_K hyper-connection up
                  (byte-parallel exact q6-32 unpack, exact f32 d*sc, 64 WGs on 60 CUs)
- gemm_f16_wmma:  64x64 8-wave software-pipelined F16 GEMM + fused deterministic Split-K
- gemm_bf16_wmma: 64x64 8-wave software-pipelined BF16 GEMM + fused deterministic Split-K

Generates both the canonical `.s` reference and the NASM `.inc` using `rdna3.inc`
macros, verified byte-for-byte against `llvm-mc -mcpu=gfx1100` by verify_isa.sh.
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def src_rdna3(v):
    """9-bit source operand -> rdna3.inc spelling (GFX11: m0=125, null=124)."""
    if v >= 256:
        return f"V({v - 256})"
    named = {
        106: "R_VCC_LO",
        107: "R_VCC_HI",
        124: "R_NULL",
        125: "R_M0",
        126: "R_EXEC_LO",
        255: "LIT",
    }
    if v in named:
        return named[v]
    if 128 <= v <= 192:
        return f"IK({v - 128})"
    return str(v)


def sdst_rdna3(v):
    return {
        106: "R_VCC_LO",
        107: "R_VCC_HI",
        124: "R_NULL",
        125: "R_M0",
        126: "R_EXEC_LO",
    }.get(v, str(v))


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
        m = (
            m.replace("ds_load_2addr_", "ds_read2_", 1)
            .replace("ds_store_2addr_", "ds_write2_", 1)
            .replace("ds_load_", "ds_read_", 1)
            .replace("ds_store_", "ds_write_", 1)
        )
        m = re.sub(r"^ds_", "", m)
    elif prefix == "GLOBAL":
        if m == "global_atomic_add_u32":
            return "GLOBAL_ATOMIC_ADD"
        m = re.sub(r"^global_", "", m)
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
            sys.exit(f"gen_wmma: {n} is {self.defined[n]:#x} in rdna3.inc, llvm-mc says {value:#x}")
        return n

    def line(self, mnem, ops, b, label):
        d0 = int.from_bytes(b[0:4], "little")
        d1 = int.from_bytes(b[4:8], "little") if len(b) >= 8 else None
        top9, top7, top6 = d0 >> 23, d0 >> 25, d0 >> 26

        if top9 == 0x17F:  # SOPP (0xBF800000)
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

        if top9 == 0x17D:  # SOP1 (0xBE800000)
            s0 = d0 & 0xFF
            r = f"S_SOP1 {self.op('SOP1', mnem, (d0 >> 8) & 0xFF)}, {sdst_rdna3((d0 >> 16) & 0x7F)}, {src_rdna3(s0)}"
            return r, (d1 if s0 == 255 else None)

        if top9 == 0x17E:  # SOPC (0xBF000000)
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = f"S_SOPC {self.op('SOPC', mnem, (d0 >> 16) & 0x7F)}, {src_rdna3(s0)}, {src_rdna3(s1)}"
            return r, (d1 if 255 in (s0, s1) else None)

        if d0 >> 28 == 0xB:  # SOPK
            return (
                f"S_SOPK {self.op('SOPK', mnem, (d0 >> 23) & 0x1F)}, "
                f"{sdst_rdna3((d0 >> 16) & 0x7F)}, {d0 & 0xFFFF:#x}"
            ), None

        if d0 >> 30 == 2:  # SOP2 (0x80000000)
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = (
                f"S_SOP2 {self.op('SOP2', mnem, (d0 >> 23) & 0x7F)}, {sdst_rdna3((d0 >> 16) & 0x7F)}, "
                f"{src_rdna3(s0)}, {src_rdna3(s1)}"
            )
            return r, (d1 if 255 in (s0, s1) else None)

        if top6 == 0x3D:  # SMEM (0xF4000000)
            op = self.op("SMEM", mnem, (d0 >> 18) & 0x3F)
            sdst_n = (d0 >> 6) & 0x7F
            sbase = (d0 & 0x3F) * 2
            off = d1 & 0x1FFFFF
            soff = (d1 >> 25) & 0x7F
            if soff == 124:  # R_NULL
                return f"S_LOAD {op}, {sdst_n}, {sbase}, {off:#x}", None
            return f"S_LOAD_SO {op}, {sdst_n}, {sbase}, {soff}, {off:#x}", None

        if top7 == 0x3F:  # VOP1 (0x7E000000)
            s0 = d0 & 0x1FF
            r = f"V_VOP1 {self.op('VOP1', mnem, (d0 >> 9) & 0xFF)}, {(d0 >> 17) & 0xFF}, {src_rdna3(s0)}"
            return r, (d1 if s0 == 255 else None)

        if top7 == 0x3E:  # VOPC (0x7C000000)
            s0 = d0 & 0x1FF
            r = f"V_VOPC {self.op('VOPC', mnem, (d0 >> 17) & 0xFF)}, {src_rdna3(s0)}, {(d0 >> 9) & 0xFF}"
            return r, (d1 if s0 == 255 else None)

        if d0 >> 31 == 0:  # VOP2
            s0 = d0 & 0x1FF
            r = (
                f"V_VOP2 {self.op('VOP2', mnem, (d0 >> 25) & 0x3F)}, {(d0 >> 17) & 0xFF}, "
                f"{src_rdna3(s0)}, {(d0 >> 9) & 0xFF}"
            )
            return r, (d1 if s0 == 255 or len(b) == 8 else None)

        if top6 == 0x33:  # VOP3P (0xCC000000)
            op = self.op("VOP3P", mnem, (d0 >> 16) & 0x7F)
            vdst = d0 & 0xFF
            mods_hi = (d0 >> 8) & 0xFF
            s0, s1, s2 = d1 & 0x1FF, (d1 >> 9) & 0x1FF, (d1 >> 18) & 0x1FF
            mods_lo = (d1 >> 27) & 0x1F
            return (
                f"V_VOP3P {op}, {vdst}, {src_rdna3(s0)}, {src_rdna3(s1)}, "
                f"{src_rdna3(s2)}, {mods_hi:#x}, {mods_lo:#x}"
            ), None

        if top6 == 0x35:  # VOP3 (0xD4000000)
            op = self.op("VOP3", mnem, (d0 >> 16) & 0x3FF)
            s0, s1, s2 = d1 & 0x1FF, (d1 >> 9) & 0x1FF, (d1 >> 18) & 0x1FF
            return (
                f"V_VOP3 {op}, {d0 & 0xFF}, {src_rdna3(s0)}, {src_rdna3(s1)}, "
                f"{src_rdna3(s2)}, {(d0 >> 8) & 0xFF:#x}, {d1 >> 27:#x}"
            ), None

        if top6 == 0x36:  # DS (0xD8000000)
            op = self.op("DS", mnem, (d0 >> 18) & 0xFF)
            off = d0 & 0xFFFF
            addr = d1 & 0xFF
            data0 = (d1 >> 8) & 0xFF
            data1 = (d1 >> 16) & 0xFF
            vdst = (d1 >> 24) & 0xFF
            ml = mnem.lower()
            if ml.startswith(("ds_store_b", "ds_write_b")) and data1 == 0 and vdst == 0:
                return f"DS_WRITE {op}, {addr}, {data0}, {off:#x}", None
            if ml.startswith(("ds_load_b", "ds_read_b")) and data0 == 0 and data1 == 0:
                return f"DS_READ {op}, {vdst}, {addr}, {off:#x}", None
            return f"DS_OP {op}, {vdst}, {addr}, {data0}, {data1}, {off:#x}", None

        if top6 == 0x37:  # GLOBAL (0xDC000000)
            glc = (d0 >> 14) & 1
            dlc = (d0 >> 13) & 1
            op = self.op("GLOBAL", mnem, (d0 >> 18) & 0x3F)
            off = d0 & 0x1FFF
            off = off - 0x2000 if off & 0x1000 else off
            addr = d1 & 0xFF
            vdata = (d1 >> 8) & 0xFF
            saddr = (d1 >> 16) & 0x7F
            vdst = (d1 >> 24) & 0xFF
            ml = mnem.lower()
            if ml.startswith("global_atomic"):
                return f"G_ATOMIC_GLC {op}, {vdst}, {addr}, {vdata}, {saddr}, {off}", None
            if glc and dlc:
                suf = "_GLC_DLC"
            elif glc:
                suf = "_GLC"
            else:
                suf = ""
            if ml.startswith("global_store"):
                return f"G_STOREX{suf} {op}, {addr}, {vdata}, {saddr}, {off}", None
            return f"G_LOADX{suf} {op}, {vdst}, {addr}, {saddr}, {off}", None

        sys.exit(f"gen_wmma: unknown RDNA3 encoding {d0:#010x} for {mnem} {ops}")


def s_to_inc_rdna3(s_path: Path) -> str:
    text = s_path.read_text()
    kd = re.search(r"^//\s*kd:\s*(.*)$", text, re.M)
    if not kd:
        sys.exit("gen_wmma: missing '// kd: ...' header")
    kv = dict(x.split("=", 1) for x in kd.group(1).split())
    name = kv["name"]
    docs = re.findall(r"^//\s*doc:\s?(.*)$", text, re.M)

    mattr = "+wavefrontsize32"
    probe = subprocess.run(
        [
            "llvm-mc",
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1100",
            "-mattr=+wavefrontsize32,-real-true16",
            "-o",
            "/dev/null",
        ],
        input="\n",
        text=True,
        capture_output=True,
    )
    if probe.returncode == 0:
        mattr = "+wavefrontsize32,-real-true16"

    enc = subprocess.run(
        [
            "llvm-mc",
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1100",
            f"-mattr={mattr}",
            "-show-encoding",
            str(s_path),
        ],
        check=True,
        capture_output=True,
        text=True,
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
        sys.stderr.write("gen_wmma: add to rdna3.inc:\n")
        for n, v in sorted(tr.missing.items()):
            sys.stderr.write(f"%define {n:<28} {v:#04x}\n")
        sys.exit(1)
    vg = int(kv["vgprs"])
    if maxv + 1 > vg:
        sys.exit(f"gen_wmma: {name} uses v{maxv}, but kd says vgprs={vg}")
    rsrc2 = kv.get("rsrc2", "RSRC2_KARG_TGIDX")
    up = name.upper()
    out = [f"; {name}_kernel.inc - RDNA3 (gfx1100) Matrix Core (WMMA) kernel."]
    for d in docs:
        out.append(f";   {d}".rstrip())
    out.append(f"; Generated from {s_path.name} by tools/gen_wmma.py; verify_isa.sh checks the bytes.")
    out.append("")
    out.append(f"AMD_KD amd_{name}_kd, amd_{name}_code, {kv['karg']}, {kv['lds']}, RSRC1_GFX11({vg}), {rsrc2}")
    out.append(f"amd_{name}_code:")
    out.extend(body)
    out.append(f"amd_{name}_code_end:")
    out.append("    S_CODE_END_PAD")
    out.append(f"amd_{name}_end:")
    out.append(f"%define AMD_{up}_SIZE (amd_{name}_end - amd_{name}_kd)")
    return "\n".join(out) + "\n"


def emit_rne_pack8(e, base_v, s_clamp="s62"):
    """Clamp to finite FP16 range [-65504, +65504] then unbiased RNE f32->f16 pack."""
    for i in range(8):
        e(f"v_med3_f32 v{base_v + i}, v{base_v + i}, -{s_clamp}, {s_clamp}")
    for i in range(8):
        e(f"v_cvt_f16_f32 v{base_v + i}, v{base_v + i}")
    for i in range(4):
        e(f"v_pack_b32_f16 v{base_v + i}, v{base_v + 2 * i}, v{base_v + 2 * i + 1}")


def emit_bf16_rne_pack8(e, base_v, t0=28, t1=29, s_perm="s30", s_7fff="s31"):
    """Convert 8 f32s in v[base_v .. base_v+7] to 4 packed RNE bf16x2 in v[base_v .. base_v+3]."""
    for i in range(4):
        va, vb = base_v + 2 * i, base_v + 2 * i + 1
        e(f"v_bfe_u32 v{t0}, v{va}, 16, 1")
        e(f"v_add_nc_u32 v{t0}, {s_7fff}, v{t0}")
        e(f"v_add_nc_u32 v{va}, v{va}, v{t0}")
        e(f"v_bfe_u32 v{t1}, v{vb}, 16, 1")
        e(f"v_add_nc_u32 v{t1}, {s_7fff}, v{t1}")
        e(f"v_add_nc_u32 v{vb}, v{vb}, v{t1}")
        e(f"v_perm_b32 v{base_v + i}, v{vb}, v{va}, {s_perm}")


def emit_shr64(e, lo, hi, sh, dlo=52, dhi=53):
    e(f"s_lshr_b32 s{dlo}, s{lo}, {sh}")
    e(f"s_lshl_b32 s{dhi}, s{hi}, {32 - sh}")
    e(f"s_or_b32 s{dlo}, s{dlo}, s{dhi}")
    e(f"s_lshr_b32 s{dhi}, s{hi}, {sh}")


def emit_64x64_common_lds(e, w_stride_mode="b128"):
    """Set up 8-wave 64x64 tile & LDS coordinates (256 threads = 2 M-groups x 4 N-groups).
    LDS layout:
      X_lds    [0     .. 5119]  (64 x 80 B)
      W_lds    [5120  .. 10239] (64 x 80 B)
      Dpos_lds [10240 .. 10495] (64 x 4 B, Q8_0 / Q5_K)
      Mneg_lds [10496 .. 10751] (64 x 4 B, Q5_K)
      Xsum_lds [10752 .. 11007] (64 x 4 B, Q5_K)
    """
    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s21, v1")       # wid (0..7)
    e("s_lshr_b32 s22, s21, 2")            # w_m (0..1) -> 32 tokens/wave
    e("s_and_b32 s23, s21, 3")             # w_n (0..3) -> 16 rows/wave
    e("v_and_b32 v1, 15, v0")              # lane16 (0..15)
    e("v_bfe_u32 v2, v0, 4, 1")            # half16 (0..1)
    e("v_lshrrev_b32 v12, 2, v0")          # x_tok = w_row (0..63)
    e("v_and_b32 v13, 3, v0")              # x_col = w_col (0..3)

    for r in range(56, 72):
        e(f"v_mov_b32 v{r}, 0")            # OUT_A (v56..v63) + OUT_B (v64..v71)

    e("s_movk_i32 s38, 80")
    e("v_mul_u32_u24 v6, s38, v12")
    e("v_lshlrev_b32 v14, 4, v13")         # x_col * 16
    e("v_add_nc_u32 v6, v6, v14")          # v6 = v_xlds_w (0..5104)

    e("s_movk_i32 s39, 5120")
    if w_stride_mode == "b128":
        e("v_add_nc_u32 v7, s39, v6")      # v7 = v_wlds_w (5120 + w_row*80 + w_col*16)
    else:
        e("v_mul_u32_u24 v7, s38, v12")
        e("v_lshlrev_b32 v14, 3, v13")     # w_col * 8
        e("v_add_nc_u32 v7, v7, v14")
        e("v_add_nc_u32 v7, s39, v7")      # v7 = v_wlds_w (lo at +0, hi at +32)

    e("v_and_b32 v8, 63, v0")
    e("v_lshlrev_b32 v8, 2, v8")           # v8 = v_dlds_w (0..252, Waves 0..1)

    e("s_lshl_b32 s34, s22, 5")            # w_m * 32
    e("v_add_nc_u32 v9, s34, v1")
    e("v_mul_u32_u24 v9, s38, v9")         # v9 = v_xlds_r (Subtile a at +0, b at +1280)
    e("s_lshl_b32 s35, s23, 4")            # w_n * 16
    e("v_add_nc_u32 v10, s35, v1")
    e("v_lshlrev_b32 v11, 2, v10")         # v11 = (w_n*16 + lane16) * 4
    e("v_mul_u32_u24 v10, s38, v10")
    e("v_add_nc_u32 v10, s39, v10")        # v10 = v_wlds_r


def emit_sk_tile_decode(e):
    """Decode Split-K 56-byte kernarg tile coordinates after lgkmcnt(0).
    Kernarg map:
      s[4:5]=W0, s[6:7]=x, s[8:9]=y, s[10:11]=scratch
      s12=K, s13=N, s14=ntok, s15=x_stride, s16=y_stride, s17=m_shift|(sk_shift<<8)
    Outputs:
      s56=sk_shift, s57=m_shift, s58=sk_mask=(1<<sk_shift)-1, s59=sk_id, s60=tile_id
      s19=m0, s20=n0, s27=rem_n_max (0..63), s28=ntok_max, s54=k_iters, s61=k_start_iter
      v3=x_addr (already advanced by k_start_iter * 128 B)
    """
    e("s_lshr_b32 s56, s17, 8")            # s56 = sk_shift
    e("s_and_b32 s57, s17, 0xff")          # s57 = m_shift
    e("s_lshl_b32 s58, 1, s56")
    e("s_sub_u32 s58, s58, 1")             # s58 = sk_mask = split_k - 1
    e("s_and_b32 s59, s2, s58")            # s59 = sk_id (0..split_k-1)
    e("s_lshr_b32 s60, s2, s56")           # s60 = tile_id

    e("s_lshl_b32 s18, 1, s57")
    e("s_sub_u32 s18, s18, 1")             # m_mask
    e("s_and_b32 s19, s60, s18")
    e("s_lshl_b32 s19, s19, 6")            # s19 = m0
    e("s_cmp_lt_u32 s19, s14")
    e("s_cbranch_scc0 .Ldone")             # early-out for unused M-tiles (all splits agree!)
    e("s_lshr_b32 s20, s60, s57")
    e("s_lshl_b32 s20, s20, 6")            # s20 = n0

    e("s_sub_u32 s27, s13, s20")
    e("s_min_u32 s27, s27, 64")
    e("s_sub_u32 s27, s27, 1")             # s27 = rem_n_max (0..63)
    e("s_sub_u32 s28, s14, 1")             # s28 = ntok_max

    e("s_lshr_b32 s54, s12, 5")            # K / 32
    e("s_lshr_b32 s54, s54, s56")          # s54 = k_iters per split
    e("s_mul_i32 s61, s59, s54")           # s61 = k_start_iter (in units of 32 cols)

    e("v_add_nc_u32 v14, s19, v12")
    e("v_min_u32 v14, s28, v14")
    e("v_mul_lo_u32 v3, v14, s15")
    e("v_lshlrev_b32 v14, 5, v13")
    e("v_add_nc_u32 v3, v3, v14")
    e("s_lshl_b32 s24, s61, 7")            # k_start_iter * 128 B
    e("v_add_nc_u32 v3, s24, v3")          # v3 = x_addr


def emit_sk_epilogue_64x64(e, lbl):
    """Fused deterministic Split-K reduction + coalesced Y store for 64x64 WMMA tiles.
    Inputs:
      v[56:63]=OUT_A, v[64:71]=OUT_B, v0=tid, v1=lane16, v2=half16
      s[8:9]=y, s[10:11]=scratch, s13=N, s14=ntok, s16=y_stride
      s19=m0, s20=n0, s34=w_m*32, s35=w_n*16, s56=sk_shift, s58=sk_mask, s60=tile_id
    """
    lbl(".Lepilogue")
    e("s_cmp_eq_u32 s56, 0")
    e("s_cbranch_scc1 .Lepilogue_direct")

    # Store 16 floats/thread (4 x b128) to SBUF + 4096 + tgid * 16384 with GLC+DLC (GL2)
    e("s_lshl_b32 s26, s2, 14")
    e("s_add_u32 s26, s26, 4096")
    e("s_add_u32 s24, s10, s26")
    e("s_addc_u32 s25, s11, 0")

    e("s_movk_i32 s26, 4096")
    e("v_lshlrev_b32 v32, 4, v0")          # v0 * 16 B
    e("v_add_nc_u32 v33, s26, v32")        # + 4096
    e("v_add_nc_u32 v34, s26, v33")        # + 8192
    e("v_add_nc_u32 v35, s26, v34")        # + 12288

    e("global_store_b128 v32, v[56:59], s[24:25] glc dlc")
    e("global_store_b128 v33, v[60:63], s[24:25] glc dlc")
    e("global_store_b128 v34, v[64:67], s[24:25] glc dlc")
    e("global_store_b128 v35, v[68:71], s[24:25] glc dlc")
    e("s_waitcnt_vscnt null, 0x0")
    e("s_barrier")

    # Lane 0 of wave 0 increments counters[tile_id] in GL2
    e("v_cmp_eq_u32 vcc_lo, 0, v0")
    e("s_and_saveexec_b32 s27, vcc_lo")
    e("s_cbranch_execz .Lsk_not0")
    e("s_lshl_b32 s28, s60, 2")            # tile_id * 4
    e("v_mov_b32 v36, s28")
    e("v_mov_b32 v37, 1")
    e("global_atomic_add_u32 v38, v36, v37, s[10:11] glc")
    e("s_waitcnt vmcnt(0)")
    e("v_readfirstlane_b32 s28, v38")      # old count
    e("s_cmp_eq_u32 s28, s58")             # old == split_k - 1?
    e("s_cselect_b32 s28, 1, 0")
    e("v_mov_b32 v38, s28")
    e("v_mov_b32 v39, 0")
    e("ds_store_b32 v39, v38")             # broadcast via LDS[0]
    e("s_cmp_eq_u32 s28, 0")
    e("s_cbranch_scc1 .Lsk_not0")
    e("global_store_b32 v36, v39, s[10:11] glc dlc")  # reset counter to 0
    lbl(".Lsk_not0")
    e("s_mov_b32 exec_lo, s27")
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    e("v_mov_b32 v39, 0")
    e("ds_load_b32 v38, v39")
    e("s_waitcnt lgkmcnt(0)")
    e("v_readfirstlane_b32 s28, v38")
    e("s_cmp_eq_u32 s28, 0")
    e("s_cbranch_scc1 .Ldone")

    # Last WG: deterministic ordered reduction across splits 0 .. split_k - 1
    e("s_lshl_b32 s28, s60, s56")
    e("s_lshl_b32 s28, s28, 14")
    e("s_add_u32 s28, s28, 4096")
    e("s_add_u32 s24, s10, s28")
    e("s_addc_u32 s25, s11, 0")
    e("s_add_u32 s29, s58, 1")             # split_k (>= 2)
    e("s_movk_i32 s30, 16384")             # slot stride = 16 KiB

    # Load split 0 directly into v[56:71]
    e("global_load_b128 v[56:59], v32, s[24:25] glc dlc")
    e("global_load_b128 v[60:63], v33, s[24:25] glc dlc")
    e("global_load_b128 v[64:67], v34, s[24:25] glc dlc")
    e("global_load_b128 v[68:71], v35, s[24:25] glc dlc")
    e("s_add_u32 s24, s24, s30")
    e("s_addc_u32 s25, s25, 0")
    e("s_sub_u32 s29, s29, 1")
    e("s_waitcnt vmcnt(0)")

    lbl(".Lsk_red")
    e("global_load_b128 v[36:39], v32, s[24:25] glc dlc")
    e("global_load_b128 v[40:43], v33, s[24:25] glc dlc")
    e("global_load_b128 v[44:47], v34, s[24:25] glc dlc")
    e("global_load_b128 v[48:51], v35, s[24:25] glc dlc")
    e("s_add_u32 s24, s24, s30")
    e("s_addc_u32 s25, s25, 0")
    e("s_waitcnt vmcnt(0)")
    for i in range(16):
        e(f"v_add_f32 v{56 + i}, v{56 + i}, v{36 + i}")
    e("s_sub_u32 s29, s29, 1")
    e("s_cmp_lg_u32 s29, 0")
    e("s_cbranch_scc1 .Lsk_red")

    # Coalesced masked store of v[56:71] to Y[tok][row]
    lbl(".Lepilogue_direct")
    e("s_add_u32 s35, s20, s35")           # n0 + w_n*16
    e("v_add_nc_u32 v12, s35, v1")         # g_row
    e("v_cmp_lt_u32 vcc_lo, v12, s13")
    e("s_and_saveexec_b32 s36, vcc_lo")
    e("s_cbranch_execz .Ldone")

    e("s_add_u32 s34, s19, s34")           # m0 + w_m*32
    e("v_add_nc_u32 v13, s34, v2")         # g_tok for i=0
    e("v_mul_lo_u32 v14, v13, s16")        # g_tok * y_stride
    e("v_lshlrev_b32 v15, 2, v12")         # g_row * 4
    e("v_add_nc_u32 v14, v14, v15")
    e("s_lshl_b32 s37, s16, 1")            # 2 * y_stride

    for i in range(16):
        e("v_cmp_lt_u32 vcc_lo, v13, s14")
        e("s_and_b32 exec_lo, exec_lo, vcc_lo")
        e("s_cbranch_execz .Ldone")
        e(f"global_store_b32 v14, v{56 + i}, s[8:9]")
        if i < 15:
            e("v_add_nc_u32 v13, 2, v13")
            e("v_add_nc_u32 v14, s37, v14")

    lbl(".Ldone")
    e("s_endpgm")


# ============================================================================
# 1. Q8_0-SoA 64x64 Coalesced K=128 Software-Pipelined WMMA + Split-K (5 WGs/WGP)
# ============================================================================
def gen_q8_wmma() -> str:
    """Emit RDNA3 gemm_q8_wmma_kernel.s (64x64 tile, 8 waves=256 threads, 96 VGPRs, 23552 B LDS).
    Loads K=128 (4 Q8_0 blocks = ONE 100%-coalesced 128-B cache line of Q + 1x b64 of 4 f16 scales)
    per outer iteration, keeps LDS <= 23.5 KiB (5 WGs/WGP on 128 KiB LDS), uses inline-0 WMMA
    init (zero v_mov overhead), and fused single-dispatch deterministic Split-K reduction.
    """
    lines = [
        "// kd: name=gemm_q8_wmma karg=56 lds=23552 vgprs=96 rsrc2=RSRC2_KARG_TGIDX",
        "// doc:   tools/gen_wmma.py q8",
        "// doc:",
        "// doc: RDNA3 64x64 K=128-coalesced software-pipelined Matrix Core Q8_0-SoA GEMM",
        "// doc: with fused single-dispatch deterministic Split-K reduction (K % 128 == 0).",
        "// doc: Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.",
        "// doc: Launch: wg=256, lds=23552, grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256.",
        "// doc: Kernarg (56 B): +0 W0, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok,",
        "// doc:                 +44 x_stride, +48 y_stride, +52 packed (m_shift | (sk_shift << 8)).",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("s_load_b128 s[12:15], s[0:1], 0x20")
    e("s_load_b64 s[16:17], s[0:1], 0x30")

    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s21, v1")       # wid (0..7)
    e("s_lshr_b32 s22, s21, 2")            # w_m (0..1) -> 32 tokens/wave
    e("s_and_b32 s23, s21, 3")             # w_n (0..3) -> 16 rows/wave
    e("v_and_b32 v1, 15, v0")              # lane16 (0..15)
    e("v_bfe_u32 v2, v0, 4, 1")            # half16 (0..1)
    e("v_lshrrev_b32 v12, 2, v0")          # x_tok = w_row (0..63)
    e("v_and_b32 v13, 3, v0")              # x_col = w_blk (0..3)

    for r in range(56, 72):
        e(f"v_mov_b32 v{r}, 0")            # OUT_A (v56..63) + OUT_B (v64..71)

    # LDS layout (23552 B = 23.0 KiB -> 5 WGs/WGP):
    #   X_lds    [0     .. 5119]  (64 x 80 B)
    #   W_lds    [5120  .. 22527] (64 x 272 B: 128 f16s + 16 B pad)
    #   Dpos_lds [22528 .. 23551] (4 blocks x 64 rows x 4 B, transposed)
    e("s_movk_i32 s38, 80")
    e("v_mul_u32_u24 v6, s38, v12")
    e("v_lshlrev_b32 v14, 4, v13")
    e("v_add_nc_u32 v6, v6, v14")          # v6 = v_xlds_w (0..5104)

    e("s_movk_i32 s39, 5120")
    e("s_movk_i32 s40, 272")
    e("v_mul_u32_u24 v7, s40, v12")
    e("v_lshlrev_b32 v14, 6, v13")
    e("v_add_nc_u32 v7, v7, v14")
    e("v_add_nc_u32 v7, s39, v7")          # v7 = v_wlds_w (5120 + w_row*272 + w_blk*64)

    e("v_and_b32 v8, 63, v0")
    e("v_lshlrev_b32 v8, 2, v8")           # v8 = v_dlds_w (0..252, Waves 0..1)

    e("s_lshl_b32 s34, s22, 5")            # w_m * 32
    e("v_add_nc_u32 v9, s34, v1")
    e("v_mul_u32_u24 v9, s38, v9")         # v9 = v_xlds_r (Subtile a at +0, b at +1280)
    e("s_lshl_b32 s35, s23, 4")            # w_n * 16
    e("v_add_nc_u32 v10, s35, v1")
    e("v_lshlrev_b32 v11, 2, v10")         # v11 = (w_n*16 + lane16) * 4
    e("v_mul_u32_u24 v10, s40, v10")
    e("v_add_nc_u32 v10, s39, v10")        # v10 = v_wlds_r (5120 + row*272)

    e("s_mov_b32 s30, 0x80808080")
    e("s_mov_b32 s31, 0xd800d800")         # (-128.0f16, -128.0f16)
    e("s_movk_i32 s33, 128")
    e("s_mov_b32 s62, 0x477fe000")         # +65504.0f (FP16 max finite clamp)
    e("s_waitcnt lgkmcnt(0)")

    # Decode Split-K tile coords (K=128 outer steps)
    e("s_lshr_b32 s56, s17, 8")
    e("s_and_b32 s57, s17, 0xff")
    e("s_lshl_b32 s58, 1, s56")
    e("s_sub_u32 s58, s58, 1")
    e("s_and_b32 s59, s2, s58")
    e("s_lshr_b32 s60, s2, s56")

    e("s_lshl_b32 s18, 1, s57")
    e("s_sub_u32 s18, s18, 1")
    e("s_and_b32 s19, s60, s18")
    e("s_lshl_b32 s19, s19, 6")
    e("s_cmp_lt_u32 s19, s14")
    e("s_cbranch_scc0 .Ldone")
    e("s_lshr_b32 s20, s60, s57")
    e("s_lshl_b32 s20, s20, 6")

    e("s_sub_u32 s27, s13, s20")
    e("s_min_u32 s27, s27, 64")
    e("s_sub_u32 s27, s27, 1")
    e("s_sub_u32 s28, s14, 1")

    e("s_lshr_b32 s54, s12, 7")            # K / 128
    e("s_lshr_b32 s54, s54, s56")
    e("s_mul_i32 s61, s59, s54")

    e("v_add_nc_u32 v14, s19, v12")
    e("v_min_u32 v14, s28, v14")
    e("v_mul_lo_u32 v3, v14, s15")
    e("v_lshlrev_b32 v14, 5, v13")
    e("v_add_nc_u32 v3, v3, v14")
    e("s_lshl_b32 s24, s61, 9")
    e("v_add_nc_u32 v3, s24, v3")

    e("s_mul_i32 s24, s13, s12")
    e("s_mul_hi_u32 s25, s13, s12")
    e("s_add_u32 s46, s4, s24")
    e("s_addc_u32 s47, s5, s25")
    e("s_mul_i32 s24, s20, s12")
    e("s_mul_hi_u32 s25, s20, s12")
    e("s_add_u32 s44, s4, s24")
    e("s_addc_u32 s45, s5, s25")
    e("s_lshr_b32 s26, s12, 4")
    e("s_mul_i32 s24, s20, s26")
    e("s_mul_hi_u32 s25, s20, s26")
    e("s_add_u32 s46, s46, s24")
    e("s_addc_u32 s47, s47, s25")

    e("v_min_u32 v14, s27, v12")
    e("v_mul_lo_u32 v4, v14, s12")
    e("v_lshlrev_b32 v14, 5, v13")
    e("v_add_nc_u32 v4, v4, v14")
    e("s_lshl_b32 s24, s61, 7")
    e("v_add_nc_u32 v4, s24, v4")

    e("v_and_b32 v14, 63, v0")
    e("v_min_u32 v14, s27, v14")
    e("v_mul_lo_u32 v5, v14, s26")
    e("s_lshl_b32 s24, s61, 3")
    e("v_add_nc_u32 v5, s24, v5")

    e("s_mov_b32 s29, 0")

    def emit_x_load():
        e("global_load_b128 v[16:19], v3, s[6:7] offset:0")
        e("global_load_b128 v[20:23], v3, s[6:7] offset:16")
        e("v_add_nc_u32 v3, s33, v3")

    def emit_qw_load(tag):
        e("global_load_b128 v[24:27], v4, s[44:45] offset:0")
        e("global_load_b128 v[28:31], v4, s[44:45] offset:16")
        e("s_cmp_lt_u32 s21, 2")
        e(f"s_cbranch_scc0 .Lno_dl_{tag}")
        e("global_load_b64 v[80:81], v5, s[46:47]")
        lbl(f".Lno_dl_{tag}")
        e("v_add_nc_u32 v4, s33, v4")
        e("v_add_nc_u32 v5, 8, v5")

    def emit_4wmma_blk(blk):
        wo = blk * 64
        do = 22528 + blk * 256
        e(f"ds_load_b128 v[40:43], v10 offset:{wo + 0}")
        e(f"ds_load_b128 v[44:47], v10 offset:{wo + 16}")
        e("ds_load_b128 v[32:35], v9 offset:0")
        e("ds_load_b128 v[36:39], v9 offset:16")
        e("ds_load_b128 v[88:91], v9 offset:1280")
        e("ds_load_b128 v[92:95], v9 offset:1296")
        e(f"ds_load_b32 v14, v11 offset:{do}")
        e("s_waitcnt lgkmcnt(0)")
        e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0")
        e("v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0")

        e(f"ds_load_b128 v[40:43], v10 offset:{wo + 32}")
        e(f"ds_load_b128 v[44:47], v10 offset:{wo + 48}")
        e("ds_load_b128 v[32:35], v9 offset:32")
        e("ds_load_b128 v[36:39], v9 offset:48")
        e("ds_load_b128 v[88:91], v9 offset:1312")
        e("ds_load_b128 v[92:95], v9 offset:1328")
        e("s_waitcnt lgkmcnt(0)")
        e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")
        e("v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]")

        for i in range(8):
            e(f"v_fmac_f32 v{56 + i}, v14, v{48 + i}")
            e(f"v_fmac_f32 v{64 + i}, v14, v{72 + i}")

    emit_x_load()
    emit_qw_load("pro")

    lbl(".Lloop")
    e("s_waitcnt vmcnt(0)")

    # Store X_0 -> X_lds
    emit_rne_pack8(e, 16)
    e("ds_store_b128 v6, v[16:19]")

    # Unpack 32 i8 weights/thread -> W_lds
    for j in range(4):
        ra, rb = 24 + 2 * j, 25 + 2 * j
        e(f"v_xor_b32 v{ra}, s30, v{ra}")
        e(f"v_xor_b32 v{rb}, s30, v{rb}")
        e(f"v_cvt_f32_ubyte0 v32, v{ra}")
        e(f"v_cvt_f32_ubyte1 v33, v{ra}")
        e(f"v_cvt_f32_ubyte2 v34, v{ra}")
        e(f"v_cvt_f32_ubyte3 v35, v{ra}")
        e("v_cvt_pk_rtz_f16_f32 v32, v32, v33")
        e("v_cvt_pk_rtz_f16_f32 v33, v34, v35")
        e(f"v_cvt_f32_ubyte0 v34, v{rb}")
        e(f"v_cvt_f32_ubyte1 v35, v{rb}")
        e(f"v_cvt_f32_ubyte2 v36, v{rb}")
        e(f"v_cvt_f32_ubyte3 v37, v{rb}")
        e("v_cvt_pk_rtz_f16_f32 v34, v34, v35")
        e("v_cvt_pk_rtz_f16_f32 v35, v36, v37")
        e("v_pk_add_f16 v32, v32, s31")
        e("v_pk_add_f16 v33, v33, s31")
        e("v_pk_add_f16 v34, v34, s31")
        e("v_pk_add_f16 v35, v35, s31")
        e(f"ds_store_b128 v7, v[32:35] offset:{j * 16}")

    # Waves 0..1 unpack all 4 f16 scales -> Dpos_lds[0..3]
    e("s_cmp_lt_u32 s21, 2")
    e("s_cbranch_scc0 .Lno_dstore")
    e("v_cvt_f32_f16 v32, v80")
    e("v_lshrrev_b32 v33, 16, v80")
    e("v_cvt_f32_f16 v33, v33")
    e("v_cvt_f32_f16 v34, v81")
    e("v_lshrrev_b32 v35, 16, v81")
    e("v_cvt_f32_f16 v35, v35")
    e("ds_store_b32 v8, v32 offset:22528")
    e("ds_store_b32 v8, v33 offset:22784")
    e("ds_store_b32 v8, v34 offset:23040")
    e("ds_store_b32 v8, v35 offset:23296")
    lbl(".Lno_dstore")

    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    # Block 0: prefetch X_1 overlapped with 4 WMMAs
    emit_x_load()
    emit_4wmma_blk(0)
    e("s_barrier")

    # Blocks 1 & 2: wait X, stage -> X_lds, prefetch next X overlapped with 4 WMMAs
    for blk in (1, 2):
        e("s_waitcnt vmcnt(0)")
        emit_rne_pack8(e, 16)
        e("ds_store_b128 v6, v[16:19]")
        e("s_waitcnt lgkmcnt(0)")
        e("s_barrier")
        emit_x_load()
        emit_4wmma_blk(blk)
        e("s_barrier")

    # Block 3: wait X_3, stage -> X_lds, prefetch NEXT K=128 if more iters, run 4 WMMAs
    e("s_waitcnt vmcnt(0)")
    emit_rne_pack8(e, 16)
    e("ds_store_b128 v6, v[16:19]")
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    e("s_add_u32 s29, s29, 1")
    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lno_pf")
    emit_x_load()
    emit_qw_load("nxt")
    lbl(".Lno_pf")

    emit_4wmma_blk(3)

    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lepilogue")
    e("s_barrier")
    e("s_branch .Lloop")

    emit_sk_epilogue_64x64(e, lbl)
    return "\n".join(lines) + "\n"


# ============================================================================
# 2. Q5_K 64x64 8-Wave K=256-Coalesced Sequential 2-Pass WMMA (5 WGs/WGP!)
# ============================================================================
def gen_q5k_wmma() -> str:
    """Emit RDNA3 gemm_q5k_wmma_kernel.s (64x64 tile, 8 waves=256 threads, 96 VGPRs, 24832 B LDS).
    - 100%-coalesced K=256 super-block fetch: 2x b128 Q (two 64-B halves = 128-B cache line/row),
      2x b32 QH (two 16-B halves = 32 B/row), 2x u16 S (two 8-B halves = 16 B/row), b32 D (L1
      broadcast across 4 threads/row) with ZERO branch divergence.
    - 2-pass sequential K=128 LDS staging (sbs 0..3 then sbs 4..7) preserves exact 0..7 FP32
      accumulation order and sequential X prefetching while keeping LDS at 24832 B (5 WGs/WGP!).
    """
    lines = [
        "// kd: name=gemm_q5k_wmma karg=48 lds=24832 vgprs=96 rsrc2=RSRC2_KARG_TGIDX",
        "// doc:   tools/gen_wmma.py q5k",
        "// doc:",
        "// doc: RDNA3 64x64 8-wave K=256-coalesced software-pipelined repacked Q5_K GEMM.",
        "// doc: Contiguous repacked W layout: [Q (NK/2) | QH (NK/8) | S (NK/16) | D (NK/64)].",
        "// doc: Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64 tokens x 64 rows.",
        "// doc: Launch: wg=256, lds=24832, grid = (((N + 63) >> 6) << m_shift) * 256.",
        "// doc: Kernarg (48 B): +0 W0, +8 x, +16 y, +24 K, +28 N, +32 ntok, +36 m_shift,",
        "// doc:                 +40 x_stride, +44 y_stride.",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("s_load_b128 s[12:15], s[0:1], 0x20")

    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s21, v1")       # wid (0..7)
    e("s_lshr_b32 s22, s21, 2")            # w_m (0..1) -> 32 tokens/wave
    e("s_and_b32 s23, s21, 3")             # w_n (0..3) -> 16 rows/wave
    e("v_and_b32 v1, 15, v0")              # lane16 (0..15)
    e("v_bfe_u32 v2, v0, 4, 1")            # half16 (0..1)
    e("v_lshrrev_b32 v30, 2, v0")          # row64 = x_tok = w_row (0..63)
    e("v_and_b32 v13, 3, v0")              # grp4  = x_col = w_grp (0..3)

    for r in range(56, 72):
        e(f"v_mov_b32 v{r}, 0")            # OUT_A (v56..63) + OUT_B (v64..71)

    # LDS layout (24832 B = 24.25 KiB -> 5 WGs/WGP):
    #   X_lds    [0     .. 5119]  (64 x 80 B)
    #   W_lds    [5120  .. 22527] (64 x 272 B: 4 slots x 64 B + 16 B pad)
    #   Dpos_lds [22528 .. 23551] (4 slots x 64 rows x 4 B)
    #   Mneg_lds [23552 .. 24575] (4 slots x 64 rows x 4 B)
    #   Xsum_lds [24576 .. 24831] (64 x 4 B)
    e("s_movk_i32 s38, 80")
    e("v_mul_u32_u24 v6, s38, v30")
    e("v_lshlrev_b32 v14, 4, v13")
    e("v_add_nc_u32 v6, v6, v14")          # v6 = v_xlds_w (0..5104)

    e("s_movk_i32 s39, 5120")
    e("s_movk_i32 s40, 272")
    e("v_mul_u32_u24 v7, s40, v30")
    e("v_lshlrev_b32 v14, 6, v13")
    e("v_add_nc_u32 v7, v7, v14")
    e("v_add_nc_u32 v7, s39, v7")          # v7 = v_wlds_w (5120 + row64*272 + grp4*64)

    e("v_lshlrev_b32 v8, 8, v13")          # grp4 * 256
    e("v_lshlrev_b32 v81, 2, v30")         # v81 = row64 * 4 (also v_xsum_w!)
    e("v_add_nc_u32 v8, v8, v81")          # v8 = grp4*256 + row64*4 (Dpos +22528, Mneg +23552)

    e("s_lshl_b32 s34, s22, 5")            # w_m * 32
    e("v_add_nc_u32 v9, s34, v1")
    e("v_mul_u32_u24 v9, s38, v9")         # v9 = v_xlds_r (Subtile A +0, B +1280)
    e("s_lshl_b32 s35, s23, 4")            # w_n * 16
    e("v_add_nc_u32 v10, s35, v1")
    e("v_lshlrev_b32 v11, 2, v10")         # v11 = (w_n*16 + lane16) * 4
    e("v_mul_u32_u24 v10, s40, v10")
    e("v_add_nc_u32 v10, s39, v10")        # v10 = v_wlds_r (5120 + row*272)

    e("s_movk_i32 s41, 24576")
    e("v_add_nc_u32 v80, s34, v2")
    e("v_lshlrev_b32 v80, 2, v80")
    e("v_add_nc_u32 v80, s41, v80")        # v80 = 24576 + (w_m*32 + half16)*4

    e("s_mov_b32 s30, 0x0f0f0f0f")
    e("s_mov_b32 s31, 0x10101010")
    e("s_mov_b32 s32, 0x80000000")
    e("s_movk_i32 s33, 128")
    e("s_mov_b32 s42, 0xcc00cc00")         # (-16.0f16, -16.0f16)
    e("s_mov_b32 s43, 0x41800000")         # 16.0f32
    e("s_movk_i32 s56, 1024")              # 256 floats/super-block
    e("s_mov_b32 s62, 0x477fe000")         # +65504.0f (FP16 max finite clamp)
    e("s_waitcnt lgkmcnt(0)")

    # Decode tile coords: 64x64
    e("s_lshl_b32 s18, 1, s13")
    e("s_sub_u32 s18, s18, 1")
    e("s_and_b32 s19, s2, s18")
    e("s_lshl_b32 s19, s19, 6")            # m0
    e("s_cmp_lt_u32 s19, s12")
    e("s_cbranch_scc0 .Ldone")
    e("s_lshr_b32 s20, s2, s13")
    e("s_lshl_b32 s20, s20, 6")            # n0

    e("s_sub_u32 s27, s11, s20")
    e("s_min_u32 s27, s27, 64")
    e("s_sub_u32 s27, s27, 1")
    e("s_sub_u32 s28, s12, 1")

    # X addr (v3)
    e("v_add_nc_u32 v14, s19, v30")
    e("v_min_u32 v14, s28, v14")
    e("v_mul_lo_u32 v3, v14, s14")
    e("v_lshlrev_b32 v14, 5, v13")
    e("v_add_nc_u32 v3, v3, v14")

    # Contiguous repacked Q5_K pointers: [Q | QH | S | D]
    e("s_mul_i32 s24, s11, s10")
    e("s_mul_hi_u32 s25, s11, s10")
    e("s_mov_b64 s[44:45], s[4:5]")
    emit_shr64(e, 24, 25, 1)
    e("s_add_u32 s46, s44, s52")
    e("s_addc_u32 s47, s45, s53")
    emit_shr64(e, 24, 25, 3)
    e("s_add_u32 s48, s46, s52")
    e("s_addc_u32 s49, s47, s53")
    emit_shr64(e, 24, 25, 4)
    e("s_add_u32 s50, s48, s52")
    e("s_addc_u32 s51, s49, s53")

    for base_lo, sh in ((44, 1), (46, 3), (48, 4), (50, 6)):
        e(f"s_lshr_b32 s26, s10, {sh}")
        e("s_mul_i32 s52, s20, s26")
        e("s_mul_hi_u32 s53, s20, s26")
        e(f"s_add_u32 s{base_lo}, s{base_lo}, s52")
        e(f"s_addc_u32 s{base_lo + 1}, s{base_lo + 1}, s53")

    # Coalesced sequential per-thread offsets: row64 (v30), grp4 (v13)
    # Pass 1 handles sbs 0..3 (+0), Pass 2 handles sbs 4..7 (+64 Q, +16 QH, +8 S)
    e("v_min_u32 v14, s27, v30")
    e("s_lshr_b32 s26, s10, 1")
    e("v_mul_lo_u32 v4, v14, s26")
    e("v_lshlrev_b32 v15, 4, v13")         # grp4 * 16 B (sbs 0..3 at +0, sbs 4..7 at +64)
    e("v_add_nc_u32 v4, v4, v15")          # v4 = q_addr
    e("s_lshr_b32 s26, s10, 3")
    e("v_mul_lo_u32 v5, v14, s26")
    e("v_lshlrev_b32 v15, 2, v13")         # grp4 * 4 B (sbs 0..3 at +0, sbs 4..7 at +16)
    e("v_add_nc_u32 v5, v5, v15")          # v5 = qh_addr
    e("s_lshr_b32 s26, s10, 4")
    e("v_mul_lo_u32 v12, v14, s26")
    e("v_lshlrev_b32 v15, 1, v13")         # grp4 * 2 B (sbs 0..3 at +0, sbs 4..7 at +8)
    e("v_add_nc_u32 v12, v12, v15")        # v12 = s_addr
    e("s_lshr_b32 s26, s10, 6")
    e("v_mul_lo_u32 v84, v14, s26")        # v84 = d_addr

    e("s_mov_b32 s29, 0")
    e("s_lshr_b32 s54, s10, 8")            # K / 256

    def emit_x_load(sb_off):
        e(f"global_load_b128 v[16:19], v3, s[6:7] offset:{sb_off}")
        e(f"global_load_b128 v[20:23], v3, s[6:7] offset:{sb_off + 16}")

    def emit_w_load():
        e("global_load_b128 v[24:27], v4, s[44:45] offset:0")
        e("global_load_b128 v[28:31], v4, s[44:45] offset:64")
        e("global_load_b32 v82, v5, s[46:47] offset:0")
        e("global_load_b32 v83, v5, s[46:47] offset:16")
        e("global_load_u16 v85, v12, s[48:49] offset:0")
        e("global_load_u16 v87, v12, s[48:49] offset:8")
        e("global_load_b32 v86, v84, s[50:51]")
        e("v_add_nc_u32 v4, s33, v4")
        e("v_add_nc_u32 v5, 32, v5")
        e("v_add_nc_u32 v12, 16, v12")
        e("v_add_nc_u32 v84, 4, v84")

    def emit_x_stage():
        # Clamp X to [-65504, +65504] (consistent across Xsum and FP16 WMMA)
        for i in range(8):
            e(f"v_med3_f32 v{16 + i}, v{16 + i}, -s62, s62")
        # Scratch uses v[32:35] only (preserves v[24:31] Q_even/Q_odd!)
        e("v_add_f32 v32, v16, v17")
        e("v_add_f32 v33, v18, v19")
        e("v_add_f32 v34, v20, v21")
        e("v_add_f32 v35, v22, v23")
        e("v_add_f32 v32, v32, v33")
        e("v_add_f32 v34, v34, v35")
        e("v_add_f32 v32, v32, v34")
        e("ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,1)")
        for i in range(4):
            e(f"v_cvt_f16_f32 v{16 + i}, v{16 + i}")
        e("s_waitcnt lgkmcnt(0)")
        e("v_add_f32 v32, v32, v33")
        e("ds_swizzle_b32 v33, v32 offset:swizzle(SWAP,2)")
        for i in range(4, 8):
            e(f"v_cvt_f16_f32 v{16 + i}, v{16 + i}")
        e("s_waitcnt lgkmcnt(0)")
        e("v_add_f32 v32, v32, v33")
        e("v_cmp_eq_u32 vcc_lo, 0, v13")
        e("s_and_saveexec_b32 s55, vcc_lo")
        e("ds_store_b32 v81, v32 offset:24576")
        e("s_mov_b32 exec_lo, s55")
        for i in range(4):
            e(f"v_pack_b32_f16 v{16 + i}, v{16 + 2 * i}, v{16 + 2 * i + 1}")
        e("ds_store_b128 v6, v[16:19]")

    def emit_unpack_half(q_base, qh_reg, s_reg):
        # Unpack 32 weights/thread from v[q_base..q_base+3] + qh_reg -> W_lds (4 slots x 64 B)
        # Scratch uses v[32:39] only (preserves Pass 2 v[28:31], v83, v87 during Pass 1!)
        for pair in range(2):
            for k in range(2):
                col = 2 * pair + k
                o0, o1 = 32 + 2 * k, 33 + 2 * k
                e(f"v_and_b32 v36, s30, v{q_base + col}")
                e(f"v_lshlrev_b32 v37, {4 - col}, v{qh_reg}")
                e("v_and_or_b32 v36, v37, s31, v36")
                e(f"v_cvt_f32_ubyte0 v{o0}, v36")
                e(f"v_cvt_f32_ubyte1 v{o1}, v36")
                e("v_cvt_f32_ubyte2 v38, v36")
                e("v_cvt_f32_ubyte3 v39, v36")
                e(f"v_cvt_pk_rtz_f16_f32 v{o0}, v{o0}, v{o1}")
                e(f"v_cvt_pk_rtz_f16_f32 v{o1}, v38, v39")
                e(f"v_pk_add_f16 v{o0}, v{o0}, s42")
                e(f"v_pk_add_f16 v{o1}, v{o1}, s42")
            e(f"ds_store_b128 v7, v[32:35] offset:{pair * 16}")

        for pair in range(2):
            for k in range(2):
                col = 2 * pair + k
                o0, o1 = 32 + 2 * k, 33 + 2 * k
                e(f"v_lshrrev_b32 v36, 4, v{q_base + col}")
                e("v_and_b32 v36, s30, v36")
                if col == 0:
                    e(f"v_and_or_b32 v36, v{qh_reg}, s31, v36")
                else:
                    e(f"v_lshrrev_b32 v37, {col}, v{qh_reg}")
                    e("v_and_or_b32 v36, v37, s31, v36")
                e(f"v_cvt_f32_ubyte0 v{o0}, v36")
                e(f"v_cvt_f32_ubyte1 v{o1}, v36")
                e("v_cvt_f32_ubyte2 v38, v36")
                e("v_cvt_f32_ubyte3 v39, v36")
                e(f"v_cvt_pk_rtz_f16_f32 v{o0}, v{o0}, v{o1}")
                e(f"v_cvt_pk_rtz_f16_f32 v{o1}, v38, v39")
                e(f"v_pk_add_f16 v{o0}, v{o0}, s42")
                e(f"v_pk_add_f16 v{o1}, v{o1}, s42")
            e(f"ds_store_b128 v7, v[32:35] offset:{32 + pair * 16}")

        # All 256 threads unpack Dpos & Mneg in parallel (zero branch divergence!)
        e("v_cvt_f32_f16 v36, v86")
        e("v_lshrrev_b32 v37, 16, v86")
        e("v_cvt_f32_f16 v37, v37")
        e(f"v_cvt_f32_ubyte0 v38, v{s_reg}")
        e("v_mul_f32 v38, v36, v38")
        e("ds_store_b32 v8, v38 offset:22528")
        e(f"v_cvt_f32_ubyte1 v39, v{s_reg}")
        e("v_mul_f32 v39, v37, v39")
        e("v_xor_b32 v39, s32, v39")
        e("v_fmac_f32 v39, s43, v38")
        e("ds_store_b32 v8, v39 offset:23552")

    def emit_4wmma_slot(slot):
        wo = slot * 64
        do_d = 22528 + slot * 256
        do_m = 23552 + slot * 256
        e(f"ds_load_b128 v[40:43], v10 offset:{wo + 0}")
        e(f"ds_load_b128 v[44:47], v10 offset:{wo + 16}")
        e("ds_load_b128 v[32:35], v9 offset:0")
        e("ds_load_b128 v[36:39], v9 offset:16")
        e("ds_load_b128 v[88:91], v9 offset:1280")
        e("ds_load_b128 v[92:95], v9 offset:1296")
        e(f"ds_load_b32 v14, v11 offset:{do_d}")
        e(f"ds_load_b32 v15, v11 offset:{do_m}")
        e("s_waitcnt lgkmcnt(0)")
        e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0")
        e("v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], 0")

        e(f"ds_load_b128 v[40:43], v10 offset:{wo + 32}")
        e(f"ds_load_b128 v[44:47], v10 offset:{wo + 48}")
        e("ds_load_b128 v[32:35], v9 offset:32")
        e("ds_load_b128 v[36:39], v9 offset:48")
        e("ds_load_b128 v[88:91], v9 offset:1312")
        e("ds_load_b128 v[92:95], v9 offset:1328")
        e("s_waitcnt lgkmcnt(0)")
        e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], v[48:55]")
        e("v_wmma_f32_16x16x16_f16 v[72:79], v[88:95], v[40:47], v[72:79]")

        for i in range(4):
            e(f"ds_load_2addr_b32 v[{32 + 2 * i}:{33 + 2 * i}], v80 offset0:{4 * i} offset1:{4 * i + 2}")
        for i in range(4):
            e(f"ds_load_2addr_b32 v[{88 + 2 * i}:{89 + 2 * i}], v80 offset0:{16 + 4 * i} offset1:{18 + 4 * i}")
        for i in range(8):
            e(f"v_fmac_f32 v{56 + i}, v14, v{48 + i}")
            e(f"v_fmac_f32 v{64 + i}, v14, v{72 + i}")
        e("s_waitcnt lgkmcnt(0)")
        for i in range(8):
            e(f"v_fmac_f32 v{56 + i}, v15, v{32 + i}")
            e(f"v_fmac_f32 v{64 + i}, v15, v{88 + i}")

    # Prologue: prefetch X_0 + full K=256 super-block
    emit_x_load(0)
    emit_w_load()

    lbl(".Lloop")
    e("s_waitcnt vmcnt(0)")

    # -------- Pass 1: sub-blocks 0, 1, 2, 3 --------
    emit_x_stage()
    emit_unpack_half(24, 82, 85)
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    emit_x_load(128)
    emit_4wmma_slot(0)
    e("s_barrier")

    for slot, next_off in ((1, 256), (2, 384), (3, 512)):
        e("s_waitcnt vmcnt(0)")
        emit_x_stage()
        e("s_waitcnt lgkmcnt(0)")
        e("s_barrier")
        emit_x_load(next_off)
        emit_4wmma_slot(slot)
        e("s_barrier")

    # -------- Pass 2: sub-blocks 4, 5, 6, 7 --------
    e("s_waitcnt vmcnt(0)")
    emit_x_stage()
    emit_unpack_half(28, 83, 87)
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    emit_x_load(640)
    emit_4wmma_slot(0)
    e("s_barrier")

    for slot, next_off in ((1, 768), (2, 896)):
        e("s_waitcnt vmcnt(0)")
        emit_x_stage()
        e("s_waitcnt lgkmcnt(0)")
        e("s_barrier")
        emit_x_load(next_off)
        emit_4wmma_slot(slot)
        e("s_barrier")

    # Slot 3 (sb 7): prefetch NEXT K=256 super-block overlapped with 4 WMMAs!
    e("s_waitcnt vmcnt(0)")
    emit_x_stage()
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    e("s_add_u32 s29, s29, 1")
    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lno_pf")
    e("v_add_nc_u32 v3, s56, v3")
    emit_x_load(0)
    emit_w_load()
    lbl(".Lno_pf")

    emit_4wmma_slot(3)

    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lepilogue")
    e("s_barrier")
    e("s_branch .Lloop")

    # Coalesced masked store of OUT_A (v56..63) + OUT_B (v64..71) to Y[tok][row]
    lbl(".Lepilogue")
    e("s_add_u32 s35, s20, s35")
    e("v_add_nc_u32 v12, s35, v1")
    e("v_cmp_lt_u32 vcc_lo, v12, s11")
    e("s_and_saveexec_b32 s36, vcc_lo")
    e("s_cbranch_execz .Ldone")

    e("s_add_u32 s34, s19, s34")
    e("v_add_nc_u32 v13, s34, v2")
    e("v_mul_lo_u32 v14, v13, s15")
    e("v_lshlrev_b32 v15, 2, v12")
    e("v_add_nc_u32 v14, v14, v15")
    e("s_lshl_b32 s37, s15, 1")

    for i in range(16):
        e("v_cmp_lt_u32 vcc_lo, v13, s12")
        e("s_and_b32 exec_lo, exec_lo, vcc_lo")
        e("s_cbranch_execz .Ldone")
        e(f"global_store_b32 v14, v{56 + i}, s[8:9]")
        if i < 15:
            e("v_add_nc_u32 v13, 2, v13")
            e("v_add_nc_u32 v14, s37, v14")

    lbl(".Ldone")
    e("s_endpgm")
    return "\n".join(lines) + "\n"


# ============================================================================
# 3. HCUP 64x32 8-Wave Ping-Pong W_lds Software-Pipelined WMMA (40 KiB LDS!)
# ============================================================================
def gen_hcup_wmma() -> str:
    """Emit RDNA3 hcup_wmma_kernel.s (64x32 tile, 8 waves=256 threads, 72 VGPRs, 40960 B LDS).
    Ping-pong W_lds0/W_lds1 cuts barriers from 63 -> 35 across all 4 streams!
    """
    lines = [
        "// kd: name=hcup_wmma karg=64 lds=40960 vgprs=72 rsrc2=RSRC2_KARG_TGIDX",
        "// doc:   tools/gen_wmma.py hcup",
        "// doc:",
        "// doc: RDNA3 64x32 8-wave ping-pong software-pipelined Matrix Core hyper-connection up",
        "// doc: (Q6_K, K=256, 4 streams fused, 4-weight/thread byte-parallel q6-32 unpack, exact f32 d*sc).",
        "// doc:   h_t[k] = silu(s_in * li_t[k]), k < 256 (staged once in H_lds[64][256] for all 4 streams)",
        "// doc:   g_{t,s}[i] = U[s*2048 + i] . h_t,  s < 4, i < 2048",
        "// doc:   out_t[i] = s_out * sum_s xn_t[s*2048 + i] * sigmoid(g_{t,s}[i])",
        "// doc:",
        "// doc: Launch: workgroup 256, lds 40960, grid = (64 << m_shift) * 256, m_shift=ceil_log2(ceil(ntok/64)).",
        "// doc: Kernarg (60 B): +0 U, +8 li, +16 xn, +24 out, +32 s_in, +36 s_out,",
        "// doc:                 +40 li_stride, +44 xn_stride, +48 out_stride, +52 ntok, +56 m_shift.",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("s_load_b128 s[12:15], s[0:1], 0x20")
    e("s_load_b128 s[16:19], s[0:1], 0x30")

    e("v_lshrrev_b32 v1, 5, v0")
    e("v_readfirstlane_b32 s21, v1")
    e("s_lshr_b32 s22, s21, 1")
    e("s_and_b32 s23, s21, 1")
    e("v_and_b32 v1, 15, v0")
    e("v_bfe_u32 v2, v0, 4, 1")
    e("v_lshrrev_b32 v12, 2, v0")
    e("v_and_b32 v13, 3, v0")
    e("v_lshrrev_b32 v28, 3, v0")
    e("v_bfe_u32 v29, v0, 2, 1")

    for r in range(56, 64):
        e(f"v_mov_b32 v{r}, 0")

    # LDS layout (40960 B = 40 KiB -> 3 WGs/WGP):
    #   H_lds  [0     .. 33791] (64 x 528 B)
    #   W_lds0 [33792 .. 36351] (32 x 80 B, even grps 0, 2)
    #   W_lds1 [36352 .. 38911] (32 x 80 B, odd grps 1, 3)
    #   Sc_lds [38912 .. 40959] (16 sub-blocks x 32 rows x 4 B)
    e("s_movk_i32 s38, 528")
    e("v_mul_u32_u24 v6, s38, v12")
    e("v_lshlrev_b32 v14, 4, v13")
    e("v_add_nc_u32 v6, v6, v14")

    e("s_movk_i32 s39, 80")
    e("v_mul_u32_u24 v7, s39, v28")
    e("v_add_nc_u32 v7, v7, v14")
    e("v_lshlrev_b32 v14, 3, v29")
    e("v_add_nc_u32 v7, v7, v14")
    e("s_mov_b32 s40, 33792")
    e("v_add_nc_u32 v7, s40, v7")          # v7 = v_wlds_w (buf0: +0, buf1: +2560)

    e("v_and_b32 v8, 31, v0")
    e("v_lshlrev_b32 v8, 2, v8")
    e("s_lshl_b32 s24, s21, 9")
    e("v_add_nc_u32 v8, s24, v8")          # v8 = wid*512 + (tid&31)*4 (Sc_lds at +38912)

    e("s_lshl_b32 s34, s22, 4")
    e("v_add_nc_u32 v9, s34, v1")
    e("v_mul_u32_u24 v9, s38, v9")
    e("s_lshl_b32 s35, s23, 4")
    e("v_add_nc_u32 v10, s35, v1")
    e("v_lshlrev_b32 v11, 2, v10")
    e("v_mul_u32_u24 v10, s39, v10")
    e("v_add_nc_u32 v10, s40, v10")        # v10 = v_wlds_r (buf0: +0, buf1: +2560)

    e("s_mov_b32 s30, 0xbfb8aa3b")
    e("s_movk_i32 s32, 128")
    e("s_movk_i32 s33, 224")
    e("s_mov_b32 s45, 0x0f0f0f0f")
    e("s_mov_b32 s46, 0x30303030")
    e("s_mov_b32 s47, 0xd000d000")
    e("s_mov_b32 s62, 0x477fe000")         # +65504.0f (FP16 max finite clamp)

    e("s_waitcnt lgkmcnt(0)")

    e("s_lshl_b32 s24, 1, s18")
    e("s_sub_u32 s24, s24, 1")
    e("s_and_b32 s19, s2, s24")
    e("s_lshl_b32 s19, s19, 6")
    e("s_cmp_lt_u32 s19, s17")
    e("s_cbranch_scc0 .Ldone")
    e("s_lshr_b32 s20, s2, s18")
    e("s_lshl_b32 s20, s20, 5")
    e("s_sub_u32 s28, s17, 1")

    e("s_mul_i32 s24, s20, s33")
    e("s_add_u32 s4, s4, s24")
    e("s_addc_u32 s5, s5, 0")

    # ---------------- Phase 1: 1-pass 256-thread silu(s_in * li) -> H_lds[64][256] ----------------
    e("v_add_nc_u32 v14, s19, v12")
    e("v_min_u32 v14, s28, v14")
    e("v_mul_lo_u32 v3, v14, s14")
    e("v_lshlrev_b32 v15, 5, v13")
    e("v_add_nc_u32 v3, v3, v15")

    e("global_load_b128 v[16:19], v3, s[6:7] offset:0")
    e("global_load_b128 v[20:23], v3, s[6:7] offset:16")
    e("v_add_nc_u32 v3, s32, v3")
    e("s_mov_b32 s29, 8")
    e("s_waitcnt vmcnt(0)")
    lbl(".Lpre_h")
    e("s_cmp_gt_u32 s29, 1")
    e("s_cbranch_scc0 .Lpre_h_nopf")
    e("global_load_b128 v[24:27], v3, s[6:7] offset:0")
    e("global_load_b128 v[32:35], v3, s[6:7] offset:16")
    e("v_add_nc_u32 v3, s32, v3")
    lbl(".Lpre_h_nopf")
    for i in range(8):
        vr = 16 + i
        e(f"v_mul_f32 v{vr}, s12, v{vr}")
        e(f"v_mul_f32 v36, s30, v{vr}")
        e("v_exp_f32 v36, v36")
        e("s_waitcnt_depctr depctr_va_vdst(0)")
        e("v_add_f32 v36, 1.0, v36")
        e("v_rcp_f32 v36, v36")
        e("s_waitcnt_depctr depctr_va_vdst(0)")
        e(f"v_mul_f32 v{vr}, v{vr}, v36")
    emit_rne_pack8(e, 16)
    e("ds_store_b128 v6, v[16:19]")
    e("v_add_nc_u32 v6, 64, v6")
    e("s_sub_u32 s29, s29, 1")
    e("s_cmp_eq_u32 s29, 0")
    e("s_cbranch_scc1 .Lpre_h_done")
    e("s_waitcnt vmcnt(0)")
    for i in range(4):
        e(f"v_mov_b32 v{16 + i}, v{24 + i}")
        e(f"v_mov_b32 v{20 + i}, v{32 + i}")
    e("s_branch .Lpre_h")
    lbl(".Lpre_h_done")
    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    e("v_mul_u32_u24 v4, s33, v28")
    e("v_lshlrev_b32 v14, 3, v13")
    e("v_add_nc_u32 v4, v4, v14")
    e("v_lshlrev_b32 v14, 2, v29")
    e("v_add_nc_u32 v4, v4, v14")
    e("v_and_b32 v14, 31, v0")
    e("v_mul_u32_u24 v12, s33, v14")
    e("s_lshl_b32 s24, s21, 2")
    e("v_add_nc_u32 v5, s24, v12")
    e("s_add_u32 s42, s20, s35")
    e("v_add_nc_u32 v6, s42, v1")
    e("v_lshlrev_b32 v6, 2, v6")
    e("s_add_u32 s36, s19, s34")
    e("s_mov_b32 s43, 458752")
    e("s_movk_i32 s44, 8192")

    # ---------------- Phase 2: loop s = 0..3 streams ----------------
    e("s_mov_b32 s27, 0")
    lbl(".Lstream")
    e("global_load_b32 v16, v4, s[4:5] offset:0")
    e("global_load_b32 v17, v4, s[4:5] offset:32")
    e("global_load_b32 v18, v4, s[4:5] offset:128")
    e("s_cmp_lt_u32 s21, 4")
    e("s_cbranch_scc0 .Lno_sc_ld")
    e("global_load_b32 v19, v5, s[4:5] offset:192")
    e("global_load_u16 v20, v12, s[4:5] offset:208")
    lbl(".Lno_sc_ld")

    for r in range(64, 72):
        e(f"v_mov_b32 v{r}, 0")

    e("s_waitcnt vmcnt(0)")

    e("s_cmp_lt_u32 s21, 4")
    e("s_cbranch_scc0 .Lno_sc_st")
    e("v_cvt_f32_f16 v20, v20")
    for b in range(4):
        e(f"v_bfe_i32 v21, v19, {b * 8}, 8")
        e("v_cvt_f32_i32 v21, v21")
        e("v_mul_f32 v21, v20, v21")
        e(f"ds_store_b32 v8, v21 offset:{38912 + b * 128}")
    lbl(".Lno_sc_st")

    for half in range(2):
        if half == 1:
            e("s_waitcnt vmcnt(0)")
        for grp in range(4):
            wb = (grp & 1) * 2560
            ql_r = 16 if (grp in (0, 2)) else 17
            ql_shift = 0 if grp < 2 else 4
            qh_shift = grp * 2
            sb_lo = half * 8 + grp * 2
            sb_hi = sb_lo + 1
            h_off = (half * 4 + grp) * 64

            if ql_shift == 0:
                e(f"v_and_b32 v22, s45, v{ql_r}")
            else:
                e(f"v_lshrrev_b32 v22, 4, v{ql_r}")
                e("v_and_b32 v22, s45, v22")
            if qh_shift == 0:
                e("v_lshlrev_b32 v23, 4, v18")
                qh_src = "v23"
            elif qh_shift == 2:
                e("v_lshlrev_b32 v23, 2, v18")
                qh_src = "v23"
            elif qh_shift == 4:
                qh_src = "v18"
            else:
                e("v_lshrrev_b32 v23, 2, v18")
                qh_src = "v23"
            e(f"v_and_or_b32 v22, {qh_src}, s46, v22")
            e("v_cvt_f32_ubyte0 v28, v22")
            e("v_cvt_f32_ubyte1 v29, v22")
            e("v_cvt_f32_ubyte2 v24, v22")
            e("v_cvt_f32_ubyte3 v25, v22")
            e("v_cvt_pk_rtz_f16_f32 v28, v28, v29")
            e("v_cvt_pk_rtz_f16_f32 v29, v24, v25")
            e("v_pk_add_f16 v28, v28, s47")
            e("v_pk_add_f16 v29, v29, s47")
            e(f"ds_store_b64 v7, v[28:29] offset:{wb}")
            e("s_waitcnt lgkmcnt(0)")
            e("s_barrier")

            if half == 0 and grp == 3:
                e("global_load_b32 v16, v4, s[4:5] offset:64")
                e("global_load_b32 v17, v4, s[4:5] offset:96")
                e("global_load_b32 v18, v4, s[4:5] offset:160")
            elif half == 1 and grp == 3:
                e("v_add_nc_u32 v3, s36, v2")
                for i in range(8):
                    e("v_min_u32 v32, s28, v3")
                    e("v_mul_lo_u32 v32, v32, s15")
                    e("v_add_nc_u32 v32, v32, v6")
                    e(f"global_load_b32 v{16 + i}, v32, s[8:9]")
                    if i < 7:
                        e("v_add_nc_u32 v3, 2, v3")

            e(f"ds_load_b128 v[40:43], v10 offset:{wb + 0}")
            e(f"ds_load_b128 v[44:47], v10 offset:{wb + 16}")
            e(f"ds_load_b128 v[32:35], v9 offset:{h_off + 0}")
            e(f"ds_load_b128 v[36:39], v9 offset:{h_off + 16}")
            e(f"ds_load_b32 v14, v11 offset:{38912 + sb_lo * 128}")
            e(f"ds_load_b32 v15, v11 offset:{38912 + sb_hi * 128}")
            e("s_waitcnt lgkmcnt(0)")
            e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0")

            e(f"ds_load_b128 v[40:43], v10 offset:{wb + 32}")
            e(f"ds_load_b128 v[44:47], v10 offset:{wb + 48}")
            e(f"ds_load_b128 v[32:35], v9 offset:{h_off + 32}")
            e(f"ds_load_b128 v[36:39], v9 offset:{h_off + 48}")
            for i in range(8):
                e(f"v_fmac_f32 v{64 + i}, v14, v{48 + i}")
            e("s_waitcnt lgkmcnt(0)")
            e("v_wmma_f32_16x16x16_f16 v[48:55], v[32:39], v[40:47], 0")
            for i in range(8):
                e(f"v_fmac_f32 v{64 + i}, v15, v{48 + i}")
            # Ping-pong W_lds0/W_lds1 eliminates ALL 7 intra-stream trailing barriers!

    for i in range(8):
        gr = 64 + i
        e(f"v_mul_f32 v{gr}, s30, v{gr}")
    for i in range(8):
        gr = 64 + i
        e(f"v_exp_f32 v{gr}, v{gr}")
    e("s_waitcnt_depctr depctr_va_vdst(0)")
    for i in range(8):
        gr = 64 + i
        e(f"v_add_f32 v{gr}, 1.0, v{gr}")
    for i in range(8):
        gr = 64 + i
        e(f"v_rcp_f32 v{gr}, v{gr}")
    e("s_waitcnt_depctr depctr_va_vdst(0)")
    e("s_waitcnt vmcnt(0)")
    for i in range(8):
        e(f"v_fmac_f32 v{56 + i}, v{16 + i}, v{64 + i}")

    e("s_add_u32 s4, s4, s43")
    e("s_addc_u32 s5, s5, 0")
    e("s_add_u32 s8, s8, s44")
    e("s_addc_u32 s9, s9, 0")
    e("s_add_u32 s27, s27, 1")
    e("s_cmp_lt_u32 s27, 4")
    e("s_cbranch_scc0 .Lphase3")
    e("s_barrier")
    e("s_branch .Lstream")

    lbl(".Lphase3")
    for i in range(8):
        e(f"v_mul_f32 v{56 + i}, s13, v{56 + i}")
    e("v_add_nc_u32 v13, s36, v2")
    e("v_mul_lo_u32 v14, v13, s16")
    e("v_add_nc_u32 v14, v14, v6")
    e("s_lshl_b32 s37, s16, 1")

    for i in range(8):
        e("v_cmp_lt_u32 vcc_lo, v13, s17")
        e("s_and_b32 exec_lo, exec_lo, vcc_lo")
        e("s_cbranch_execz .Ldone")
        e(f"global_store_b32 v14, v{56 + i}, s[10:11]")
        if i < 7:
            e("v_add_nc_u32 v13, 2, v13")
            e("v_add_nc_u32 v14, s37, v14")

    lbl(".Ldone")
    e("s_endpgm")
    return "\n".join(lines) + "\n"


# ============================================================================
# 4 & 5. F16 / BF16 64x64 Software-Pipelined WMMA + Fused Deterministic Split-K
# ============================================================================
def gen_f16_bf16_wmma(is_bf16: bool) -> str:
    """Emit RDNA3 64x64 8-wave software-pipelined F16 or BF16 WMMA with fused Split-K.
    Workgroup: 256 threads (8 wave32s, 2 M-groups x 4 N-groups) = 64x64 tile.
    LDS: 10240 B (X_lds 5120 + W_lds 5120). VGPRs: 80 (accumulates directly into OUT_A/OUT_B!).
    Kernarg (56 B, identical to gemm_q8_wmma):
      +0 W, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok, +44 x_stride, +48 y_stride, +52 packed
    """
    name = "gemm_bf16_wmma" if is_bf16 else "gemm_f16_wmma"
    dtype = "BF16" if is_bf16 else "F16"
    wmma_op = "v_wmma_f32_16x16x16_bf16" if is_bf16 else "v_wmma_f32_16x16x16_f16"
    lines = [
        f"// kd: name={name} karg=56 lds=10240 vgprs=80 rsrc2=RSRC2_KARG_TGIDX",
        f"// doc:   tools/gen_wmma.py {'bf16' if is_bf16 else 'f16'}",
        "// doc:",
        f"// doc: RDNA3 64x64 software-pipelined Matrix Core ({wmma_op}) {dtype} GEMM",
        "// doc: with fused single-dispatch deterministic Split-K reduction.",
        "// doc: Workgroup: 256 threads (8 wave32s) = 64x64 tile, 10240 B LDS, 80 VGPRs.",
        "// doc: Launch: wg=256, lds=10240, grid = (((N + 63) >> 6) << (m_shift + sk_shift)) * 256.",
        "// doc: Kernarg (56 B): +0 W, +8 x, +16 y, +24 scratch, +32 K, +36 N, +40 ntok,",
        "// doc:                 +44 x_stride, +48 y_stride, +52 packed (m_shift | (sk_shift << 8)).",
    ]
    e = lambda s: lines.append("  " + s)
    lbl = lambda s: lines.append(s + ":")

    e("s_load_b256 s[4:11], s[0:1], 0x0")
    e("s_load_b128 s[12:15], s[0:1], 0x20")
    e("s_load_b64 s[16:17], s[0:1], 0x30")

    emit_64x64_common_lds(e, w_stride_mode="b128")
    if is_bf16:
        e("s_mov_b32 s30, 0x07060302")
        e("s_mov_b32 s31, 0x7fff")
    else:
        e("s_mov_b32 s62, 0x477fe000")     # +65504.0f (FP16 max finite clamp)
    e("s_movk_i32 s33, 128")
    e("s_waitcnt lgkmcnt(0)")

    emit_sk_tile_decode(e)

    # Advance W base by 64-bit n0 * (K * 2)
    e("s_lshl_b32 s26, s12, 1")            # row_bytes = K * 2
    e("s_mul_i32 s24, s20, s26")
    e("s_mul_hi_u32 s25, s20, s26")
    e("s_add_u32 s4, s4, s24")
    e("s_addc_u32 s5, s5, s25")

    e("v_min_u32 v14, s27, v12")
    e("v_mul_lo_u32 v4, v14, s26")
    e("v_lshlrev_b32 v14, 4, v13")         # w_col * 16 B (8 f16/bf16 weights!)
    e("v_add_nc_u32 v4, v4, v14")
    e("s_lshl_b32 s24, s61, 6")            # k_start_iter * 64 B
    e("v_add_nc_u32 v4, s24, v4")          # v4 = w_addr

    e("s_mov_b32 s29, 0")

    def emit_loads():
        e("global_load_b128 v[16:19], v3, s[6:7] offset:0")
        e("global_load_b128 v[20:23], v3, s[6:7] offset:16")
        e("global_load_b128 v[24:27], v4, s[4:5] offset:0")
        e("v_add_nc_u32 v3, s33, v3")
        e("v_add_nc_u32 v4, 64, v4")

    emit_loads()

    lbl(".Lloop")
    e("s_waitcnt vmcnt(0)")

    # Direct native W store to W_lds (zero unpack!) + RNE X conversion to X_lds
    e("ds_store_b128 v7, v[24:27]")
    if is_bf16:
        emit_bf16_rne_pack8(e, 16)
    else:
        emit_rne_pack8(e, 16)
    e("ds_store_b128 v6, v[16:19]")

    e("s_waitcnt lgkmcnt(0)")
    e("s_barrier")

    e("s_add_u32 s29, s29, 1")
    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lno_pf")
    emit_loads()
    lbl(".Lno_pf")

    # K-half 0 (k=0..15): accumulate directly into OUT_A (v56..63) & OUT_B (v64..71)!
    e("ds_load_b128 v[40:43], v10 offset:0")
    e("ds_load_b128 v[44:47], v10 offset:16")
    e("ds_load_b128 v[32:35], v9 offset:0")
    e("ds_load_b128 v[36:39], v9 offset:16")
    e("ds_load_b128 v[72:75], v9 offset:1280")
    e("ds_load_b128 v[76:79], v9 offset:1296")
    e("s_waitcnt lgkmcnt(0)")
    e(f"{wmma_op} v[56:63], v[32:39], v[40:47], v[56:63]")
    e(f"{wmma_op} v[64:71], v[72:79], v[40:47], v[64:71]")

    # K-half 1 (k=16..31)
    e("ds_load_b128 v[40:43], v10 offset:32")
    e("ds_load_b128 v[44:47], v10 offset:48")
    e("ds_load_b128 v[32:35], v9 offset:32")
    e("ds_load_b128 v[36:39], v9 offset:48")
    e("ds_load_b128 v[72:75], v9 offset:1312")
    e("ds_load_b128 v[76:79], v9 offset:1328")
    e("s_waitcnt lgkmcnt(0)")
    e(f"{wmma_op} v[56:63], v[32:39], v[40:47], v[56:63]")
    e(f"{wmma_op} v[64:71], v[72:79], v[40:47], v[64:71]")

    e("s_cmp_lt_u32 s29, s54")
    e("s_cbranch_scc0 .Lepilogue")
    e("s_barrier")
    e("s_branch .Lloop")

    emit_sk_epilogue_64x64(e, lbl)
    return "\n".join(lines) + "\n"


def emit_one(kind: str):
    gens = {
        "q8": ("gemm_q8_wmma", gen_q8_wmma),
        "q5k": ("gemm_q5k_wmma", gen_q5k_wmma),
        "hcup": ("hcup_wmma", gen_hcup_wmma),
        "f16": ("gemm_f16_wmma", lambda: gen_f16_bf16_wmma(False)),
        "bf16": ("gemm_bf16_wmma", lambda: gen_f16_bf16_wmma(True)),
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
    all_kinds = ("q8", "q5k", "hcup", "f16", "bf16")
    if which == "all":
        for k in all_kinds:
            emit_one(k)
    elif which in all_kinds:
        emit_one(which)
    else:
        sys.exit(f"usage: {sys.argv[0]} [q8|q5k|hcup|f16|bf16|all]")


if __name__ == "__main__":
    main()
