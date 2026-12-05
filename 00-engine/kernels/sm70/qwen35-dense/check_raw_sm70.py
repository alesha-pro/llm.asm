#!/usr/bin/env python3
"""
Volta SM70 static SASS hazard auditor:
  1. CFG-aware fixed-latency RAW latency check (across straight-line, branches, and loop back-edges):
     - <4c same-pipe ALU / FP32
     - <6c cross-pipe INT (IADD3/LOP3/SHF/MOV/SEL/PRMT/LEA) <-> IMAD (including IMAD.MOV)
     - <6c cross-pipe INT -> FP16x2 (HFMA2/HMUL2/HADD2/HSET2/HMNMX2)
     - <6c ALU / IMAD / FP32 -> MIO address register ([Ra] in LDG/LDS/STG/STS) or SHFL source
     - <9c HADD2.F32
     - <12c ISETP/FSETP/R2P -> predicated/branch consumer (6c for SEL)
  2. Full CFG dataflow Volta MIO address/source WAR hazard check
     (catches LDG/LDS/STG/STS address or data registers clobbered before their
      assigned WR/RD scoreboard barrier is waited across all branches & loops!)
"""
import os, re, subprocess, sys, tempfile
from pathlib import Path

obj = sys.argv[1]
nvdisasm = os.environ.get("NVDISASM", "nvdisasm")
nm = subprocess.check_output(["nm", "-n", obj], text=True)
syms = []
for line in nm.splitlines():
    p = line.split()
    if len(p) == 3 and p[1] == 'R' and p[2].startswith('k_'):
        syms.append((int(p[0], 16), p[2]))
end = int([l.split()[0] for l in nm.splitlines() if l.endswith(' sass_kernels_end')][0], 16)

def pipe_of(op):
    if op.startswith("HADD2"):
        return "HADD2"
    if op.startswith("IMAD"):
        return "IMAD"
    if op.startswith(("IADD", "LOP", "SHF", "MOV", "SEL", "PRMT", "LEA", "ISETP", "FSETP")):
        return "INT"
    if op.startswith(("FADD", "FMUL", "FFMA", "FMNMX", "HMUL2", "HFMA2")):
        return "FP"
    if op.startswith(("LDG", "LDS", "STG", "STS", "SHFL")):
        return "MIO"
    return "OTHER"

def req_reg_lat(prod_op, cons_op, is_mio_addr):
    pp, cp = pipe_of(prod_op), pipe_of(cons_op)
    if pp == "HADD2":
        return 9
    if (pp == "INT" and cp == "IMAD") or (pp == "IMAD" and cp == "INT"):
        return 6
    if pp == "INT" and cons_op.startswith(("HFMA2", "HMUL2", "HADD2", "HSET2", "HMNMX2")):
        return 6
    if (is_mio_addr or cons_op.startswith("SHFL")) and pp in ("INT", "IMAD", "FP"):
        return 6
    return 4

def parse_rw(txt):
    pred_use = None
    body = txt
    pm = re.match(r'^@(!?P\d+)\s+(.*)', txt)
    if pm:
        pred_use = pm.group(1).lstrip('!')
        body = pm.group(2)
    parts = body.split(None, 1)
    op = parts[0]
    ops_str = parts[1] if len(parts) > 1 else ""
    ops = [o.strip() for o in ops_str.split(',')] if ops_str else []
    w_regs, r_regs, mio_addr_regs, w_preds, r_preds = set(), set(), set(), set(), set()
    if pred_use:
        r_preds.add(pred_use)
    if op.startswith(("STG", "STS", "BRA", "EXIT", "BAR", "NOP", "MEMBAR", "ERRBAR", "WARPSYNC", "CCTL")):
        for o in ops:
            for r in re.findall(r'\bR(\d+)\b', o):
                ri = int(r)
                r_regs.add(ri)
                if op.startswith(("STG", "STS")) and f"[R{r}" in o:
                    mio_addr_regs.add(ri)
                    if op.startswith("STG"):
                        r_regs.add(ri + 1)
                        mio_addr_regs.add(ri + 1)
            for pr in re.findall(r'\bP(\d+)\b', o):
                r_preds.add(f"P{pr}")
        if op.startswith(("STG", "STS")) and len(ops) >= 2:
            dm = re.search(r'\bR(\d+)\b', ops[1])
            if dm:
                rd = int(dm.group(1))
                if ".64" in op:
                    r_regs.add(rd + 1)
                if ".128" in op:
                    r_regs.update([rd + 1, rd + 2, rd + 3])
    elif op.startswith("R2P"):
        for o in ops[1:]:
            for r in re.findall(r'\bR(\d+)\b', o):
                r_regs.add(int(r))
        mask = 0x7f
        if len(ops) >= 3:
            try:
                mask = int(ops[2], 0)
            except ValueError:
                mask = 0x7f
        for bit in range(7):
            if mask & (1 << bit):
                w_preds.add(f"P{bit}")
    elif op.startswith(("ISETP", "FSETP")):
        for o in ops[:2]:
            for pr in re.findall(r'\bP(\d+)\b', o):
                w_preds.add(f"P{pr}")
        for o in ops[2:]:
            for r in re.findall(r'\bR(\d+)\b', o):
                r_regs.add(int(r))
            for pr in re.findall(r'\bP(\d+)\b', o):
                r_preds.add(f"P{pr}")
    elif op.startswith("SHFL"):
        if ops:
            for pr in re.findall(r'\bP(\d+)\b', ops[0]):
                w_preds.add(f"P{pr}")
        if len(ops) >= 2:
            m1 = re.search(r'\bR(\d+)\b', ops[1])
            if m1:
                w_regs.add(int(m1.group(1)))
        for o in ops[2:]:
            for r in re.findall(r'\bR(\d+)\b', o):
                r_regs.add(int(r))
    elif op.startswith("HMMA"):
        if ops:
            m0 = re.search(r'\bR(\d+)\b', ops[0])
            if m0:
                rd = int(m0.group(1))
                w_regs.update([rd, rd + 1])
            for o in ops[1:]:
                m1 = re.search(r'\bR(\d+)\b', o)
                if m1:
                    rs = int(m1.group(1))
                    r_regs.update([rs, rs + 1])
    else:
        if ops:
            m0 = re.search(r'\bR(\d+)\b', ops[0])
            if m0:
                rd = int(m0.group(1))
                w_regs.add(rd)
                if "WIDE" in op or ".64" in op:
                    w_regs.add(rd + 1)
                if ".128" in op:
                    w_regs.update([rd + 1, rd + 2, rd + 3])
        for o in ops[1:]:
            for r in re.findall(r'\bR(\d+)\b', o):
                ri = int(r)
                r_regs.add(ri)
                if op.startswith(("LDG", "LDS")) and f"[R{r}" in o:
                    mio_addr_regs.add(ri)
                    if op.startswith("LDG"):
                        r_regs.add(ri + 1)
                        mio_addr_regs.add(ri + 1)
            for pr in re.findall(r'\bP(\d+)\b', o):
                r_preds.add(f"P{pr}")
    return op, w_regs, r_regs, mio_addr_regs, w_preds, r_preds, ops_str

hard_errs = 0
mio_war_errs = 0

with tempfile.TemporaryDirectory(prefix="rawchk_") as td:
    tdp = Path(td)
    ro_path = tdp / "ro.bin"
    subprocess.check_call(["objcopy", "-O", "binary", "-j", ".rodata", obj, str(ro_path)])
    blob = ro_path.read_bytes()

    for i, (off, name) in enumerate(syms):
        nxt = syms[i + 1][0] if i + 1 < len(syms) else end
        chunk = blob[off:nxt]
        p = tdp / f"{name}.bin"
        p.write_bytes(chunk)
        dis = subprocess.check_output([nvdisasm, "-b", "SM70", str(p)], text=True)
        insns = []
        pc_to_idx = {}
        for line in dis.splitlines():
            m = re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s+(.*);', line)
            if not m:
                continue
            pc = int(m.group(1), 16)
            txt = m.group(2).strip()
            hi = int.from_bytes(chunk[pc + 8:pc + 16], 'little')
            stall = (hi >> 41) & 0xF
            wr_bar = (hi >> 46) & 0x7
            rd_bar = (hi >> 49) & 0x7
            wait_mask = (hi >> 52) & 0x3F
            pc_to_idx[pc] = len(insns)
            insns.append((pc, txt, stall, wr_bar, rd_bar, wait_mask))

        end_idx = len(insns)
        for idx, (pc, txt, *_) in enumerate(insns):
            bm = re.match(r'^BRA\s+0x([0-9a-fA-F]+)', txt)
            if bm and int(bm.group(1), 16) == pc:
                end_idx = idx
                break
        k_insns = insns[:end_idx]

        # Build CFG once for both passes
        parsed = []
        succs_map = {}
        for idx, (pc, txt, stall, wr_bar, rd_bar, wait_mask) in enumerate(k_insns):
            op, wr, rr, mar, wp, rp, ops_str = parse_rw(txt)
            parsed.append((op, wr, rr, mar, wp, rp, ops_str))
            is_pred = txt.startswith("@")
            s = []
            if op == "EXIT":
                if is_pred and idx + 1 < len(k_insns):
                    s.append(idx + 1)
            elif op == "BRA":
                bm = re.search(r'0x([0-9a-fA-F]+)', ops_str)
                if bm:
                    tpc = int(bm.group(1), 16)
                    if tpc in pc_to_idx and pc_to_idx[tpc] < len(k_insns):
                        s.append(pc_to_idx[tpc])
                if is_pred and idx + 1 < len(k_insns):
                    s.append(idx + 1)
            else:
                if idx + 1 < len(k_insns):
                    s.append(idx + 1)
            succs_map[idx] = s

        # --- Pass 1: CFG-aware fixed-latency RAW check (ALU/cross-pipe/MIO-addr/HADD2/pred) ---
        errs = set()
        for idx, (pc, txt, stall, wr_bar, rd_bar, wait_mask) in enumerate(k_insns):
            op, wr, rr, mar, wp, rp, _ = parsed[idx]
            if wr_bar != 7 or op.startswith("HMMA") or (not wr and not wp):
                continue
            stack = [(s, max(stall, 1), set(wr), set(wp)) for s in succs_map[idx]]
            visited = set()
            while stack:
                ci, cyc, lr, lp = stack.pop()
                if cyc >= 12 or (not lr and not lp):
                    continue
                key = (ci, cyc, frozenset(lr), frozenset(lp))
                if key in visited:
                    continue
                visited.add(key)
                cpc, ctxt, cstall, cwb, crb, cwm = k_insns[ci]
                cop, cwr, crr, cmar, cwp, crp, _ = parsed[ci]
                for r in (lr & crr):
                    rl = req_reg_lat(op, cop, r in cmar)
                    if cyc < rl:
                        errs.add((cpc, ctxt, f"R{r} from 0x{pc:x}({op}) gap={cyc}c < {rl}c"))
                for pr in (lp & crp):
                    pl = 6 if cop.startswith("SEL") else 12
                    if cyc < pl:
                        errs.add((cpc, ctxt, f"{pr} from 0x{pc:x}({op}) gap={cyc}c < {pl}c"))
                nlr, nlp = set(lr), set(lp)
                if not ctxt.startswith("@"):
                    nlr -= cwr
                    nlp -= cwp
                if cop.startswith("BAR"):
                    continue
                for s in succs_map[ci]:
                    stack.append((s, cyc + max(cstall, 1), nlr, nlp))

        # --- Pass 2: Full CFG dataflow MIO address/source WAR check ---
        war_findings = set()
        if k_insns:
            EMPTY = tuple(frozenset() for _ in range(6))
            in_state = [None] * len(k_insns)
            in_state[0] = EMPTY
            wl = [0]
            while wl:
                idx = wl.pop()
                pc, txt, stall, wr_bar, rd_bar, wait_mask = k_insns[idx]
                st = list(in_state[idx])
                for b in range(6):
                    if wait_mask & (1 << b):
                        st[b] = frozenset()
                op, w_regs, _, _, _, _, ops_str = parsed[idx]
                ops = [o.strip() for o in ops_str.split(',')] if ops_str else []

                for b in range(6):
                    for (r, spc, skind) in st[b]:
                        if r in w_regs:
                            war_findings.add((pc, txt, f"clobbers R{r} while {skind} from 0x{spc:x} live on B{b}"))

                if op.startswith(("LDG", "LDS")):
                    am = re.search(r'\[R(\d+)', ops_str)
                    if am:
                        ra = int(am.group(1))
                        aregs = (ra, ra + 1) if op.startswith("LDG") else (ra,)
                        bar = rd_bar if rd_bar < 6 else (wr_bar if wr_bar < 6 else None)
                        if bar is not None:
                            st[bar] = st[bar] | frozenset((r, pc, f"{op}-addr") for r in aregs)
                elif op.startswith(("STG", "STS")):
                    aregs = set()
                    am = re.search(r'\[R(\d+)', ops_str)
                    if am:
                        ra = int(am.group(1))
                        aregs.update((ra, ra + 1) if op.startswith("STG") else (ra,))
                    if len(ops) >= 2:
                        dm = re.search(r'\bR(\d+)\b', ops[1])
                        if dm:
                            rd = int(dm.group(1))
                            aregs.add(rd)
                            if ".64" in op:
                                aregs.add(rd + 1)
                            if ".128" in op:
                                aregs.update([rd + 1, rd + 2, rd + 3])
                    if rd_bar < 6:
                        st[rd_bar] = st[rd_bar] | frozenset((r, pc, f"{op}-src") for r in aregs)

                out_st = tuple(st)
                for sidx in succs_map[idx]:
                    prev = in_state[sidx]
                    if prev is None:
                        in_state[sidx] = out_st
                        wl.append(sidx)
                    else:
                        merged = tuple(prev[b] | out_st[b] for b in range(6))
                        if merged != prev:
                            in_state[sidx] = merged
                            wl.append(sidx)

        hard_errs += len(errs)
        mio_war_errs += len(war_findings)
        if errs:
            print(f"FAIL {name}: {len(errs)} CFG RAW errors!")
            for pc, txt, msg in sorted(errs)[:10]:
                print(f"  0x{pc:04x}: {txt} <-- {msg}")
        if war_findings:
            print(f"FAIL {name}: {len(war_findings)} CFG MIO-addr/src WAR errors!")
            for pc, txt, msg in sorted(war_findings)[:10]:
                print(f"  0x{pc:04x}: {txt} <-- {msg}")

print(f"check_raw_sm70: {len(syms)} kernels checked, {hard_errs} CFG RAW errors (<4c ALU / <6c cross-pipe/IMAD.MOV/INT->FP16x2/MIO-addr/SHFL / <9c HADD2 / <12c pred), {mio_war_errs} CFG MIO-addr/src WAR errors.")
sys.exit(1 if (hard_errs or mio_war_errs) else 0)
