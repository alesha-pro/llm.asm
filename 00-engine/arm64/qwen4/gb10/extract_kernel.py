#!/usr/bin/env python3
"""Extract the Qwen4 GB10 kernels from qwen35-moe pack kernels.o.

The 15 default kernels cover the shared GEMV, delta, and attention roles.
When the pack also defines k_gb_original_q8, resident IDs 1, 2, and 3 add
k_gemv_q8_swiglu_1w, k_gb_original_q8, and k_gb_silu_pack; IDs 5, 6, 7,
9, 10, and 11 add k_hc_norm4, k_gb_combine, k_conv4_l2_fused,
k_rmsnorm_sigmoid_heads, k_qk_norm_rope_kv, and k_moe_router_topk_256;
IDs 24 and 25 add k_ple_gate_bcast and k_ple_conv_add; IDs 15, 19, 20,
26, 27, and 28 add the tile kernels k_gb_q4k_tile, k_gb_q5k_tile,
k_gb_hc_tile, k_gb_iq4xs_tile, k_gb_silu_pack_tile, and
k_gb_combine_tile, for 32 kernels total.
The kernel images come verbatim from the .rodata section of the NASM pack
object compiled with -DSASS_SM120 -DQWEN4_GSQ (no GSQ_MMQ, no GGML_COMMON).
readelf provides the section layout and symbol table; each kernel is sliced at
its exact 256-byte-aligned symbol range, including the last kernel bounded by
the pack's global end marker. The output GAS include holds the packed SASS
image, the 33-slot ABI kernel table, and GB_KERNEL_ID_MASK derived from the
active table slots.
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

KERNEL_TABLE = [
    (0, "k_gemv_f32_4w"),
    (8, "k_gemv_q8_1w"),
    (12, "k_gemv_q4k_1w"),
    (13, "k_gemv_q5k_1w"),
    (14, "k_gemv_q6k_1w"),
    (16, "k_gemv_iq2xxs"),
    (17, "k_gemv_iq2xs"),
    (18, "k_gemv_iq3xxs"),
    (21, "k_gemv_iq3s"),
    (22, "k_gemv_iq2s"),
    (23, "k_gemv_iq4xs"),
    (29, "k_gemv_iq1m"),
    (30, "k_gemv_bf16"),
    (31, "k_delta128_fast"),
    (32, "k_attn_gate_256"),
]
TABLE_SLOTS = 33
PACK_END = "gb_pack_end"
ALIGNMENT = 256
MAX_PACK_BYTES = 1 << 20

SECTION_RE = re.compile(
    r"^\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+"
    r"([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+"
    r"([0-9a-fA-F]+)\s*(\S*)\s+(\S+)\s+(\S+)\s+(\S+)\s*$"
)
SYMBOL_RE = re.compile(
    r"^\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.*)$"
)


def run_readelf(readelf, args):
    return subprocess.check_output([readelf] + args, text=True)


def parse_sections(text):
    sections = {}
    for line in text.splitlines():
        m = SECTION_RE.match(line)
        if not m:
            continue
        idx, name, stype, addr, off, size, es, flg, lk, inf, al = m.groups()
        sections[int(idx)] = {
            "name": name,
            "type": stype,
            "addr": int(addr, 16),
            "offset": int(off, 16),
            "size": int(size, 16),
            "es": es,
            "flags": flg,
            "align": int(al, 10),
        }
    return sections


def parse_symbols(text):
    syms = []
    for line in text.splitlines():
        m = SYMBOL_RE.match(line)
        if not m:
            continue
        value, size, stype, bind, vis, ndx, name = m.groups()
        name = name.strip()
        if not name:
            continue
        syms.append(
            {
                "value": int(value, 16),
                "size": int(size),
                "type": stype,
                "bind": bind,
                "vis": vis,
                "ndx": ndx,
                "name": name,
            }
        )
    return syms


def section_offset(value, ro):
    if ro["addr"]:
        if value < ro["addr"]:
            raise SystemExit(
                f"symbol address {value:#x} precedes .rodata address {ro['addr']:#x}"
            )
        value -= ro["addr"]
    if not (0 <= value <= ro["size"]):
        raise SystemExit(f"symbol offset {value:#x} outside .rodata")
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("obj", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--readelf", default="readelf")
    ap.add_argument("--max-bytes", type=int, default=MAX_PACK_BYTES)
    args = ap.parse_args()

    sec_text = run_readelf(args.readelf, ["-SW", str(args.obj)])
    sym_text = run_readelf(args.readelf, ["-sW", str(args.obj)])
    rel_text = run_readelf(args.readelf, ["-rW", str(args.obj)])
    sections = parse_sections(sec_text)

    relocated = [s for s in sections.values() if s["type"] in ("REL", "RELA")]
    if relocated:
        names = ", ".join(s["name"] for s in relocated)
        raise SystemExit(f"relocation sections present: {names}")
    for line in rel_text.splitlines():
        line = line.strip()
        if line and line != "There are no relocations in this file.":
            raise SystemExit("object has relocations: " + line)

    rodata = [(idx, s) for idx, s in sections.items() if s["name"] == ".rodata"]
    if len(rodata) != 1:
        raise SystemExit("expected exactly one .rodata section")
    ro_idx, ro = rodata[0]
    if ro["type"] != "PROGBITS":
        raise SystemExit(".rodata is not PROGBITS")
    if "A" not in ro["flags"] or "W" in ro["flags"] or "X" in ro["flags"]:
        raise SystemExit(f"unexpected .rodata flags: {ro['flags']!r}")
    if ro["align"] != ALIGNMENT:
        raise SystemExit(f".rodata alignment is {ro['align']}, expected {ALIGNMENT}")

    syms = parse_symbols(sym_text)
    in_ro = [s for s in syms if s["ndx"] == str(ro_idx)]

    by_name = {}
    for s in in_ro:
        by_name.setdefault(s["name"], []).append(s)

    table = list(KERNEL_TABLE)
    if any(s["name"] == "k_gb_original_q8" for s in syms):
        table.extend([
            (1, "k_gemv_q8_swiglu_1w"),
            (2, "k_gb_original_q8"),
            (3, "k_gb_silu_pack"),
            (5, "k_hc_norm4"),
            (6, "k_gb_combine"),
            (7, "k_conv4_l2_fused"),
            (9, "k_rmsnorm_sigmoid_heads"),
            (10, "k_qk_norm_rope_kv"),
            (11, "k_moe_router_topk_256"),
            (24, "k_ple_gate_bcast"),
            (25, "k_ple_conv_add"),
            (15, "k_gb_q4k_tile"),
            (19, "k_gb_q5k_tile"),
            (20, "k_gb_hc_tile"),
            (26, "k_gb_iq4xs_tile"),
            (27, "k_gb_silu_pack_tile"),
            (28, "k_gb_combine_tile"),
        ])
    if "k_gemv_iq4xs_mmvq" in by_name:
        table = [
            (idx, "k_gemv_iq4xs_mmvq" if idx == 23 else name)
            for idx, name in table
        ]

    required = [name for _, name in table]
    if len(required) != len(set(required)):
        raise SystemExit("duplicate kernel name in ABI table")

    seen_ids = set()
    for idx, _ in table:
        if not 0 <= idx < TABLE_SLOTS:
            raise SystemExit(f"invalid table slot {idx}")
        if idx in seen_ids:
            raise SystemExit(f"duplicate table slot {idx}")
        seen_ids.add(idx)
    kernel_id_mask = sum(1 << idx for idx in seen_ids)

    pack_end = by_name.get(PACK_END, [])
    if len(pack_end) != 1:
        raise SystemExit(f"expected one symbol {PACK_END!r} in .rodata")
    end_sym = pack_end[0]
    if end_sym["bind"] != "GLOBAL":
        raise SystemExit(f"{PACK_END} is not global")
    pack_end_off = section_offset(end_sym["value"], ro)

    kernel_syms = [
        s
        for s in in_ro
        if s["bind"] == "GLOBAL" and re.fullmatch(r"k_[A-Za-z0-9_]+", s["name"])
    ]
    global_ends = [section_offset(s["value"], ro) for s in kernel_syms]
    global_ends.append(pack_end_off)

    ranges = {}
    for name in required:
        matches = by_name.get(name, [])
        if len(matches) != 1:
            raise SystemExit(f"expected one symbol {name!r} in .rodata")
        sym = matches[0]
        if sym["bind"] != "GLOBAL":
            raise SystemExit(f"{name} is not global")
        if sym["type"] != "NOTYPE":
            raise SystemExit(f"{name} has unexpected type {sym['type']}")
        start = section_offset(sym["value"], ro)
        if start >= ro["size"]:
            raise SystemExit(f"{name} offset {start:#x} outside .rodata")
        if start % ALIGNMENT:
            raise SystemExit(f"{name} is not 256-byte aligned: {start:#x}")
        later = [v for v in global_ends if v > start]
        if not later:
            raise SystemExit(f"no upper bound symbol after {name}")
        end = min(later)
        if not (start < end <= ro["size"]):
            raise SystemExit(f"{name} invalid range {start:#x}..{end:#x}")
        if end % ALIGNMENT:
            raise SystemExit(f"{name} end is not 256-byte aligned: {end:#x}")
        if end - start > args.max_bytes:
            raise SystemExit(f"{name} size {end - start} exceeds {args.max_bytes}")
        if (end - start) % ALIGNMENT:
            raise SystemExit(f"{name} size is not a multiple of 256 bytes")
        ranges[name] = (start, end)

    ordered = sorted(ranges.items(), key=lambda kv: kv[1][0])
    for (prev, (ps, pe)), (name, (s, e)) in zip(ordered, ordered[1:]):
        if s < pe:
            raise SystemExit(f"kernel ranges overlap: {prev} and {name}")

    last_name = max(ranges, key=lambda n: ranges[n][1])
    if ranges[last_name][1] != pack_end_off:
        raise SystemExit(
            f"last kernel {last_name} ends at {ranges[last_name][1]:#x}, "
            f"not at {PACK_END} {pack_end_off:#x}"
        )

    raw = args.obj.read_bytes()
    sec_bytes = raw[ro["offset"] : ro["offset"] + ro["size"]]
    if len(sec_bytes) != ro["size"]:
        raise SystemExit("truncated .rodata in object")

    data_by_name = {name: sec_bytes[s:e] for name, (s, e) in ranges.items()}
    packed = bytearray()
    records = [(0, 0) for _ in range(TABLE_SLOTS)]
    layout = []
    for idx, name in table:
        if len(packed) % ALIGNMENT:
            raise SystemExit("pack offset lost 256-byte alignment")
        data = data_by_name[name]
        records[idx] = (len(packed), len(data))
        layout.append((idx, name, len(packed), data))
        packed.extend(data)

    if len(packed) % ALIGNMENT:
        raise SystemExit("packed size is not a multiple of 256 bytes")
    if not (0 < len(packed) < MAX_PACK_BYTES):
        raise SystemExit(f"packed size {len(packed)} outside (0, 1 MiB)")

    lines = [
        "// Generated by extract_kernel.py from qwen35-moe kernels.o .rodata.",
        f"// SM120 + QWEN4_GSQ pack of {len(table)} kernels; 33-slot ABI table. Do not edit.",
        f".equ GB_KERNEL_ID_MASK, 0x{kernel_id_mask:X}",
        ".balign 256",
        "gb_head_sass:",
    ]
    for idx, name, offset, data in layout:
        digest = hashlib.sha256(data).hexdigest()
        lines.append(
            f"    // ID {idx} {name}: offset {offset:#x}, {len(data)} bytes, sha256 {digest}"
        )
        for i in range(0, len(data), 16):
            chunk = data[i : i + 16]
            lines.append("    .byte " + ", ".join(f"0x{b:02x}" for b in chunk))
    lines += [
        "gb_head_sass_end:",
        ".equ gb_head_sass_size, gb_head_sass_end - gb_head_sass",
        ".if (gb_head_sass_size & 255)",
        ".error \"gb_head_sass_size must be a multiple of 256 bytes\"",
        ".endif",
        f".if (gb_head_sass_size >= {MAX_PACK_BYTES:#x})",
        f".error \"gb_head_sass_size must be below {MAX_PACK_BYTES} bytes\"",
        ".endif",
        ".balign 8",
        "gb_kernel_table:",
    ]
    for idx, (offset, size) in enumerate(records):
        name = next((n for i, n in table if i == idx), None)
        if name is None:
            lines.append(f"    // ID {idx}: unused")
        else:
            lines.append(f"    // ID {idx} {name}")
        lines.append(f"    .word {offset:#010x}, {size:#010x}")
    lines.append("")

    content = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.read_text() == content:
        return 0
    args.out.write_text(content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
