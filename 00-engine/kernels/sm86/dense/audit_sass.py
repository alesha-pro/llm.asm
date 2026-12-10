"""Check the linked SM86 (or, with --sm120, SM120) instruction stream and its scoreboard controls."""
import argparse
from collections import deque
from pathlib import Path
import re
import subprocess
import tempfile


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", obj)
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def check_scoreboards(instructions, raw, start, end):
    # A barrier is live if an XU producer can reach this instruction without
    # an intervening wait. Merge incoming paths, including loop backedges.
    incoming = {start: 0}
    pending = deque([start])
    collisions = set()
    while pending:
        pc = pending.popleft()
        op = instructions[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write = (high >> 46) & 7
        wait = (high >> 52) & 63
        live = incoming[pc] & ~wait
        if write < 6:
            bit = 1 << write
            if live & bit:
                collisions.add((pc, write))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for target in successors:
            if start <= target < end and (target not in incoming or live & ~incoming[target]):
                incoming[target] = incoming.get(target, 0) | live
                pending.append(target)
    return sorted(collisions)


# SM120 decoupled instructions (memory, SHFL, MUFU, conversions, LDC, ...; Mesa NAK
# sm120_instr_latencies.rs) read their source registers when their pipe serves
# them, not at issue. NVIDIA's SM100 register tables (reg_war.csv) give "1 & sb"
# for every decoupled reader: a later write to such a register must first wait on
# the reader's read barrier, or on its write barrier, which retires after the read.
LATE_READER = re.compile(r"(?:STG|STS|ST|LDG|LDS|LDSM|LD|LDC|SHFL|ATOMG|ATOMS|ATOM|REDG|RED|REDUX|"
                         r"MUFU|F2F|F2I|I2F|FRND|POPC|FLO|BREV|MATCH)(?:\.|$)")
NO_DEST = re.compile(r"(?:STG|STS|ST|REDG|RED|BRA|EXIT|BAR|CCTL|NOP|ISETP|FSETP|PSETP|MEMBAR|"
                     r"ERRBAR|WARPSYNC|BSYNC|BSSY)\b")
# Leading predicate operands are destinations: the only destinations of a
# compare, or a predicate written before the register destination
# (SHFL PT, R3, ...; ATOMG PT, R85, [R76.64], R84; LOP3.LUT P0, R5, ...).
PREDICATE_DESTS = re.compile(r"(?:ISETP|FSETP|DSETP|HSETP2|PSETP|PLOP3)\b")
PREDICATE_THEN_REGISTER = re.compile(r"(?:SHFL|ATOMG|ATOM|LOP3)\b")
PREDICATE = re.compile(r"!?U?P[0-6T]")
REGISTER = r"(?:R\d+|RZ|UR\d+|URZ)(?:\.\w+)*"
NUMBER = r"[+-]?(?:0x[\da-f]+|\d+(?:\.\d*)?(?:e[+-]?\d+)?|INF|QNAN|NAN)"
ADDRESS = rf"\[(?:{REGISTER}|-?0x[\da-f]+)(?:\+(?:{REGISTER}|-?0x[\da-f]+))*\]"
OPERAND = re.compile(rf"[-!~]?\|?(?:{REGISTER}|U?P[0-6T]|U?PR|SRZ|SR_\w+(?:\.\w+)*|S?B\d+|{NUMBER}"
                     rf"|c\[0x[\da-f]+\]{ADDRESS}|(?:desc\[(?:UR\d+|URZ)\])?{ADDRESS})(?:\.\w+)*\|?")
BRANCH = re.compile(r"(?:BRA|BRX|JMP|JMX|CALL|RET|BREAK|BRK|KILL)\b")


def registers(text, width=1):
    found = []
    for match in re.finditer(r"(?<![U\w])R(\d+)(\.64)?", text):
        found += range(int(match[1]), int(match[1]) + (2 if match[2] else width))
    return found


def split_operands(text):
    parts, depth, current = [], 0, ""
    for char in text:
        depth += (char == "[") - (char == "]")
        if char == "," and not depth:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    return parts + ([current.strip()] if current.strip() else [])


def decode(text):
    """Return (opcode, register destinations, register sources, predicates written).

    Raises ValueError on any operand the grammar above does not cover, so a new
    form fails the audit instead of being read as no destination or no source."""
    match = re.match(r"(@!?U?P[0-9T]\s+)?([A-Z0-9_.]+)\s*(.*)$", text)
    if not match:
        raise ValueError(f"unrecognised instruction {text!r}")
    op, operands = match[2], split_operands(match[3])
    for operand in operands:
        if not OPERAND.fullmatch(operand):
            raise ValueError(f"{op}: unrecognised operand {operand!r}")
    if BRANCH.match(op) and not (op.startswith("BRA") and operands
                                 and re.fullmatch(r"0x[\da-f]+", operands[-1])):
        raise ValueError(f"{op}: unrecognised branch target {', '.join(operands)!r}")
    lead = 0
    while lead < len(operands) and PREDICATE.fullmatch(operands[lead]):
        lead += 1
    written = {p for p in operands[:lead] if not p.endswith("T")}
    if PREDICATE_DESTS.match(op):
        return op, [], sum((registers(o) for o in operands[lead:]), []), written
    if lead and not PREDICATE_THEN_REGISTER.match(op):
        raise ValueError(f"{op}: unrecognised leading predicate operand {operands[0]!r}")
    operands = operands[lead:]
    wide = 4 if ".128" in op else 2 if ".64" in op else 1
    if NO_DEST.match(op):
        if op.startswith(("STG", "STS", "ST", "RED")) and len(operands) >= 2:
            return op, [], registers(operands[0]) + registers(operands[1], wide), written
        return op, [], sum((registers(o) for o in operands), []), written
    if operands and operands[0].startswith(("[", "desc[", "c[")):
        raise ValueError(f"{op}: unrecognised memory operand {operands[0]!r} in destination position")
    if not operands or not re.fullmatch(r"R\d+(\.\w+)*|RZ", operands[0]):
        if lead:
            raise ValueError(f"{op}: unrecognised destination after {written or 'PT'}: "
                             f"{operands[0] if operands else 'none'!r}")
        return op, [], sum((registers(o) for o in operands), []), written
    dest, widths = 1, []
    if op.startswith(("LDG", "LDS", "LD.", "LDC")):
        dest = wide
    if op.startswith("ATOM"):
        dest, widths = wide, [1] + [wide] * len(operands)
    elif op.startswith("LDSM"):
        dest = int(op.rsplit(".", 1)[1])
    elif op.startswith(("HMMA.16816", "IMMA.16832")):
        dest = 2 if op.endswith(".F16") else 4
        widths = [4, 2, dest]
    elif op.startswith(("HMMA.1688", "IMMA.16816")):
        dest = 2 if op.endswith(".F16") else 4
        widths = [2, 1, dest]
    elif op.startswith("IMAD.WIDE"):
        dest, widths = 2, [1, 1, 2]
    sources = []
    for operand, width in zip(operands[1:], widths + [1] * len(operands)):
        sources += registers(operand, width)
    return op, registers(operands[0], dest), sources, written


def check_late_reads(instructions, raw, start, end):
    # Pending reads: (register, read barrier, write barrier, guard, reader pc).
    # Merge incoming paths, including loop backedges, as check_scoreboards does.
    # An entry still live when control returns to its own reader is a read the
    # previous iteration left pending, so reader == writer pc is checked too.
    decoded = {}
    for pc in range(start, end, 16):
        try:
            decoded[pc] = decode(instructions[pc])
        except ValueError as error:
            raise ValueError(f"{pc:#x}: {instructions[pc]}: {error}") from None
    incoming = {start: frozenset()}
    pending = deque([start])
    races = set()
    while pending:
        pc = pending.popleft()
        text = instructions[pc]
        op, dests, sources, written = decoded[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write, read, wait = (high >> 46) & 7, (high >> 49) & 7, (high >> 52) & 63
        guard = re.match(r"@(!?)(U?P[0-9T])\s", text)
        guard = (guard[2], guard[1] == "!") if guard else None
        live = {e for e in incoming[pc]
                if not any(b < 6 and wait >> b & 1 for b in e[1:3])}
        redefined = set(written)
        if re.match(r"(@\S+\s+)?(ISETP|FSETP|PSETP|PLOP3|VOTE)", text):
            redefined |= set(re.findall(r"\b(P[0-6])\b", text.split(",")[0]))
        if redefined:
            live = {(r, rd, wr, None if g and g[0] in redefined else g, o)
                    for r, rd, wr, g, o in live}
        for reg, _, _, reader_guard, reader in live:
            exclusive = reader_guard and guard and reader_guard[0] == guard[0] \
                and reader_guard[1] != guard[1]
            if reg in dests and not exclusive:
                races.add((reader, pc, reg))
        if LATE_READER.match(op):
            live |= {(reg, read, write, guard, pc) for reg in sources}
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", text)
        successors = [int(branch[1], 16)] if branch else []
        if text.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for target in successors:
            merged = incoming.get(target, frozenset()) | live
            if start <= target < end and (target not in incoming or merged != incoming[target]):
                incoming[target] = merged
                pending.append(target)
    return sorted(races)


def audit(obj, executable, sm120=False):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
        raw = path.read_bytes()
        assembly = output("nvdisasm", "-b", "SM120" if sm120 else "SM86", path)
        output("objcopy", "-O", "binary", "-j", ".rodata", executable, path)
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
    instructions = {int(pc, 16): op.strip() for pc, op in
                    re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", assembly)}
    entries = kernel_entries(obj)
    if set(instructions) != set(range(0, len(raw), 16)) or not entries or entries[0][0]:
        raise ValueError("incomplete disassembly or kernel symbol table")
    for pc in instructions:
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        stall = (high >> 41) & 15
        if (stall >= 12 or sm120 and stall == 0) and (high >> 45) & 1:
            raise ValueError(f"illegal stall/yield at {pc:#x}")
    ends = [pc for pc, _ in entries[1:]] + [len(raw)]
    late = {}
    for (start, name), end in zip(entries, ends):
        collisions = check_scoreboards(instructions, raw, start, end)
        if collisions:
            raise ValueError(f"{name} has XU write-barrier reuses at {collisions}")
        races = check_late_reads(instructions, raw, start, end) if sm120 else []
        if races:
            late[name] = races
    for name, races in late.items():
        print(f"{name}: {len(races)} writes of registers a decoupled read may still need "
              f"(reader pc, writer pc, register): {races}")
    if late:
        raise ValueError(f"{len(late)} kernels, {sum(map(len, late.values()))} late register reads")
    print(f"{executable}: {len(entries)} kernels, {len(instructions)} "
          f"{'SM120' if sm120 else 'SM86'} slots, {len(raw)} bytes, zero illegal stall/yield "
          f"slots and zero XU write-barrier reuses"
          + (", zero late register reads" if sm120 else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--sm120", action="store_true",
                        help="the pack was built with -DSASS_SM120")
    args = parser.parse_args()
    audit(args.object, args.executable, args.sm120)
