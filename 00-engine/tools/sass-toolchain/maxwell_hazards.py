"""Control-flow-aware scheduling audit for Maxwell GM107 (SM50).

The hardware does not interlock. Fixed-latency results are ready a fixed number
of issue cycles later; variable-latency instructions (memory, SHFL, S2R, MUFU
and conversions) signal a scoreboard: `wr` when the result is written, `rd`
when the source registers have been read. Overwriting the address register of a
load still in flight makes it fetch from an arbitrary address. Instructions of
one unit finish in order, so a barrier also covers the unit's earlier ones.

Latencies follow ptxas output for sm_50, on which the audit is silent.
"""
from collections import deque

from hazards import Finding, reg_list, registers
from maxwell import FIELDS, GUARD, label_pc

ALU_LATENCY = 6
# Measured on a Quadro K2200: a predicate needs 12 cycles, and stalls 13 and 14
# without yield end between cycle 6 and 12.
SHORT_STALLS = {0x1d: 6, 0x1e: 6}
PREDICATE_LATENCY = 13
RRO_LATENCY = 2
# A variable-latency instruction reads its registers this much after issue.
LATE_READ = 4
HORIZON = PREDICATE_LATENCY
CC = 1 << 263
ALWAYS, NEVER = 7, 15  # guards PT and !PT
PIPES = {"global": ("LDG.", "STG."), "shared": ("LDS.", "STS", "SHFL."),
         "special": ("S2R",), "sfu": ("MUFU.",), "convert": ("I2F.", "F2F.", "F2I.")}


def width(name):
    parts = name.split(".")
    return 4 if "128" in parts else 2 if "64" in parts else 1


def effects(ins):
    """(variable-latency unit or None, registers read, registers written)"""
    name = ins.form.name
    memory = name.startswith(("LDG.", "STG.", "LDS.", "STS"))
    store = name.startswith(("STG.", "STS"))
    reads = writes = 0
    for key in ins.form.keys:
        kind = FIELDS[key].kind
        value = FIELDS[key].extract(ins.word)
        if kind == "reg":
            n = width(name) if memory and key == "D" else 1
            if key == "A" and name.startswith(("LDG.E", "STG.E")):
                n = 2
            bits = registers(value, n)
            if key == "D" and not store:
                writes |= bits
            else:
                reads |= bits
        elif kind == "pred" and value != 7:
            writes |= 1 << (256 + value)
        elif kind == "npred" and value & 7 != 7:
            reads |= 1 << (256 + (value & 7))
    if ins.form.guarded:
        guard = GUARD.extract(ins.word)
        if guard & 7 != 7:
            reads |= 1 << (256 + (guard & 7))
    if ".CC" in ins.form.template:
        writes |= CC
    if name == "IADD.X":
        reads |= CC
    pipe = next((p for p, names in PIPES.items() if name.startswith(names)), None)
    return pipe, reads, writes


def guard_of(ins):
    """ALWAYS, NEVER, or a predicate that may skip the instruction."""
    return GUARD.extract(ins.word) if ins.form.guarded else ALWAYS


def target_pc(ins):
    delta, bits = FIELDS["T"].extract(ins.word), FIELDS["T"].bits
    return ins.pc + 8 + delta - (delta >> (bits - 1) << bits)


def flow(insns, targets, entries):
    """Successors of each instruction, and the SYNCs reached with no SSY active.

    SSY pushes a join point, SYNC pops it and goes there. A state is (instruction,
    SSY on top of the stack or None); `below` holds what each SSY was pushed onto.
    What runs between a push and its pop does not depend on the stack below, so
    this is exact for stacks of any depth.
    """
    edges = [set() for _ in insns]
    below, popped, unmatched = {}, set(), set()
    work = [(n, None) for n in entries]
    seen = set(work)

    def go(n, top):
        if (n, top) not in seen:
            seen.add((n, top))
            work.append((n, top))

    while work:
        n, top = work.pop()
        name, guard = insns[n].form.name, guard_of(insns[n])
        if guard != NEVER:
            if name == "BRA" and targets[n] is not None:
                edges[n].add(targets[n])
                go(targets[n], top)
            elif name == "SYNC" and top is None:
                unmatched.add(n)
            elif name == "SYNC" and targets[top] is not None:
                edges[n].add(targets[top])
                popped.add(top)
                for under in below[top]:
                    go(targets[top], under)
        if (name not in ("BRA", "EXIT", "SYNC") or guard != ALWAYS) and n + 1 < len(insns):
            edges[n].add(n + 1)
            if name == "SSY":
                below.setdefault(n, set()).add(top)
                if n in popped:
                    go(targets[n], top)
                top = n
            go(n + 1, top)
    return [sorted(e) for e in edges], unmatched


def audit(insns, all_entries=False):
    """Findings for one kernel; `insns` are consecutive decoded instructions.

    For raw concatenated images `all_entries` seeds every instruction.
    """
    base = insns[0].pc - 8
    index = {}
    for i, ins in enumerate(insns):
        index[ins.pc] = i
        index[label_pc(i, base)] = i
    never = [guard_of(i) == NEVER for i in insns]
    fx = [(None, 0, 0) if skip else effects(i) for i, skip in zip(insns, never)]
    found = set()

    def report(ins, code, detail, level="error"):
        found.add(Finding(ins.pc, level, code, detail))

    entries = range(len(insns)) if all_entries else (0,)
    targets = [None] * len(insns)
    for n, ins in enumerate(insns):
        if ins.form.name in ("BRA", "SSY") and not never[n]:
            targets[n] = index.get(target_pc(ins))
            if targets[n] is None:
                report(ins, "branch-target", f"outside kernel: {target_pc(ins):#x}")
    edges, unmatched = flow(insns, targets, entries)
    if not all_entries:  # a raw image is also entered in the middle of SSY regions
        for n in unmatched:
            report(insns[n], "sync-target", "reached with no SSY active")

    for n, ins in enumerate(insns):
        name = ins.form.name
        wr, rd = ins.sched >> 5 & 7, ins.sched >> 8 & 7
        if 6 in (wr, rd):
            report(ins, "barrier-index", "barrier 6 is reserved")
        if never[n]:
            continue
        if not fx[n][0] and (wr != 7 or rd != 7):
            report(ins, "barrier-unused", f"{name} has a fixed latency and never signals")
        if ins.sched & 15 < 2:
            for nxt in edges[n]:
                for b in (wr, rd):
                    if b < 6 and insns[nxt].sched >> (11 + b) & 1:
                        report(insns[nxt], "scoreboard-early-wait",
                               f"B{b} set at {ins.pc:#x} with stall {ins.sched & 15}", "warning")

    # State: the unfinished register accesses of variable-latency instructions,
    # each (unit, "R" or "W", registers, barriers that prove it done), and, for
    # each remaining issue cycle, the fixed-latency results still pending.
    incoming = [None] * len(insns)
    for n in entries:
        incoming[n] = (frozenset(), (0,) * HORIZON)
    queue = deque(entries)
    while queue:
        n = queue.popleft()
        ins = insns[n]
        pipe, reads, writes = fx[n]
        # The schedule's waits always apply. What the instruction itself settles
        # counts only if it cannot be skipped.
        always = guard_of(ins) == ALWAYS
        wait = ins.sched >> 11 & 63
        if ins.form.name == "DEPBAR.LE" and always:
            wait |= 32  # SB5 down to all but the youngest; treat as a full wait
        flight = {a for a in incoming[n][0] if not a[3] & wait}
        if ins.form.name == "BAR.SYNC" and always:  # passes once shared memory is settled
            flight = {a for a in flight if a[0] != "shared"}
        fixed = list(incoming[n][1])

        for unit, access, bits, barriers in flight:
            names = "/".join(f"B{b}" for b in range(6) if barriers >> b & 1) or "no barrier"
            for code, hit in (("RAW", bits & reads if access == "W" else 0),
                              ("WAW", bits & writes if access == "W" else 0),
                              ("WAR", bits & writes if access == "R" else 0)):
                # Same unit, in order: a later access cannot overtake.
                if hit and not (pipe is not None and pipe == unit and code != "RAW"):
                    report(ins, f"scoreboard-{code}", f"{names}: {reg_list(hit)}")
        for left, bits in enumerate(fixed, 1):
            if pipe and left <= LATE_READ:
                bits &= 127 << 256  # only the guard is checked at issue
            if bits & reads:
                what = reg_list(bits & reads & ~CC) or "CC"
                report(ins, "fixed-latency", f"{what} ready {left} cycle(s) later")

        if always:  # this result replaces older ones
            fixed = [bits & ~writes for bits in fixed]
        if pipe:
            wr, rd = ins.sched >> 5 & 7, ins.sched >> 8 & 7
            done = 1 << wr if wr < 6 else 0
            read = done | (1 << rd if rd < 6 else 0)
            if always:
                flight = {(u, k, r, b | (read if k == "R" else done)) if u == pipe else (u, k, r, b)
                          for u, k, r, b in flight}
            sources = reads & ((1 << 256) - 1)
            if sources:
                flight.add((pipe, "R", sources, read))
            if writes:
                flight.add((pipe, "W", writes, done))
        elif writes:
            predicates = writes & (127 << 256)
            latency = RRO_LATENCY if ins.form.name.startswith("RRO") else ALU_LATENCY
            fixed[latency - 1] |= writes & ~predicates
            fixed[PREDICATE_LATENCY - 1] |= predicates
        stall = SHORT_STALLS.get(ins.sched & 31, ins.sched & 15)
        out = (frozenset(flight), tuple(fixed[stall:] + [0] * min(stall, HORIZON))[:HORIZON])
        for nxt in edges[n]:
            old = incoming[nxt]
            merged = out if old is None else (
                old[0] | out[0], tuple(a | b for a, b in zip(old[1], out[1])))
            if merged != old:
                incoming[nxt] = merged
                if nxt not in queue:
                    queue.append(nxt)
    return sorted(found)
