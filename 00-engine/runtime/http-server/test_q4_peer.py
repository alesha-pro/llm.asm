#!/usr/bin/env python3
"""Test-only slot peer: one input byte per prompt token, repeat the first."""
import struct
import sys
import time

assert sys.argv[1:] == ["--slot-http", "--no-think"]
reader = sys.stdin.buffer
writer = sys.stdout.buffer
live = {}


def frame(kind, slot, data=b""):
    writer.write(struct.pack("<IIQ", kind, len(data), slot) + data)


ack = b""
while True:
    frame(0x1104, sum(1 << s for s in live), ack)
    writer.flush()
    header = reader.read(12)
    if not header:
        break
    op, slot, size = struct.unpack("<III", header)
    ack = b""
    assert slot < 2 and (op == 1 or size == 0)
    if op == 1:
        limit, = struct.unpack("<I", reader.read(4))
        prompt = reader.read(size)
        assert slot not in live and len(prompt) == size and size > 0
        accepted = size + limit <= 4096
        ack = struct.pack("<I", size if accepted else 0)
        if accepted:
            live[slot] = (prompt[:1], limit)
    elif op == 2:
        time.sleep(.002)
        for s, (piece, left) in list(live.items()):
            frame(0x1102, s, piece)
            if left == 1:
                del live[s]
            else:
                live[s] = (piece, left - 1)
    else:
        assert op == 3
        del live[slot]
