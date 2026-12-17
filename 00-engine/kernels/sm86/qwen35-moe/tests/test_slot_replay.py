"""Check cache ownership, limits and replies through the slot HTTP protocol."""
from pathlib import Path
import struct
import subprocess
import sys


def exercise(exe, replay):
    tx, rx, encoded = bytearray(), bytearray(), bytearray()

    def reply(kind, owner, data=b''):
        rx.extend(struct.pack('<IIQ', kind, len(data), owner) + data)

    def begin(slot, prompt, limit, mask, *, hit=False, overflow=False):
        tx.extend(struct.pack('<IIII', 1, slot, len(prompt), limit) + prompt)
        reply(0x1104, mask, struct.pack('<I', 0 if overflow else len(prompt)))
        if not (replay and hit):
            encoded.extend(prompt[:1])

    def cancel(slot, mask):
        tx.extend(struct.pack('<III', 3, slot, 0))
        reply(0x1104, mask)

    def step(slot, piece):
        tx.extend(struct.pack('<III', 2, 0, 0))
        reply(0x1102, slot, piece)
        reply(0x1104, 0)

    reply(0x1104, 0)
    begin(0, b'abc', 2, 1)
    begin(1, b'abc', 3, 3)  # same bytes, different owner
    for slot, prompt, limit in [(0, b'busy', 2), (16, b'invalid', 1)]:
        tx.extend(struct.pack('<IIII', 1, slot, len(prompt), limit) + prompt)
        reply(0x1104, 3, struct.pack('<I', 0))
    cancel(1, 1)
    for limit in (0, 2049):
        tx.extend(struct.pack('<IIII', 1, 1, 1, limit) + b'x')
        reply(0x1104, 1, struct.pack('<I', 0))
    begin(1, b'def', 2, 3)
    cancel(0, 2)
    begin(0, b'abc', 1, 3, hit=True)
    cancel(1, 1)
    step(0, b'a')
    begin(0, b'abd', 1, 1)  # same length, different final byte
    step(0, b'a')
    begin(1, b'x' * 4096, 1, 0, overflow=True)
    begin(1, b'def', 1, 2, hit=True)
    step(1, b'd')
    long_prompt = b'z' * 2049
    begin(0, long_prompt, 1, 1)
    cancel(0, 0)
    begin(0, long_prompt, 2048, 0, hit=True, overflow=True)
    begin(0, long_prompt, 1, 1, hit=True)
    cancel(0, 0)

    begin(15, b'Q', 2, 0x8000)
    begin(8, b'r' * 4096, 1, 0x8000, overflow=True)
    begin(8, b'R', 1, 0x8100)
    tx.extend(struct.pack('<III', 2, 0, 0))
    reply(0x1102, 8, b'R')
    reply(0x1102, 15, b'Q')
    reply(0x1104, 0x8000)
    step(15, b'Q')
    begin(15, b'Q', 1, 0x8000, hit=True)
    step(15, b'Q')

    result = subprocess.run([exe, '--slot-http', '--slots', '16'], input=tx, capture_output=True,
                            timeout=10, check=True)
    assert result.stdout == rx, 'token, live mask or prompt count changed'
    assert result.stderr == encoded, (result.stderr, encoded)
    print(exe.name, len(encoded), 'turns encoded; reply bytes matched')


if __name__ == '__main__':
    exercise(Path(sys.argv[1]), False)
    exercise(Path(sys.argv[2]), True)
