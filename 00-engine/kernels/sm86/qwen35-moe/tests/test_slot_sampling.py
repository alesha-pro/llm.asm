"""Drive the slot scheduler and host sampler with known FP32 logits."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_model import fixture


def reference(prompt, seed, temp=1, k=2, p=1):
    history = bytearray(prompt)
    x = seed + 1
    mask = (1 << 64) - 1
    for _ in range(16):
        x ^= x >> 12
        x ^= (x << 25) & mask
        x ^= x >> 27
        draw = ((x * 0x2545f4914f6cdd1d & mask) >> 11) / 2**53
        scores = {t: v / 2 if t in history[-64:] else v
                  for t, v in zip(b'ABC', (4, 4, 3))}
        ids = sorted(scores, key=scores.get, reverse=True)[:k]
        mass = [math.exp(scores[i] / temp) for i in ids]
        total = 0
        for v in mass:
            total += v
            if total >= p * sum(mass):
                break
        draw *= total
        for i, v in zip(ids, mass):
            draw -= v
            if draw < 0:
                history.append(i)
                break
    return history[-16:]


def frame(op, slot=0, data=b''):
    return struct.pack('<III', op, slot, len(data)) + data


def replies(data, expected):
    frames = iter(struct.iter_unpack('<II', data))
    for i, want in enumerate(expected):
        tokens = {}
        for slot, value in frames:
            if slot == 0xffffffff:
                assert (tokens, value) == want, (i, tokens, value, want)
                break
            assert slot not in tokens
            tokens[slot] = value
        else:
            raise AssertionError(f'missing reply {i}')
    assert not list(frames)


def exercise(exe):
    args = [exe, '--slot-stream', '--slots', '16', '--slot-trace']
    tx = bytearray()
    expected = [({}, 0)]
    live = {}

    def send(op, slot=0, data=b'', tokens=None):
        tx.extend(frame(op, slot, data))
        expected.append((tokens or {}, sum(1 << i for i in live)))

    def begin(slot, prompt, seed=None):
        live[slot] = reference(prompt, 42 if seed is None else seed)
        if seed is None:
            send(1, slot, prompt)
        else:
            send(4, slot, struct.pack('<I', seed) + prompt)

    def steps(count):
        for _ in range(count):
            tokens = {s: ids.pop(0) for s, ids in live.items()}
            for s in tokens:
                if not live[s]:
                    del live[s]
            send(2, tokens=tokens)

    begin(15, b'A' * 513, 0xffffffff)
    send(2)  # no draw until the final chunk
    begin(0, b'B')
    steps(3)
    for slot, data in [(0, b'busy!'), (2, b'123'), (2, b'1234'), (16, b'outofrange')]:
        send(4, slot, data, {0xfffffffe: slot})
    del live[15]
    send(3, 15)
    begin(15, b'A' * 513, 0)  # replay the prompt with a fresh seed
    send(2, tokens={0: live[0].pop(0)})
    steps(16)
    begin(0, b'A' + b'x' * 64, 0)
    begin(15, b'A' + b'x' * 63, 0)
    steps(16)
    begin(15, b'B')
    steps(16)

    begin(0, b'X', 0)
    steps(16)
    live[0] = reference(b'X', 42)[:4]
    send(6, 0, struct.pack('<II', 4, 0) + b'X')
    begin(15, b'X')
    steps(16)
    result = subprocess.run(args + ['--sample'], input=tx, capture_output=True,
                            timeout=10, check=True)
    replies(result.stdout, expected)
    assert b'decode=02 chain=00' in result.stderr
    print('Opcode 6 used the default seed and its own limit after BEGIN_SEEDED')

    greedy = frame(4, 0, b'0000A') + frame(1, 0, b'X') + frame(1, 1, b'Y') + frame(2) * 2
    result = subprocess.run(args, input=greedy, capture_output=True, timeout=10, check=True)
    assert b'decode=02 chain=02' in result.stderr
    replies(result.stdout, [({}, 0), ({0xfffffffe: 0}, 0), ({}, 1), ({}, 3),
                            ({0: 88, 1: 89}, 3), ({0: 88, 1: 89}, 3)])
    for data in (b'0', b'0000'):
        truncated = struct.pack('<III', 4, 0, 5) + data
        result = subprocess.run(args + ['--sample'], input=truncated, capture_output=True, timeout=10)
        assert result.returncode == 1
    print('Slot sampling matched top-2 draws, penalty window, cancel, replay and greedy replies')


def options(exe):
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / 'fixture.gguf'
        fixture(model, (12, 12, 13))
        args = [exe, '-m', model, '--inspect', '--slot-stream', '--temp', '1', '--top-k', '2']
        assert subprocess.check_output(args + ['--seed', '0'], timeout=10).startswith(b'tensor count')
        for bad in (['--top-k', '3'], ['--top-p', '.9'], ['--slot-http'], ['--seed', '4294967296']):
            result = subprocess.run(args + bad, capture_output=True, timeout=10)
            assert result.returncode == 1 and b'Slot sampling:' in result.stdout, bad
    print('Slot sampling CLI accepted top-2 and rejected unsupported options')


def http_sampling(exe):
    args = [exe, '--slot-http-sampling']
    tx, rx = bytearray(), bytearray()

    def ack(mask, count=None):
        data = b'' if count is None else struct.pack('<I', count)
        rx.extend(struct.pack('<IIQ', 0x1104, len(data), mask) + data)

    def sample(slot, prompt, seed, temp, k, p, mask):
        tx.extend(frame(11, slot, struct.pack('<IIfIf', 16, seed, temp, k, p) + prompt))
        ack(mask, len(prompt))
        return reference(prompt, seed, temp, k, p)

    def advance(slot, token, mask):
        tx.extend(frame(5, 0, struct.pack('<I', 1 << slot)))
        rx.extend(struct.pack('<IIQB', 0x1102, 1, slot, token))
        ack(mask)

    ack(0)
    a = (b'A', 0xffffffff, .5, 3, .75)
    b = (b'B', 0, 2., 2, 1.)
    first = sample(0, *a, 1)
    advance(0, first[0], 1)
    prefix = struct.pack('<IIfIf', 16, 1, 1., 2, 1.)
    for slot, payload in [(0, prefix+b'busy'), (2, prefix+b'x'), (1, b'x'), (1, prefix)]:
        tx.extend(frame(11, slot, payload))
        ack(1, 0)
    for limit, temp, k, p in [(0, 1, 2, 1), (2049, 1, 2, 1), (1, 0, 2, 1),
                              (1, 3, 2, 1), (1, float('nan'), 2, 1), (1, 1, 0, 1),
                              (1, 1, 5, 1), (1, 1, 2, -.1), (1, 1, 2, float('inf'))]:
        tx.extend(frame(11, 1, struct.pack('<IIfIf', limit, 1, temp, k, p) + b'x'))
        ack(1, 0)
    advance(0, first[1], 1)
    tx.extend(frame(3, 0))
    ack(0)
    for left, right in [(a, b), (b, a)]:
        x = sample(0, *left, 1)
        y = sample(1, *right, 3)
        for i in range(16):
            advance(1, y[i], 3 if i < 15 else 1)
            advance(0, x[i], 3 if i < 15 else 0)
    tx.extend(struct.pack('<IIII', 1, 0, 1, 1) + b'X')
    ack(1, 1)
    advance(0, ord('X'), 0)
    result = subprocess.run(args, input=tx, capture_output=True, check=True, timeout=10)
    assert result.stdout == rx, 'slot HTTP sample pieces, ACKs or live mask changed'
    truncated = frame(11, 0, prefix + b'x')
    for cut in (14, 18, 32):
        result = subprocess.run(args, input=truncated[:cut], capture_output=True, timeout=10)
        assert result.returncode == 1
    print('HTTP sampled pieces matched after rejection, masked steps, cancel, swap and greedy reuse')


def topk(build):
    exe = build / 'slot-sampler'
    engine = build / 'qwen35'
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_SAMPLE -DQ4_SLOT_TOPK -DSERVE_REPLAY'
    subprocess.run(['make', '-s', '-W', 'tests/slot_http.asm', f'BUILD={build}',
                    f'SASS_DEFINES={flags}', engine, exe, build / 'slot-prompt'], check=True)
    http_sampling(exe)
    # The fixture sets a non-unit penalty, which requires the FP64 fallback.
    a = frame(10, 0, struct.pack('<IfIf', 1, .5, 3, .75) + b'A')
    b = frame(10, 1, struct.pack('<IfIf', 42, 2, 3, 1.) + b'B')
    tx = a + b + frame(2) + frame(3, 0) + frame(3, 1)
    expected = [({}, 0), ({}, 1), ({}, 3), ({0: reference(b'A', 1, .5, 3, .75)[0],
                                            1: reference(b'B', 42, 2, 3, 1.)[0]}, 3),
                ({}, 2), ({}, 0)]
    for bad in (b'x' * 16, struct.pack('<IfIf', 0, 0, 2, 1.) + b'x',
                struct.pack('<IfIf', 0, 1, 2, float('nan')) + b'x'):
        tx += frame(10, 0, bad)
        expected.append(({0xfffffffe: 0}, 0))
    tx += b + a + a + frame(2) * 16
    expected.extend([({}, 2), ({}, 3), ({0xfffffffe: 0}, 3)])
    for i, (left, right) in enumerate(zip(reference(b'A', 1, .5, 3, .75),
                                          reference(b'B', 42, 2, 3, 1.))):
        expected.append(({0: left, 1: right}, 3 if i < 15 else 0))
    tx += frame(1, 0, b'A') + frame(2) * 16
    expected.append(({}, 1))
    expected.extend(({0: tok}, int(i < 15)) for i, tok in enumerate(reference(b'A', 42)))
    r = subprocess.run([exe, '--slot-stream', '--sample', '--slot-trace'], input=tx,
                       capture_output=True, check=True, timeout=10)
    replies(r.stdout, expected)
    assert b'decode=02 chain=02' in r.stderr and b'Q4_SLOT_TOPK draw' not in r.stderr
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / 'fixture.gguf'
        fixture(model, (12, 12, 13))
        args = [engine, '-m', model, '--inspect', '--slot-stream', '--temp', '1',
                '--top-k', '4', '--top-p', '.8']
        assert subprocess.check_output(args, timeout=10).startswith(b'tensor count')
        subprocess.run([build / 'slot-prompt', model], check=True, timeout=10)
        print('Slot HTTP launch descriptors matched greedy and sampled prefill and reusable decode')
        http = [engine, '-m', model, '--inspect', '--slot-http-sampling']
        assert subprocess.check_output(http, timeout=10).startswith(b'tensor count')
        for bad in (['--temp', '1'], ['--slot-stream'], ['--slot-http'], ['--slot-http-sampling']):
            result = subprocess.run(http + bad, capture_output=True, timeout=10)
            assert result.returncode == 1 and b'Slot sampling:' in result.stdout, bad
    print('Slot top-k/p: mixed policies, linked penalty fallback, rejection, replay and reset passed')


if __name__ == '__main__':
    exercise(sys.argv[1])
    options(sys.argv[2])
    topk(Path(sys.argv[2]).parent / "topk")
