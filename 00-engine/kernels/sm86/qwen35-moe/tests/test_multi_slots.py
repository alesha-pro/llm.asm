"""Drive the NASM slot fixture through full, sparse and refilled batches."""
from pathlib import Path
import struct
import subprocess
import sys


def header(op, slot, size=0):
    return struct.pack('<III', op, slot, size)


def exercise(exe, n):
    args = [exe, '--slot-stream', '--slots', str(n), '--slot-trace']
    tx = bytearray()
    expected = [({}, 0)]
    live = {}
    last = n - 1

    def command(op, slot, prompt=b'', tokens=None):
        tx.extend(header(op, slot, len(prompt)) + prompt)
        expected.append((tokens or {}, sum(1 << i for i in live)))

    def begin(slot, prompt):
        live[slot] = prompt[0]
        command(1, slot, prompt)

    def cancel(slot):
        del live[slot]
        command(3, slot)

    def step(*waiting):
        command(2, last, tokens={i: t for i, t in live.items() if i not in waiting})

    for i in reversed(range(n)):
        begin(i, bytes([65+i]))
    step()
    step()
    cancel(0)
    cancel(last)
    step()
    begin(last, b'Z' + b'x' * 1024)
    step(last)
    begin(0, b'Y' * 512)
    # With middle rows decoding, the scan wraps back to the last slot.
    if n == 2:
        step(last)
        step()
    else:
        step(0, last)
        step(last)
    step()
    step()
    if n >= 8:
        mid = n // 2
        cancel(mid)
        begin(mid, b'M' * 1537)
        step(mid)
        cancel(mid)
        begin(mid, b'!')
        step()
        step()
    for i in range(last):
        cancel(i)
    step()
    cancel(last)
    # Two slots can each prefill one full chunk. Wider workers stagger
    # prompt chunks while every prior winner keeps decoding.
    for i in range(n):
        begin(i, bytes([97+i]) * 512)
    for t in range(1, 17 if n == 2 else n + 16):
        if n == 2:
            tokens = live.copy()
            if t == 16:
                live.clear()
            command(2, 0, tokens=tokens)
            continue
        tokens = {i: token for i, token in live.items() if i < t}
        live.pop(t - 16, None)
        command(2, 0, tokens=tokens)
    assert not live
    begin(last, b'z' * 4080)
    for _ in range(7):
        step(last)
    for _ in range(15):
        step()
    final = live.copy()
    live.clear()
    command(2, 0, tokens=final)
    step()

    p = subprocess.run(args, input=tx, capture_output=True, timeout=10, check=True)
    frames = iter(struct.iter_unpack('<II', p.stdout))
    for index, want in enumerate(expected):
        tokens = {}
        for slot, value in frames:
            if slot == 0xffffffff:
                assert (tokens, value) == want, (n, index, tokens, value, want)
                break
            assert slot < n and slot not in tokens
            tokens[slot] = value
        else:
            raise AssertionError((n, index, 'missing mask'))
    assert next(frames, None) is None
    trace = p.stderr.decode().splitlines()
    assert trace[1] == f'Q4_SLOTS completed slots={n:02} prefill=00 decode={n:02} chain={n:02}'
    print(trace[1], 'all IDs, masks, cancellation, refill and exact capacity passed')


def errors(exe):
    for args in [['--slots', '2'], ['--slots', '4'], ['--slots', '8'], ['--slots', '16']]:
        n = int(args[-1])
        mask = struct.pack('<II', 0xffffffff, 0)
        for data in (header(1, n, 1) + b'a', header(2, n), header(3, n),
                     header(1, 0, 4081) + b'a'*4081):
            slot = struct.unpack_from('<I', data, 4)[0]
            p = subprocess.run([exe, '--slot-stream', *args], input=data,
                               capture_output=True, timeout=3, check=True)
            assert p.stdout == mask + struct.pack('<II', 0xfffffffe, slot) + mask
        p = subprocess.run([exe, '--slot-stream', *args], input=header(1, 0, 1),
                           capture_output=True, timeout=3)
        assert p.returncode == 1 and p.stdout == mask
    for n in (0, 1, 3, 5, 15, 17, 32, 2**32 + 2):
        p = subprocess.run([exe, '--slot-stream', '--slots', str(n)], input=b'',
                           capture_output=True, timeout=3)
        assert p.returncode == 1 and not p.stdout
    cmd = header(1, 15, 1) + b'a'
    p = subprocess.run([exe, '--slot-stream', '--slots', '16'], input=cmd*2,
                       capture_output=True, timeout=3)
    assert p.returncode == 0
    assert p.stdout == mask + struct.pack('<6I', 0xffffffff, 0x8000, 0xfffffffe, 15,
                                          0xffffffff, 0x8000)


def slot_mtp(build):
    exe = build / 'slot-wide'
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_SLOT_MTP'
    subprocess.run(['make', '-s', '-W', 'tests/slot_wide.asm', 'BUILD=' + str(build),
                    'SASS_DEFINES=' + flags,
                    str(exe)], check=True)
    engine = build / 'qwen35'
    for bad in (['--slots', '3'], ['--no-mtp'], ['--slot-http'], ['--temp', '1'],
                ['--max-seq', '2052'], ['--kv-fp32']):
        r = subprocess.run([engine, '--slot-stream', '--slot-mtp', '--max-seq', '1024',
                            '-m', '/missing', *bad], capture_output=True, timeout=5)
        assert r.returncode == 1 and b'--slot-mtp' in r.stdout, (bad, r)
    for extra, reason in [('-DMTP_K=2', b'requires MTP_K=1'),
                          ('-DPAGED_KV', b'requires PAGED_MTP')]:
        r = subprocess.run(['make', '-s', 'BUILD=' + str(build),
                            'SASS_DEFINES=' + flags + ' ' + extra, str(build / 'main.o')],
                           capture_output=True, timeout=30)
        assert r.returncode and reason in r.stderr, r.stderr
    init = struct.pack('<4I', 3, 2 << 8, 0, 0)
    step = header(2, 0)
    for commands, expected in [
            (step * 5, [{0: 101, 1: 109}, {0: 102, 1: 110}, {0: 103, 1: 111},
                        {1: 112}, {1: 113}]),
            (step + header(3, 0) + step * 2, [{0: 101, 1: 109}, {}, {1: 110}, {1: 111}])]:
        result = subprocess.run([exe], input=init + commands, capture_output=True, timeout=15)
        assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
        packets = iter(struct.iter_unpack('<II', result.stdout))
        assert next(packets) == (0xffffffff, 3)
        for turn, want in enumerate(expected):
            got = {}
            for i, token in packets:
                if i == 0xffffffff:
                    assert token == (3 if turn == 0 or 0 in want else 2)
                    break
                assert i not in got
                got[i] = token
            else:
                raise AssertionError('missing mask')
            assert got == want, (got, want)
        assert not list(packets)
        assert b'decode=02 chain=02' in result.stderr
        assert b'Q4_SLOT_MTP slot=0 accept=1' in result.stderr
        assert b'Q4_SLOT_MTP slot=1 accept=0' in result.stderr
    # Both drafts match. A stop on slot 1's next proposal must roll that row back.
    tx = struct.pack('<4I', 3, 2 << 8, 0, 1) + step * 3
    r = subprocess.run([exe], input=tx, capture_output=True, timeout=15, check=True)
    frames = list(struct.iter_unpack('<II', r.stdout))
    assert [v for i, v in frames if i == 1] == [109, 110]
    assert [v for i, v in frames if i == 0] == [101, 102, 103]
    assert frames[-1] == (0xffffffff, 1)
    assert b'Q4_SLOT_MTP slot=1 accept=1' in r.stderr
    assert b'Q4_SLOT_MTP slot=1 accept=0' in r.stderr
    for width in (4, 8, 16):
        init = struct.pack('<4I', (1 << width)-1, width << 8, 0, 0)
        r = subprocess.run([exe], input=init + step + header(3, 1) + step * 2,
                           capture_output=True, timeout=45, check=True)
        rows = list(struct.iter_unpack('<II', r.stdout))
        assert f'chain={width:02d}'.encode() in r.stderr
        for slot in range(width):
            got = [v for i, v in rows if i == slot]
            assert got == [100 + 8*slot + i for i in range(1, 2 if slot == 1 else 4)]
        assert rows[-1] == (0xffffffff, (1 << width)-3)
    print('Slot MTP: 4/8/16 linked verification and sparse refill passed')
    print('Slot MTP: paired heads, mixed acceptance, queue, EOS, cancellation and guards passed')


if __name__ == '__main__':
    for count in (2, 4, 8, 16):
        exercise(sys.argv[1], count)
    errors(sys.argv[1])
    if Path(sys.argv[1]).name == 'slot-fixture':
        slot_mtp(Path(sys.argv[1]).parent / 'mtp')
