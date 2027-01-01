"""Compare the private decode chains reached through the slot scheduler."""
import os
from pathlib import Path
import struct
import subprocess


def check(stock, read_symbols, record):
    directory = Path(os.path.relpath(stock.parent)) / 'resident'
    candidate = directory / 'slot-wide'
    subprocess.run(['make', '-s', f'BUILD={directory}',
                    'SASS_DEFINES=-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_RESIDENT_DECODE',
                    str(candidate)], check=True)

    def submit(binary, mode, mask):
        syms = read_symbols(binary)
        names = {pc: n for n, pc in syms.items() if n.startswith('k_') and '.' not in n}
        data = struct.pack('<7I', mask, 4 << 8, mode, 0, 2, 0, 0)
        p = subprocess.run([binary], input=data, capture_output=True, timeout=20, check=True)
        count, live, seq = struct.unpack_from('<IIQ', p.stderr)
        assert (live, seq) == (mask, mask.bit_count())
        end = 16 + count * struct.calcsize(record)
        assert len(p.stderr) == end + 8 + 65536
        ops = [(names[pc], (gx, gy, gz, block, regs), a)
               for pc, gx, gy, gz, block, regs, pos, a in struct.iter_unpack(record, p.stderr[16:end])]
        return p.stdout, ops

    for mode, mask, expected in ((0, 1, 80), (28, 1, 79), (0, 7, 0)):
        replies, original = submit(stock, mode, mask)
        actual, fused = submit(candidate, mode, mask)
        assert actual == replies
        i = pairs = 0
        for name, shape, args in fused:
            if name != 'k_resident_hc_q8':
                assert (name, shape) == original[i][:2]
                i += 1
                continue
            down, inject, silu = original[i:i+3]
            assert [down[0], inject[0], silu[0]] == ['k_gemv_q8_1w', 'k_gemv_q8_1w', 'k_hc_down_silu']
            assert shape == (130, 1, 1, 64, 104)
            dw, x, lo, iw, out = struct.unpack_from('<5Q', args)
            assert struct.unpack_from('<3Q4I', down[2]) == (dw, x, lo, 256, 8192, 8704, 0)
            assert struct.unpack_from('<3Q4I', inject[2]) == (iw, x, out, 4, 8192, 8704, 0)
            assert struct.unpack_from('<QIf', silu[2]) == (lo, 256, .25)
            assert lo != out and dw != iw
            i += 3
            pairs += 1
        assert i == len(original) and pairs == expected
        assert len(original) - len(fused) == 2 * expected
        print(f'Resident HC: full QMD walk mask={mask} mode={mode}: '
              f'{len(original)} -> {len(fused)}, {pairs} pairs, saved {len(original)-len(fused)}')
