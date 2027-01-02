"""Check each submitted QSA chain against the slot that owns its KV planes."""
import os
import struct
import subprocess
from pathlib import Path


def check_indexed(directory, read_symbols, record):
    build = Path(os.path.relpath(directory)) / 'indexed'
    binary = build / 'slot-wide'
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_WIDE_INDEXED'
    subprocess.run(['make', '-s', f'BUILD={build}', f'SASS_DEFINES={flags}', binary],
                   check=True)
    for extra in ('-DQ4_BLOCKS', '-DQ4_BLOCKS -DQ4_RADIX'):
        negative = build / 'unsupported'
        result = subprocess.run(['make', '-s', f'BUILD={negative}',
                                 f'SASS_DEFINES={flags} {extra}', negative / 'main.o'],
                                capture_output=True, text=True)
        assert result.returncode and 'Q4_WIDE_INDEXED requires contiguous KV' in result.stderr
    symbols = read_symbols(binary)
    kernels = {v: k for k, v in symbols.items() if k.startswith('k_') and '.' not in k}
    start = struct.pack('<4I', 3, 4 << 8, 28, 0)
    resume = struct.pack('<4I', 5, 0, 4, 1)
    tail = subprocess.run([binary], input=start + resume, check=True,
                          capture_output=True, timeout=30)
    assert list(struct.iter_unpack('<iI', tail.stdout)) == [(-1, 3), (0, 101), (-1, 3)]
    for mask, limit in ((0xffff, 0), (0x801b, 0), (0x8003, 1)):
        step = struct.pack('<3I', 2, 0, 0)
        replace = struct.pack('<3I', 3, 15, 0)
        start = struct.pack('<4I', mask, 16 << 8, 26, limit)
        result = subprocess.run([binary], input=start + step*3 + replace + step*2,
                                check=True, capture_output=True, timeout=30)
        plans = memoryview(result.stderr)
        positions = [2049, 2050, 2051, 4095, 8191, 11, 17, 35, 51, 101, 103,
                     105, 107, 109, 111, 4096]
        slots = [i for i in range(16) if mask >> i & 1]
        for tick in range(5):
            count, live, _ = struct.unpack_from('<IIQ', plans)
            assert live == mask
            size = 16 + count * struct.calcsize(record)
            ops = [(kernels[pc], gy, a) for pc, gx, gy, gz, block, regs, pos, a
                   in struct.iter_unpack(record, plans[16:size])]
            plans = plans[size+8+65536:]
            assert any(n == 'k_delta128_wide' for n, _, _ in ops) == (limit == 0)
            states = {symbols['test_states'] + i*256: i for i in slots}
            if tick >= 3:
                positions[15] = 1100 + tick - 3
                states[symbols['replacement']] = 15
                del states[symbols['test_states'] + 15*256]
            check_rows(ops, slots, states, positions)
            positions = [p+1 for p in positions]
        assert not plans
    print('indexed wide: private raw/pool K, 2050/2051/2052, 4K, 8K, reuse and fallback: OK')


def check_rows(ops, slots, states, positions):
    def ptr(offset):
        return struct.unpack_from('<Q', a, offset)[0]

    layers = dict.fromkeys(slots, 0)
    active = None
    for name, gy, a in ops:
        if name == 'k_qk_norm_rope_kv_half':
            assert active is None and gy == 1
            state = ptr(72)
            slot = states[state]
            layer = 4*layers[slot]+3
            layers[slot] += 1
            kv = 0x1000000000 + (slot << 30) + (layer << 24)
            assert (ptr(32), ptr(40)) == (kv, kv + (1 << 23))
            raw = 0x600000000 + (10*slot + layer//4)*(8448 + 2176)*256
            pool = raw + 8448*256
            active = []
        elif name == 'k_idx_store_and_pool_b1':
            assert (ptr(8), ptr(16), ptr(32)) == (raw, pool, state)
            active.append('store')
        elif name == 'k_idx_score_vec':
            assert (ptr(8), ptr(24)) == (pool, state)
            scores = ptr(16)
            active.append('score')
        elif name == 'k_idx_topk_512':
            assert (ptr(0), ptr(16)) == (scores, state)
            topk = ptr(8)
            active.append('select')
        elif name in ('k_attn_gate_256_half', 'k_attn_gate_256_stripes',
                      'k_flash256_dec_gqa8_sparse'):
            assert (ptr(8), ptr(16), ptr(40)) == (kv, kv + (1 << 23), state)
            if positions[slot] + 1 >= 2052:
                assert active == ['store', 'score', 'select'] and ptr(72) == topk
                assert name == 'k_flash256_dec_gqa8_sparse'
            else:
                assert active == ['store'] and name.startswith('k_attn_gate')
            active = None
    assert active is None and set(layers.values()) == {10}
