"""Check each submitted QSA chain against the slot that owns its KV planes."""
import os
import struct
import subprocess
from pathlib import Path


def check_indexed(directory, read_symbols, record):
    build = Path(os.path.relpath(directory)) / 'indexed'
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_WIDE_INDEXED'
    negative = build / 'unsupported'
    result = subprocess.run(['make', '-s', f'BUILD={negative}',
                             f'SASS_DEFINES={flags} -DPAGED_KV', negative / 'main.o'],
                            capture_output=True, text=True)
    assert result.returncode and 'Q4_WIDE_INDEXED does not support PAGED_KV' in result.stderr
    for variant, extra in ((build, ''), (build / 'blocks', ' -DQ4_BLOCKS'),
                           (build / 'radix', ' -DQ4_BLOCKS -DQ4_RADIX')):
        binary = variant / 'slot-wide'
        subprocess.run(['make', '-s', '-W', 'tests/slot_wide.asm', f'BUILD={variant}',
                        f'SASS_DEFINES={flags}{extra}', binary], check=True)
        check_plans(binary, read_symbols(binary), record)


def index_planes(slot, index):
    raw = 0x600000000 + (10*slot + index)*(16640 + 4224)*256
    return raw, raw + 16640*256


def check_plans(binary, symbols, record):
    paged = 'test_tables' in symbols
    radix = 'radix_prefill' in symbols
    kernels = {v: k for k, v in symbols.items() if k.startswith('k_') and '.' not in k}
    if not paged:
        start = struct.pack('<4I', 3, 4 << 8, 28, 0)
        resume = struct.pack('<4I', 5, 0, 4, 1)
        tail = subprocess.run([binary], input=start + resume, check=True,
                              capture_output=True, timeout=30)
        assert list(struct.iter_unpack('<iI', tail.stdout)) == [(-1, 3), (0, 101), (-1, 3)]
    cases = ((0xffff, 0), (0x801b, 0), (0x8003, 1))
    if paged:
        cases = ((0xc037, 0), (0x8027, 1))
    for mask, limit in cases:
        step = struct.pack('<3I', 2, 0, 0)
        replace = struct.pack('<3I', 3, 15, 0)
        start = struct.pack('<4I', mask, 16 << 8, 26, limit)
        result = subprocess.run([binary], input=start + step*3 + replace + step*2,
                                check=True, capture_output=True, timeout=30)
        plans = memoryview(result.stderr)
        positions = [2049, 2050, 2051, 4095, 8191, 11, 17, 35, 51, 101, 103,
                     105, 107, 109, 16383, 2051]
        slots = [i for i in range(16) if mask >> i & 1]

        def submit():
            nonlocal plans
            count, live, _ = struct.unpack_from('<IIQ', plans)
            size = 16 + count * struct.calcsize(record)
            ops = [(kernels[pc], gy, a) for pc, gx, gy, gz, block, regs, pos, a
                   in struct.iter_unpack(record, plans[16:size])]
            plans = plans[size+8+65536:]
            return live, ops

        copies = set()
        if radix:
            _, prefill = submit()
            assert any(name == 'k_idx_pool_norm_rope' for name, _, _ in prefill)
            _, save = submit()
            _, restore = submit()
            check_checkpoint(save, restore)
            for _ in range(2):
                live, ops = submit()
                (name, _, args), = ops
                assert live == mask and name == 'k_vram_copy_128'
                dst, src, words = struct.unpack_from('<QQI', args)
                assert words*4 == 20*256*1024 and dst != src
                if copies:
                    assert src == shared
                shared = src
                copies.add(dst)
            assert len(copies) == 2

        for tick in range(5):
            live, ops = submit()
            assert live == mask
            assert any(n == 'k_delta128_wide' for n, _, _ in ops) == (limit == 0)
            states = {symbols['test_states'] + i*256: i for i in slots}
            if tick >= 3:
                positions[15] = 1100 + tick - 3
                states[symbols['replacement']] = 15
                del states[symbols['test_states'] + 15*256]
            pages = check_rows(ops, slots, states, positions, symbols.get('test_tables'))
            if radix:
                if tick == 0:
                    survivor = pages[2]
                assert pages[2] == survivor
                if tick < 3:
                    assert pages[2][1] == pages[15][1] != 0
                    assert {pages[s][0] for s in (2, 15)} == copies
            if paged:
                assert len({p[0] for p in pages.values()}) == len(slots)
            positions = [p+1 for p in positions]
        assert not plans
    print(binary, 'indexed wide: 2050/2051/2052, 4K, 8K, 16K, reuse and fallback: OK')


def check_checkpoint(save, restore):
    def transfers(ops):
        return {struct.unpack_from('<QQI', a) for n, _, a in ops if n == 'k_vram_copy_128'}

    saved, restored = transfers(save), transfers(restore)
    for index in range(10):
        for plane, row, count in ((0, 2044, 7), (1, 511, 1)):
            src = index_planes(2, index)[plane] + row*256
            dst = index_planes(15, index)[plane] + row*256
            (snapshot,) = [d for d, s, words in saved if s == src and words == count*64]
            assert (dst, snapshot, count*64) in restored


def check_rows(ops, slots, states, positions, tables):
    pages = {}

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
            v = kv + (1 << 23)
            if tables:
                kv = tables + (slot*40 + layer)*4096
                v = kv + 2048
                pos, k_page, v_page, prefix = struct.unpack_from('<I4xQQQ', a, 128)
                assert pos == positions[slot] and k_page and v_page == k_page + 256*1024
                first, _ = pages.setdefault(slot, (k_page, prefix))
                assert k_page == first + (layer//4)*2*256*1024
            assert (ptr(32), ptr(40)) == (kv, v)
            raw, pool = index_planes(slot, layer//4)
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
            assert (ptr(8), ptr(16), ptr(40)) == (kv, v, state)
            if positions[slot] + 1 >= 2052:
                assert active == ['store', 'score', 'select'] and ptr(72) == topk
                assert name == 'k_flash256_dec_gqa8_sparse'
            else:
                assert active == ['store'] and name.startswith('k_attn_gate')
            active = None
    assert active is None and set(layers.values()) == {10}
    return pages
