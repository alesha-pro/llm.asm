"""Check the expert launches in the wide scheduler's submitted QMD chain."""
import os
from pathlib import Path
import struct
import subprocess


def check_moe(directory, read_symbols, record):
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_MOE_WALK -DQ4_WIDE_MOE'
    for tag, extra in [('moe', ''), ('moe-x4', ' -DQ4_MOE_X4'),
                       ('shared-down', ' -DQ4_MOE_X4 -DQ4_SHARED_DOWN'),
                       ('expert-down', ' -DQ4_MOE_X4 -DQ4_EXPERT_DOWN')]:
        build = Path(os.path.relpath(directory)) / tag
        binary = build / 'slot-wide'
        defines = flags + extra
        subprocess.run(['make', '-s', f'BUILD={build}', f'SASS_DEFINES={defines}', binary],
                       check=True)
        symbols = read_symbols(binary)
        kernels = {pc: name for name, pc in symbols.items()
                   if name.startswith('k_') and '.' not in name}
        for mask, mode in [(0x8092, 27), (0x8092, 26), (0xaaaa, 0), (0xffff, 18),
                           (0x8092, 6), (0x8090, 0), (0x8080, 0)]:
            run(binary, symbols, kernels, record, extra, mask, mode)
        print(defines, 'mixed layers, slot replacement and routed Down: OK', flush=True)
        if '-DQ4_SHARED_DOWN' in extra:
            print('Q8 shared expert: batched Gate/Up, scaled Down and HC write: OK', flush=True)


def run(binary, symbols, kernels, record, extra, mask, mode):
    order = [i for i in (*range(5, 16), *range(5)) if mask & (1 << i)]
    n = len(order)
    start = struct.pack('<4I', mask, 5 | (16 << 8), mode, 0)
    step = struct.pack('<3I', 2, 0, 0)
    replace = struct.pack('<3I', 3, 15, 0) if mode == 26 else b''
    result = subprocess.run([binary], input=start + step + replace + step,
                            capture_output=True, timeout=20, check=True)
    replies = iter(struct.iter_unpack('<iI', result.stdout))
    assert next(replies) == (-1, mask)
    plans = memoryview(result.stderr)
    for tick in range(2):
        count, live, signal = struct.unpack_from('<IIQ', plans)
        assert (live, signal) == (mask, n * (tick + 1))
        end = 16 + count * struct.calcsize(record)
        rows = struct.iter_unpack(record, plans[16:end])
        launches = [(kernels[pc], gx, gy, gz, block, regs, pos, args)
                    for pc, gx, gy, gz, block, regs, pos, args in rows]
        plans = plans[end + 8 + 64*1024:]
        states = [symbols['test_states'] + i*256 for i in order]
        if tick and replace:
            assert next(replies) == (-1, mask)
            states[order.index(15)] = symbols['replacement']
        embeds = [(struct.unpack_from('<Q', a, 16)[0], pos)
                  for name, *_, pos, a in launches if name == 'k_embed_q8_fast']
        positions = [1100 if tick and replace and i == 15 else
                     (1023 if i == 0 else 10 + i + (i % 2)*1024) + tick for i in order]
        assert embeds == list(zip(states, positions))
        assert [struct.unpack_from('<Q', a, 8)[0] - 12 for name, *_, a in launches
                if name == 'k_argmax_fast_p2'] == states
        if n < 3:
            assert not any(name in ('k_q4_moe_group', 'k_q4_moe_iq4xs_walk')
                           for name, *_ in launches)
        else:
            check_layers(launches, symbols, n, mode, extra)
        for slot in reversed(order):
            token = 901 if tick and replace and slot == 15 else slot + 101 + tick
            assert next(replies) == (slot, token)
        assert next(replies) == (-1, mask)
    assert next(replies, None) is None and not plans


def check_layers(launches, symbols, n, mode, extra):
    x4 = '-DQ4_MOE_X4' in extra
    expert = '-DQ4_EXPERT_DOWN' in extra
    batch_shared = expert or '-DQ4_SHARED_DOWN' in extra

    def buf(key):
        index = (symbols[key] - symbols['sx']) // 8
        assert 0 <= index < 26
        return 0x100000000 + (index << 26)

    down = 'k_moe_down_q4k_accum' if mode == 18 else 'k_moe_down_q5k_accum'
    names = {'k_expert_down_q4', 'k_expert_down_q5',
             'k_hc_write', 'k_router_gemv2048', 'k_q4_moe_warp', 'k_q4_moe_group',
             'k_q4_moe_iq4xs_walk', 'k_moe_down_q4k_accum', 'k_moe_down_q5k_accum',
             'k_gemv_q8_swiglu_4w', 'k_shared_gu_q8_dp4a'}
    ops = (op for op in launches if op[0] in names or
           (op[0] in ('k_gemv_q8_planar', 'k_gemv_q8_1w') and
            struct.unpack_from('<I', op[-1], 36)[0] == 3))

    def take(name, gy=1, grid=None):
        actual, gx, y, gz, block, regs, _, a = next(ops)
        assert (actual, y, gz) == (name, gy, 1), (layer, actual, y, name, gy)
        if grid:
            assert (gx, block, regs) == grid, (name, gx, block, regs, grid)
        return a

    for layer in range(40):
        grouped = mode != 6 and not (mode == 27 and layer in (1, 2, 3, 4))
        hc = take('k_hc_write', n)
        residual, _, inject = struct.unpack_from('<3Q', hc)
        if grouped:
            for i in range(n):
                router = take('k_router_gemv2048', grid=(257, 256, 40))
                assert struct.unpack_from('<2Q', router, 8) == (
                    buf('sx_norm') + i*8192, buf('sroute') + i*1024)
                assert struct.unpack_from('<Q', router, 48)[0] == buf('ssroute') + i*4
            warp = take('k_q4_moe_warp', grid=(n, 32, 32))
            assert struct.unpack_from('<3Q2I', warp) == (
                buf('sroute'), buf('sids'), buf('sprob'), 256, 8)
            jobs = take('k_q4_moe_group', 3 if x4 else 1, (n*2, 128, 32))
            assert struct.unpack_from('<2QI', jobs) == (buf('sids'), buf('s_exp_cnt'), n*8)
            if x4:
                assert struct.unpack_from('<II4xQQ', jobs, 20) == (
                    n*2, n*512, buf('sx_norm'), buf('s_moe_out'))
            walk = take('k_q4_moe_iq4xs_walk', n*2, (128, 128, 96))
            assert struct.unpack_from('<QII4QIII', walk) == (
                buf('s_exp_cnt'), n*8, 512, 0x810000000, 0x820000000,
                buf('s_moe_out' if x4 else 'sx_norm'), buf('sup'), 3, 2048, 1088)
            if expert:
                name = 'k_expert_down_q4' if mode == 18 else 'k_expert_down_q5'
                accum = take(name, (n+3)//4, (2048, 128, 72))
                assert struct.unpack_from('<IQ', accum, 60) == (n, buf('s_exp_cnt'))
            else:
                accum = take(down, n, (512, 128, 64))
            assert struct.unpack_from('<4Q5I', accum, 8) == (
                buf('sup'), buf('sx'), buf('sids'), buf('sprob'),
                2048, 512, 288 if mode == 18 else 352, 8, 0)
        if grouped and batch_shared and not (mode == 27 and layer == 5):
            hidden = take('k_gemv_q8_swiglu_4w', n, (512, 128, 64))
            assert struct.unpack_from('<2Q3I', hidden, 8) == (
                buf('sx_norm'), buf('sgate'), 512, 2048, 2176)
            shared = take('k_gemv_q8_planar', n, (512, 128, 64))
            assert struct.unpack_from('<3Q4IQ', shared) == (
                0x460000000, buf('sgate'), buf('sx'), 2048, 512, 544, 3, buf('ssroute'))
            write = take('k_hc_write', n, (8, 256, 32))
            assert struct.unpack_from('<3QI', write) == (residual, buf('sx'), inject, 2048)
            continue
        for row in reversed(range(n)):
            if not grouped:
                take('k_router_gemv2048')
                if mode != 6:
                    take('k_q4_moe_warp', grid=(1, 32, 32))
                take(down)
            offset = row if grouped else 0
            hidden = take('k_shared_gu_q8_dp4a' if mode == 6 else 'k_gemv_q8_swiglu_4w')
            assert struct.unpack_from('<Q', hidden, 8)[0] == buf('sx_norm') + row*8192
            shared = take('k_gemv_q8_planar')
            assert struct.unpack_from('<Q', shared, 16)[0] == buf('sx') + offset*8192
            assert struct.unpack_from('<Q', shared, 40)[0] == buf('ssroute') + offset*4
            assert struct.unpack_from('<3Q', take('k_hc_write')) == (
                residual + row*32768, buf('sx') + offset*8192, inject + row*16)
    assert next(ops, None) is None
