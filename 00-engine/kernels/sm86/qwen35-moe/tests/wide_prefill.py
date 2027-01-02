"""Drive masked STEP through a real ragged graph with the host QMD fixture."""
import os
import struct
import subprocess
from pathlib import Path


def check_prefill(directory, read_symbols, record):
    build = Path(os.path.relpath(directory)) / 'ragged'
    binary = build / 'slot-wide'
    flags = '-DQ4_MIXED -DQ4_HTTP -DQ4_BATCH_WIDE -DQ4_RAGGED_PREFILL'
    subprocess.run(['make', '-s', f'BUILD={build}', f'SASS_DEFINES={flags}', binary],
                   check=True)
    for extra in ('-DQ4_BLOCKS', '-DQ4_BLOCKS -DQ4_RADIX'):
        negative = build / 'unsupported'
        result = subprocess.run(['make', '-s', f'BUILD={negative}',
                                 f'SASS_DEFINES={flags} {extra}', negative / 'main.o'],
                                capture_output=True, text=True)
        assert result.returncode and 'Q4_RAGGED_PREFILL requires contiguous KV' in result.stderr
    symbols = read_symbols(binary)
    kernels = {v: k for k, v in symbols.items() if k.startswith('k_') and '.' not in k}
    # Slot 3 does not fit the 64-token budget. The second case parks
    # slots 0 and 2. Slot 4 is below the HMMA threshold.
    for width, mask, order in [(8, 15, [0, 1, 2]), (8, 10, [1, 3]),
                                (8, 17, [0, 4]), (2, 3, [0, 1])]:
        active = 31 if width == 8 else 3
        start = struct.pack('<4I', active, width << 8, 0, 0)
        step = struct.pack('<4I', 5, 0, 4, mask)
        result = subprocess.run([binary], input=start+step, capture_output=True,
                                check=True, timeout=20)
        assert list(struct.iter_unpack('<iI', result.stdout)) == [
            (-1, active), *((i, 1) for i in order), (-1, active)]
        plans = memoryview(result.stderr)
        graphs = []
        while plans:
            count, live, _ = struct.unpack_from('<IIQ', plans)
            end = 16 + count * struct.calcsize(record)
            assert live == active
            graphs.append([(kernels[pc], gy, pos, a) for pc, gx, gy, gz, block, regs, pos, a
                           in struct.iter_unpack(record, plans[16:end])])
            plans = plans[end+8+65536:]
        assert len(graphs) == 2*len(order)
        check_views(graphs[::2], symbols, order, packed=mask != 17)
    print('ragged prefill: packed HC and first GDN QKV/Z, masked STEP, token budget and short fallback: OK')


def check_views(graphs, symbols, order, packed):
    lengths = [17, 31, 16, 19, 15]
    total = sum(lengths[i] for i in order)
    offset = 0
    for slot, graph in zip(order, graphs):
        n = lengths[slot]
        first = next(i for i, op in enumerate(graph) if op[0] == 'k_hc_gate_mean')
        boundary = next(i for i, op in enumerate(graph) if op[0] == 'k_hc_write')
        prefix = graph[:min(first, boundary)]
        if offset == 0:
            group = total if packed else n
            digest = 0
            for i in order if packed else [slot]:
                for _ in range(lengths[i]):
                    digest = (31*digest + 100 + i) & 0xffffffff
            assert graph[0][:3] == ('k_embed_q8_fast', group, digest)
            assert graph[1][:2] == ('k_hc_broadcast', group)
            residual = struct.unpack_from('<Q', graph[1][3], 8)[0]
            if group >= 16:
                down, = [a for name, _, _, a in prefix if name == 'k_gemm_q8_0_hmma_sm86'
                         and struct.unpack_from('<2I', a, 32) == (256, 8192)]
                assert struct.unpack_from('<2I', down, 32) == (256, 8192)
                assert struct.unpack_from('<I', down, 48)[0] == group
                norm = struct.unpack_from('<Q', down, 16)[0]
        else:
            assert not any(name in ('k_embed_q8_fast', 'k_hc_norm4', 'k_hc_down_silu')
                           for name, *_ in prefix)
        if offset:
            assert boundary < first
        else:
            assert graph[first][1] == group
            if packed:
                assert struct.unpack_from('<Q', graph[first][3])[0] == norm
        if packed:
            gdn = graph[:boundary]
            projections = [a for name, _, _, a in gdn if name == 'k_gemm_q5k_hmma_sm86']
            if offset == 0:
                assert [struct.unpack_from('<II', a, 32) for a in projections] == [
                    (8192, 2048), (4096, 2048)]
                assert all(struct.unpack_from('<I', a, 48)[0] == total for a in projections)
                qkv, z = [struct.unpack_from('<Q', a)[0] for a in projections]
                mixed = struct.unpack_from('<Q', graph[first][3], 16)[0]
                assert all(struct.unpack_from('<Q', a, 16)[0] == mixed for a in projections)
            else:
                assert not projections
            conv = next(a for name, _, _, a in gdn if name == 'k_conv4_l2_fused')
            gate = next(a for name, _, _, a in gdn if name == 'k_rmsnorm_sigmoid_heads')
            assert struct.unpack_from('<Q', conv)[0] == qkv + offset*8192*4
            assert struct.unpack_from('<Q', gate, 16)[0] == z + offset*4096*4
            scalars = [a for name, gy, _, a in gdn if name == 'k_gemv_q8_1w' and gy == n]
            assert [struct.unpack_from('<Q', a, 8)[0] for a in scalars] == [mixed + offset*2048*4]*2
        write = next(a for name, _, _, a in graph if name == 'k_hc_write')
        assert struct.unpack_from('<Q', write)[0] == residual + offset*32768
        state = symbols['test_states'] + slot*256
        qk = [a for name, _, _, a in graph if name == 'k_qk_norm_rope_kv_half']
        assert len(qk) == 10 and all(struct.unpack_from('<Q', a, 72)[0] == state for a in qk)
        assert any(name == 'k_ple_conv_add' and struct.unpack_from('<I', a, 44)[0] == n
                   for name, _, _, a in graph)
        if packed:
            offset += n
