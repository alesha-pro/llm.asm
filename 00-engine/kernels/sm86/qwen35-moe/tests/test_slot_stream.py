import struct
import subprocess as sp
import sys
import tempfile

# Run with ENGINE -m MODEL --ple-gguf PLE --gpu N --no-think.
def run(args, stderr=None):
    replies = []
    with sp.Popen(args + ['--slot-stream', '-n', '16'], stdin=sp.PIPE,
                  stdout=sp.PIPE, stderr=stderr) as p:
        def command(op=0, slot=0, prompt=b''):
            if op:
                p.stdin.write(struct.pack('<III', op, slot, len(prompt)) + prompt)
                p.stdin.flush()
            tokens = {}
            while True:
                s, token = struct.unpack('<II', p.stdout.read(8))
                if s == 0xffffffff:
                    replies.append((tokens, token))
                    return tokens, token
                assert s in (0, 1) and s not in tokens
                tokens[s] = token

        assert command() == ({}, 0)
        assert command(1, 0, b'Count from 1 to 1000.')[1] == 1
        assert command(1, 1, b'List the months of the year.')[1] == 3
        seen = set()
        for i in range(6):
            ids, live = command(2, i % 2)
            seen.update(ids)
        assert seen == {0, 1}
        assert command(3, 1) == ({}, 1)
        assert set(command(2)[0]) == {0}
        assert command(1, 1, b'Count backwards from 100.')[1] == 3
        assert command(3, 0) == ({}, 2)
        assert command(3, 1) == ({}, 0)
        assert command(2) == ({}, 0)
        p.stdin.close()
        assert p.wait(timeout=10) == 0
    return replies


def compare_heads(base, pair, args, body=False):
    reference = run([base, *args])
    with tempfile.TemporaryFile() as trace:
        actual = run([pair, *args], trace)
        trace.seek(0)
        log = trace.read()
        assert log.count(b'Q4_BATCH_HEAD k_gemm_q6_k_q8_1_b2 completed batch=2') == 1
        if not body:
            assert b'Q4_BATCH_BODY completed' not in log
        else:
            marker = b'Q4_BATCH_BODY completed batch=2 layers=40 q5k=60 q8_dp4a=70 q6k=80'
            assert log.count(marker) == 1, log[-1024:]
    assert any(len(ids) == 2 and ids[0] != ids[1] for ids, _ in reference)
    assert actual == reference, (actual, reference)
    print('Paired decode and solo continuation match the mixed baseline')


if __name__ == '__main__':
    if sys.argv[1] in ('compare-heads', 'compare-body'):
        compare_heads(sys.argv[2], sys.argv[3], sys.argv[4:])
        if sys.argv[1] == 'compare-body':
            compare_heads(sys.argv[2], sys.argv[3], [*sys.argv[4:], '--no-kq-gemm'], True)
    else:
        run(sys.argv[1:])
