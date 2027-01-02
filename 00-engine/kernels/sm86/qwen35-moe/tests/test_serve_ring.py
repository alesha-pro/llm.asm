"""Run from qwen35-moe: make test-serve-ring"""
from pathlib import Path
import json
import os
import time
import signal
import struct
import subprocess as sp
import sys
import tempfile

from ring_client import (ACK, BEGIN, CANCEL, END, ERROR, NEXT, PULL, READY, TOKEN,
                         Ring, exchange)
from test_model import fixture


def run(exe, model):
    args = [str(exe), "-m", str(model), "--serve-ring"]
    assert sp.run(args, stdin=sp.DEVNULL).returncode == 1
    stale = Ring()
    try:
        struct.pack_into("<I", stale.buf, -4, os.getpid() + 1)
        stale.shutdown()
        assert sp.run(args, stdin=stale.fd, timeout=3).returncode == 1
    finally:
        stale.close()
    ring = Ring()
    p = sp.Popen(args, stdin=ring.fd)
    try:
        # Fill all four slots, collect in FIFO order, wrap many times.
        for rid in range(2**40, 2**40 + 16):
            payload = struct.pack("<If", 2, 0.) + b"abc"
            offsets = [ring.submit(BEGIN, rid, payload)]
            offsets.extend(ring.submit(NEXT, rid) for _ in range(3))
            results = [ring.collect(off, p) for off in offsets]
            assert results == [(READY, rid, struct.pack("<II", 1, 0)),
                               (TOKEN, rid, b"abc"), (TOKEN, rid, b" "), (END, rid, b"")]
        assert exchange(p, ring, NEXT, 4) == (ERROR, b"")
        assert exchange(p, ring, BEGIN, 5, payload)[0] == READY
        assert exchange(p, ring, CANCEL, 5) == (ACK, b"")
        assert exchange(p, ring, NEXT, 5) == (ERROR, b"")
        assert exchange(p, ring, BEGIN, 6, bytes(8)) == (ERROR, b"")
        assert exchange(p, ring, BEGIN, 7, payload)[0] == READY
        # An old credit must never consume a token of a new request.
        assert exchange(p, ring, PULL, 5) == (ERROR, b"")
        assert exchange(p, ring, PULL, 6) == (ERROR, b"")
        for kind in (NEXT, CANCEL, PULL, 0xffff):
            assert exchange(p, ring, kind, 6) == (ERROR, b"")
        assert exchange(p, ring, PULL, 7) == (TOKEN, b"abc")
        stream = ring.start(p, 8, struct.pack("<If", 12, 0.) + b"abc", 4)
        assert stream.recv()[0] == READY
        # Stop reading after READY. All four replies must become available
        # independently, and the producer must not overwrite the oldest.
        deadline = time.monotonic() + 3
        while not all(ring.buf[off] == 2 for off in stream.pending):
            assert time.monotonic() < deadline
            time.sleep(.001)
        assert len(stream.pending) == 4
        assert stream.recv(wait=False) == (TOKEN, b"abc")
        try:
            ring.start(p, 9, payload)
        except ValueError:
            pass
        else:
            raise AssertionError("overwrote pending work")
        assert stream.cancel() == (ACK, b"")
        assert exchange(p, ring, NEXT, 8) == (ERROR, b"")
        # Cancel before either a rejected or an accepted BEGIN can reply.
        oversized = struct.pack("<If", 2, 0.) + b"x" * 2049
        assert exchange(p, ring, BEGIN, 90, oversized) == (ERROR, b"")
        for rid, prompt in ((91, oversized), (9, payload)):
            p.send_signal(signal.SIGSTOP)
            assert os.WIFSTOPPED(os.waitpid(p.pid, os.WUNTRACED)[1])
            try:
                stream = ring.start(p, rid, prompt)
                assert stream.recv(wait=False) is None
                assert stream.cancel(wait=False) is None
            finally:
                p.send_signal(signal.SIGCONT)
            assert stream.recv() == (ACK, b"")
            assert ring.active is None

        # Force an early END with three credits beyond the fixture context.
        stream = ring.start(p, 10, struct.pack("<If", 2060, 0.) + b"abc", 4)
        assert stream.recv()[0] == READY
        assert stream.recv() == (TOKEN, b"abc")
        for _ in range(2047):
            assert stream.recv() == (TOKEN, b" ")
        assert stream.recv() == (END, b"")
        assert not stream.pending
        stream = ring.start(p, 11, payload, 4)
        assert stream.recv()[0] == READY and stream.peak == 3
        assert stream.recv() == (TOKEN, b"abc")
        assert stream.recv() == (TOKEN, b" ")
        assert stream.recv() == (END, b"")
        # Credits withdrawn before claim produce ACKs without decoding.
        assert exchange(p, ring, BEGIN, 12, payload)[0] == READY
        p.send_signal(signal.SIGSTOP)
        assert os.WIFSTOPPED(os.waitpid(p.pid, os.WUNTRACED)[1])
        try:
            off = ring.submit(PULL, 12)
            struct.pack_into("<I", ring.buf, off + 4, 1)
        finally:
            p.send_signal(signal.SIGCONT)
        assert ring.collect(off, p) == (ACK, 12, b"")
        assert exchange(p, ring, PULL, 12) == (TOKEN, b"abc")
        ring.shutdown()
        assert p.wait(timeout=3) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        ring.close()
    bench = [sys.executable, "-B", "tests/bench_serve.py", "--engine", str(exe),
             "-m", str(model), "--raw", "--prompt", "abc", "-n", "32"]
    ref = model.with_suffix(".jsonl")
    ref.write_bytes(sp.check_output(bench))
    for depth in (1, 2, 3, 4):
        rows = sp.check_output(bench + ["--ring", "--depth", str(depth),
                                       "--reference", str(ref)])
        assert all(json.loads(r)["peak_inflight"] == depth for r in rows.splitlines())


if __name__ == "__main__":
    signal.alarm(40)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "model.gguf"
        fixture(model, (0, 0, 1))
        run(Path(sys.argv[1]).resolve(), model)
        print("ABI ring and pipe tests passed")
