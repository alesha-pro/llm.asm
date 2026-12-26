"""Verify Qwen4 prefill/decode framing against an independent state model."""
import hashlib
import os
import random
import signal
import struct
import subprocess
import sys

from test_handoff_gpu import burst, cache_state, exchange, request, written

U32 = 2**32 - 1


def reference(tag, tokens, limit, stride, stop=U32):
    state = bytearray(1216)
    keys, values = bytearray(), bytearray()
    prev = [U32, U32]
    todo = list(tokens)
    result = bytearray()
    for pos in range(len(tokens) + limit - 1):
        token = todo[pos]
        seed = (3 * prev[0] + prev[1] + token + pos) & 255
        prev[:] = [prev[1], token]
        for i in range(len(state)):
            state[i] = (state[i] + seed + (1216 - i)*11) & 255
        x = (seed + state[640]) & 255
        keys.extend(bytes([x]) * stride)
        values.extend(bytes([255 - x]) * stride)
        if pos + 1 < len(tokens):
            continue
        residual = bytes([x]) * 64
        if pos + 1 == len(tokens):
            wire = state[:320] + keys + values + state[320:] + residual
        score = sum(prev)
        for byte in state + residual + keys + values:
            score = ((score * 16777619) ^ byte) & U32
        winner = score % 251
        result += struct.pack("<QII", tag, pos + 1 - len(tokens), winner)
        if winner == stop:
            break
        todo.append(winner)
    return wire, result


def check_pipe(binary, role, mode, sequence, stride, expected_bytes):
    signal.alarm(15)
    with subprocess.Popen([binary, role + mode], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as prefill:
        with subprocess.Popen([binary, "d" + mode], stdin=prefill.stdout,
                              stdout=subprocess.PIPE) as decode:
            prefill.stdout.close()
            for tag, prompt in enumerate(sequence):
                ids, _ = exchange(prefill.stdin, decode.stdout, tag, request(tag, prompt))
                oracle = reference(tag, prompt, 3, stride)[1]
                assert ids == [t for _, _, t in struct.iter_unpack("<QII", oracle)]
            assert written(prefill) == expected_bytes
            prefill.stdin.close()
            assert prefill.wait(5) == decode.wait(5) == 0
            assert not decode.stdout.read()
    signal.alarm(0)
    print("live pipe: append, repeat, partial chunk, changed prefix and local control matched", role + mode)


def run(binary):
    def invoke(role, data, good=True, reason=None):
        child = subprocess.run([binary, role], input=data, capture_output=True, timeout=10)
        assert child.returncode == (0 if good else 23), (role, child.returncode, child.stderr)
        if not good:
            assert not child.stdout
            if reason:
                assert reason in child.stderr, child.stderr
        return child.stdout

    rng = random.Random(240)
    for mode, stride in (("f", 128), ("h", 64)):
        frames, stream, expected = [], bytearray(), bytearray()
        for tag, n in enumerate((1, 2, 3, 15, 16, 17, 255, 256, 259, 526, 1), 2**40):
            prompt = rng.choices(range(251), k=n)
            count = min(7, 528 - n)
            req = request(tag, prompt, count)
            payload, reply = reference(tag, prompt, count, stride)
            frame = invoke("p" + mode, req)
            assert frame[:8] == b"Q4PDv001" and frame[8:32] == req[:24]
            assert struct.unpack_from("<II", frame, 32) == tuple(([U32] + prompt)[-2:])
            assert struct.unpack_from("<Q", frame, 40)[0] == len(payload)
            assert struct.unpack_from("<QQ", frame, 48) == (5, 0)
            assert struct.unpack_from("<12Q", frame, 160) == (
                3, 2, stride, 16, 64, 256, 251, 16, int(mode == "h"), 1, 0, 0)
            for offset, length, byte in [(64, 65, 42), (96, 59, 52), (128, 128, 17)]:
                assert frame[offset:offset + 32] == hashlib.sha256(bytes([byte])*length).digest()
            assert frame[256:-32] == payload
            assert frame[-32:] == hashlib.sha256(frame[:-32]).digest()
            frames.append(frame)
            stream += req
            expected += reply
        assert invoke("p" + mode, stream) == b"".join(frames)
        assert invoke("c" + mode, stream) == expected
        # The decoder must be able to complete the next pool from a
        # partial group, even after it generated past the previous prompt.
        for tail in range(4):
            ids = list(range(16 + 4 + tail))
            req = request(0, ids[:16], 5) + request(1, ids, 6)
            full = invoke("p" + mode + "i", req)
            plain = invoke("p" + mode, req)
            assert len(full) == len(plain) + (4 + 5 + tail) * 256
            append = invoke("a" + mode + "i", req)
            assert len(full) - len(append) == 32 * stride + 4 * 256
            local = invoke("c" + mode + "i", req)
            for wire in (full, append):
                assert invoke("d" + mode + "i", wire) == local
            invoke("d" + mode, full, False, b"layout")
            invoke("d" + mode + "i", plain, False, b"layout")
        print("PASS: indexed full, append, all partial pool lengths and mixed layouts")
        # A 16-row boundary permits extension. A repeated 17-row prompt
        # needs no work. Growing it reuses the aligned parent.
        origin = list(range(32))
        sequence = [origin[:16], origin[:17], origin[:17], origin, [42] + origin[1:]]
        work = 16 + 1 + 0 + 16 + 32
        requests = [request(work, ids, 3) for ids in sequence]
        fresh = b"".join(invoke("p" + mode, r) for r in requests)
        for role, want in (("p", fresh), ("c", invoke("d" + mode, fresh))):
            assert invoke(role + mode + "r", b"".join(requests)) == want
        # The decoder has a 17-row leaf. Only the producer has the
        # 16-row ancestor, so it must replace the entire frame here.
        fork = [origin[:16], origin[:17], origin[:16] + [99, 98]]
        fork_stream = b"".join(request(tag, p) for tag, p in enumerate(fork))
        branched = invoke("a" + mode, fork_stream)
        assert branched.endswith(invoke("p" + mode, request(2, fork[2])))
        assert invoke("d" + mode, branched) == invoke("c" + mode, fork_stream)
        assert invoke("d" + mode, fresh) == invoke("c" + mode, b"".join(requests))
        # Append frames may only refer to the immediately preceding prompt.
        # The decoder has already generated tokens past its end; those rows
        # must be overwritten, never mistaken for a second shared prefix.
        raw = [request(i, origin[:n], 3) for i, n in enumerate((16, 32, 32, 16))]
        whole = [invoke("p" + mode, item) for item in raw]
        wire = invoke("a" + mode, b"".join(raw))
        cut = len(whole[0])
        end = cut + len(whole[1]) - 2 * 16 * stride
        delta = wire[cut:end]
        assert wire[:cut] == whole[0] and wire[end:] == b"".join(whole[2:])
        assert delta[:8] == b"Q4PDa001"
        assert delta[-32:] == hashlib.sha256(delta[:-32] + whole[0][-32:]).digest()
        assert invoke("d" + mode, wire) == invoke("c" + mode, b"".join(raw))
        invoke("d" + mode, delta, False, b"prefix")
        # Same row count and layout, different predecessor: do not reply.
        other = invoke("p" + mode, request(0, [100] * 16, 3))
        bad = subprocess.run([binary, "d" + mode], input=other + delta,
                             capture_output=True, timeout=10)
        assert bad.returncode == 23 and b"digest" in bad.stderr
        assert bad.stdout == invoke("d" + mode, other)
        chain = [request(n, list(range(n)), 3) for n in (16, 32, 48, 49, 50)]
        chain.append(request(9, [100] * 64, 3))
        serial = b"".join(chain)
        assert invoke("d" + mode, invoke("a" + mode, serial)) == invoke("c" + mode, serial)
        with subprocess.Popen([binary, "c" + mode], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as local:
            ids, _, _ = burst(local, local, sequence, 3)
            local.stdin.close()
            assert not local.stdout.read(1) and local.wait(10) == 0
        assert ids == [[row[2] for row in struct.iter_unpack("<QII",
                       reference(tag, p, 3, stride)[1])] for tag, p in enumerate(sequence)]
        check_pipe(binary, "p", mode, sequence, stride, len(fresh))
        check_pipe(binary, "a", mode, sequence, stride, len(fresh) - 2 * 16 * stride)
        for fault in ("s", "h", "n"):
            for prompt in ([1], [3, 2, 1]):
                invoke("p" + mode + fault, request(1, prompt, 2), False)
        assert invoke("d" + mode, b"".join(frames)) == expected
        print("exact frame bytes, identity, end-to-end decode and worker reuse:", mode, len(frames))
        # First-token stop must not consume part of the next frame.
        eos = struct.unpack_from("<I", expected, 12)[0]
        first = [struct.unpack_from("<I", stream, 24)[0]]
        tiny = invoke("p" + mode, request(2**40, first, 7, eos))
        assert invoke("d" + mode, tiny + b"".join(frames)) == expected[:16] + expected
        frame = frames[0]
        # Recompute the digest so these cases exercise semantic checks.
        for original, offset, value in ((frame, 32, 0), (frame, 36, 251),
                                       (frames[1], 32, U32), (frame, 28, 1),
                                       (frame, 48, 3), (frame, 240, 1)):
            bad = bytearray(original[:-32])
            struct.pack_into("<I", bad, offset, value)
            invoke("d" + mode, bad + hashlib.sha256(bad).digest(), False)
        for role, reason in (("m", b"model"), ("l", b"PLE"), ("k", b"kernel")):
            invoke(role + mode, frame, False, reason + b" digest mismatch")
        invoke("dh" if mode == "f" else "df", frame, False)
        invoke("d" + mode, frame[:32], False, b"truncated frame")
        invoke("d" + mode, b"?" + frame[1:], False, b"bad frame magic")
        invoke("d" + mode, frame[:-1] + bytes([frame[-1] ^ 1]), False, b"digest mismatch")
        invoke("dh" if mode == "f" else "df", frame, False, b"state layout")
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as broken:
            child = subprocess.run([binary, "d" + mode], input=frame, stdout=broken,
                                   stderr=subprocess.PIPE, timeout=10)
        assert child.returncode == 23 and b"write error" in child.stderr, child
        for i in (1, 23, 254, 256, 257, 512, len(frame)-32, len(frame)-1):
            invoke("d" + mode, frame[:i], False)
        for i in (0, 8, 24, 32, 40, 48, 64, 96, 128, 191, 255, 256, 513, -33, -1):
            bad = bytearray(frame)
            bad[i] ^= 64
            invoke("d" + mode, bad, False)
    for req in (request(1, [], 4), request(2, [251], 4), request(3, [3], 0),
                request(4, [4], 528), request(5, [5], 1, 251), request(6, [2], 2)[:-1]):
        invoke("pf", req, False)
    print("EOS, malformed requests, incompatible files/precision, corruption and truncation rejected")


def check_options(engine):
    def reject(*args):
        child = subprocess.run([engine, "-m", "/dev/null/model", "--ple-gguf", "/dev/null/ple",
                                *args], capture_output=True, timeout=10)
        assert child.returncode == 1, (args, child)
        return child.stdout, child.stderr

    load, err = reject()
    usage, _ = reject("--unknown")
    assert not err and load and usage and load != usage
    for role in ("--prefill-append", "--prefill-worker", "--decode-worker", "--local-worker"):
        assert reject(role) == (b"", load)
        for options in (("--prefill-append",), ("--prefill-worker",), ("--decode-worker",), ("--local-worker",), ("--inspect",),
                        ("--serve-abi",), ("--tokenize",), ("--dump-logits",),
                        ("--temp", "1"), ("--input-ids", "file"), ("-p", "prompt")):
            assert reject(role, *options) == (b"", usage), (role, options)
    print("worker mode conflicts and diagnostics: stderr only")


if __name__ == "__main__":
    assert cache_state((0, 3), (0, 2)) == "cold"
    assert cache_state((3, 3), (2, 2)) == "warm"
    assert cache_state((0, 3), (2, 2)) == "mixed"
    assert cache_state((3, 3), (1, 2)) == "mixed"
    run(sys.argv[1])
    check_options(sys.argv[2])
