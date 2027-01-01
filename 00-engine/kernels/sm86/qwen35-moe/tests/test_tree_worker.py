"""Check the Qwen4 worker with an integer fixture or one resident GPU model."""
import argparse
from functools import partial
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

from test_model import fixture

from tree_budget import continue_history, exchange, generate


def frame(op, ids, parents=()):
    return struct.pack(f"<II{len(ids)}I{len(parents)}i", op, len(ids), *ids, *parents)


def recurrence(ids):
    acc = total = 0
    scores = []
    for i, token in enumerate(ids, 1):
        acc += token
        total += acc
        scores.append((2 * acc + total + i) & 255)
    return scores


def greedy(prompt, count):
    history = prompt[:]
    for _ in range(count):
        history.append(recurrence(history)[-1])
    return history[len(prompt):]


def tree_paths(ids, parents):
    paths = []
    for token, parent in zip(ids, parents):
        paths.append(([] if parent < 0 else paths[parent]) + [token])
    return paths


def stress(proc):
    rng = random.Random(934)
    for case in range(450):
        n = case % 15 + 1
        prompt = rng.choices(range(256), k=65 if case < 15 else 3)
        ids = rng.choices(range(256), k=n)
        parents = [rng.randrange(-1, i) for i in range(n)]
        if case < 15:
            parents = list(range(-1, n - 1))
        paths = tree_paths(ids, parents)
        assert exchange(proc, 1, prompt) == recurrence(prompt)[-1:]
        expected = [recurrence(prompt + path)[-1] for path in paths]
        for _ in range(2):
            assert exchange(proc, 5, ids, parents) == expected, case
        commit = rng.choice(paths)
        assert exchange(proc, 3, commit) == recurrence(prompt + commit)[-len(commit):]
        if len(prompt) + len(commit) <= 78:
            assert exchange(proc, 2, [33, 4]) == recurrence(prompt + commit + [33, 4])[-2:]
    print("450 trees: repeat, commit and rollback against independent paths")
    prompt = list(range(16))
    root, = exchange(proc, 1, prompt)
    winners = exchange(proc, 4, [root] + [0] * 63)
    actual = [root] + winners[:-1]
    assert winners == recurrence(prompt + actual)[16:]
    assert exchange(proc, 3, actual) == winners
    assert exchange(proc, 1, prompt) == [root]
    assert exchange(proc, 4, [root, 0]) == winners[:2]
    assert exchange(proc, 3, [root, 0]) == recurrence(prompt + [root, 0])[-2:]
    print("64-step greedy probe, exact capacity and divergent commit passed")


def sparse_forks(binary):
    def check(request, expected, trace, mode="--trace"):
        p = subprocess.run([binary, mode], input=request, capture_output=True, timeout=5)
        assert p.returncode == 0, (mode, trace, p)
        actual = struct.unpack(f"<{len(expected) + 3}I", p.stdout)
        assert list(actual[:-3]) == expected, (actual, expected)
        assert actual[-3:] == trace, (actual[-3:], trace)

    fork = [-1, 0, 0, 2]
    cases = [
        (71, fork, 2),
        (71, [-1, 0, 1, 1], 3),
        (71, [-1, 0, 1, 2, 0, 4, 5], 4),
        (72, [-1, 0, 1, 2, 2, 4, 5, 6], 4),
        (70, fork, 0),
        (71, [-1, 0, -1, 2], 0),
        (71, [-1, 0, 0, 1], 0),
        (71, [-1, 0, 1, 2, 3, 0], 0),
        (71, [-1, 0, 0, 2, 3, 4, 5], 0),
    ]
    for n, parents, split in cases:
        prompt = list(range(n))
        leaf = tree_paths(range(len(parents)), parents)[-1]
        path = greedy(prompt, len(leaf))
        ids = list(range(len(parents)))
        for i, token in zip(leaf, path):
            ids[i] = token
        paths = tree_paths(ids, parents)
        scores = [recurrence(prompt + p)[-1] for p in paths]
        probe = frame(5, ids, parents)
        request = frame(1, prompt) + probe * 2
        expected = path[:1] + scores * 2
        if split:
            request += frame(6, path) + frame(3, path) + frame(2, [33])
            expected += [len(path), scores[-1]] + [scores[i] for i in leaf]
            expected += recurrence(prompt + path + [33])[-1:]
            check(request, expected, (2, split, 1))
        else:
            check(request, expected, (0, 0, 2 * sum(map(len, paths))))

    prompt = list(range(71))
    a, b, c, d = greedy(prompt, 4)
    sibling = [a, b ^ 1]
    other = recurrence(prompt + sibling)[-1]
    request = frame(1, prompt) + frame(5, sibling + [b, c], fork)
    expected = [a, b, other, c, d]
    check(request, expected, (0, 0, 8), "--trace-no-indexer")
    request += frame(6, sibling) + frame(3, sibling) + frame(5, [33, 4], [-1, 0])
    expected += [1, b, b, other] + recurrence(prompt + sibling + [33, 4])[-2:]
    check(request, expected, (2, 0, 2))
    print("Sparse forks: packed probes, leaf reuse, next score and replay boundaries passed")


def organic(proc):
    # A repeated suffix in the first prompt truly predicts the next IDs.
    # In the second the same proposer must recover from a partial match.
    for prompt in ([10, 242, 0, 0, 3, 0, 0], [11, 242, 0, 0, 1, 0, 0, 0, 1, 0], [1, 2, 3]):
        result = generate(partial(exchange, proc), prompt, 64)
        assert result["tokens"] == greedy(prompt, 64), result
        if len(prompt) > 3:
            assert result["leaf_hits"], result
    print("History proposals, full leaf and partial matches passed")


def native(proc):
    rng = random.Random(27)
    fork = [13, 239, 0, 0, 0, 3] + [0]*6
    cases = [([1, 254] + [0]*10, 68), (fork, 33),
             ([113] + [0]*6, 64), ([1, 2], 1)]
    cases += [(rng.choices(range(4), k=24), 56) for _ in range(32)]
    for i, (prompt, count) in enumerate(cases):
        result = continue_history(proc, prompt, count)
        assert result["tokens"] == greedy(prompt, count), (i, result)
        if i == 0:
            assert result["accepted_rows"] == count - 1 and not result["replays"], result
        if i == 1:
            assert result["branches"] and result["accepted_rows"], result
        if i == 2:
            assert result["replays"], result
    # Both (3, 5, 8) suffixes predict different children. Recency picks
    # 21 but the target picks 11, not the more recent one-token match 9.
    # A hit must rebuild the side path, including its winner, from scratch.
    side = [159, 221, 3, 5, 8, 11, 17, 3, 5, 8, 21, 4, 8, 9, 3, 5]
    for prefix in ([], [254, 2] * 28):
        history = prefix + side
        result = continue_history(proc, history, 4)
        assert result["tokens"] == greedy(history, 4) == [8, 11, 31, 122], result
        assert result["branches"] == 1 and result["tree_batches"] == 2, result
        assert result["accepted_rows"] == 3 and not result["replays"], result
        resumed = continue_history(proc, history, 8)
        assert resumed["tokens"] == greedy(history, 8), resumed
    print("Runner-up verified and rebuilt at vector and sparse positions")

    # At output index 0 both children miss. A chain misses at 9 and
    # hits at 42. Stop on either side of each retry: an early probe at
    # 8 or 41 would also hit, so token parity alone cannot catch it.
    prompt = [149, 103, 0, 3, 4, 5, 6, 12, 0, 6, 12, 1, 52, 184, 252,
              196, 224, 20, 0, 84, 224, 100, 84, 120, 92, 100, 3, 4, 5, 6]
    for count, misses, accepted in ((11, 1, 0), (12, 2, 0), (44, 2, 0), (45, 2, 2)):
        result = continue_history(proc, prompt, count)
        assert result["tokens"] == greedy(prompt, count), result
        assert result["branches"] == 1 and result["replays"] == misses, result
        assert result["accepted_rows"] == accepted, result
        assert result["tree_batches"] == misses + bool(accepted), result
    print("Native backoff: retry after eight and 32 skipped positions passed")

    # Each [254, 2] pair cancels its two position increments modulo 256.
    # Batches consume 2,4,3 rows before the two sparse forks and a final pair.
    prompt = [254, 2] * 25 + fork
    result = continue_history(proc, prompt, 18)
    assert result["tokens"] == greedy(prompt, 18), result
    assert result["tree_batches"] == 6 and result["accepted_rows"] == 17, result
    assert result["branches"] == 2 and not result["replays"], result
    print("Native continuation: chains, forks, rollback, split-K and sparse boundaries passed")


def auto_routing(binary):
    cmd = [binary, "--tree-auto"]
    cycle = [1, 126] + [128, 128, 0] * 6
    miss = [79, 43] + [7] * 16  # greedy starts 7,7,14
    fields = ("tree_batches", "branches", "accepted_rows", "replays",
              "mtp_steps", "mtp_rounds", "mtp_hits")
    cases = [
        ([1, 2], 2, (0, 0, 0, 0, 1, 1, 1)),  # leave the queued draft for reset
        # MTP bridges 68..70; the final two sparse batches predict through position 79.
        (cycle, 60, (14, 0, 56, 0, 3, 2, 1)),
        (cycle + [128, 128, 0] * 14, 18, (3, 0, 12, 0, 5, 4, 1)),  # also bridge 62..63
        ([1, 2], 1, (0,) * 7),
        # At 15 matches one step qualifies the cycle, but a queued draft must drain first.
        (cycle[:-1], 10, (1, 0, 4, 0, 5, 4, 1)),
        (miss, 12, (1, 0, 0, 1, 11, 10, 1)),
        ([254, 2] * 27 + miss, 8, (1, 0, 0, 1, 7, 6, 1)),  # roll back a sparse miss
        ([11] + [2] * 15, 12, (0, 0, 0, 0, 11, 10, 1)),
        ([*range(1, 17), 108, *range(1, 16)], 12, (0, 0, 0, 0, 11, 10, 1)),  # 16 at distance 17
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert exchange(proc, 1, [2]) == recurrence([2])
        for prompt, count, stats in cases:
            result = continue_history(proc, prompt, count, auto=True)
            assert result["tokens"] == greedy(prompt, count), (prompt, result)
            assert tuple(result[k] for k in fields) == stats, (prompt, result)
        proc.stdin.close()
        assert not proc.stdout.read() and proc.wait() == 0
    begin = frame(1, [2])
    one = struct.pack("<II", 7, 1)
    invalid = [(one, 0), (begin + one + one, 32)]
    invalid += [(begin + frame(op, [3], [-1] if op == 5 else ()), 4) for op in range(2, 7)]
    for request, size in invalid:
        p = subprocess.run(cmd, input=request, capture_output=True, timeout=5)
        assert p.returncode == 23 and len(p.stdout) == size, p
    print("Auto routing: cycles, mock MTP queue, rollback, reset and opcode checks passed")


def malformed(binary):
    begin = frame(1, [2])
    for tail in [frame(5, [8], [0]), frame(5, [8], [-2]), frame(5, [8, 9], [-1, 2]),
                 frame(5, [8]), frame(5, []), frame(5, [9]*16, [-1]*16),
                 frame(2, [256]), frame(3, [4]*65), frame(4, [1])[:-1],
                 frame(8, [1]), struct.pack("<II", 7, 80), struct.pack("<II", 7, 0), struct.pack("<II", 5, 0xffffffff), frame(1, [0]*81), b"\x05"]:
        p = subprocess.run([binary], input=begin + tail, capture_output=True, timeout=5)
        assert p.returncode == 23 and len(p.stdout) == 4, (tail, p)
    p = subprocess.run([binary], input=frame(2, [1]), capture_output=True, timeout=5)
    assert p.returncode == 23 and not p.stdout
    data = frame(1, [1]*66) + frame(5, [2]*15, [-1]*15)
    p = subprocess.run([binary], input=data, capture_output=True, timeout=5)
    assert p.returncode == 23 and len(p.stdout) == 4
    print("Malformed trees, frames, token IDs and capacity errors rejected")


def client(binary):
    cmd = [sys.executable, "-B", "tree_budget.py", "-n", "20", "--eos", "36"]
    for policy in ([], ["--auto"]):
        out = subprocess.check_output([*cmd, *policy, "--worker", binary], input=b"1 2 0", timeout=5)
        assert out == b"16\n68\n", out
    for prompt in (b"", b"-1", b"abc", b"256"):
        p = subprocess.run([*cmd, "--worker", binary], input=prompt, capture_output=True, timeout=5)
        assert p.returncode and not p.stdout and p.stderr, p
    print("ID client and EOS stop passed; malformed inputs and worker failures rejected")


def worker_modes(binary):
    check = Path(binary).absolute().with_name("check-tree-rope")
    p = subprocess.run([check, "sparse"], capture_output=True, timeout=5)
    assert p.returncode == 1 and not p.stdout and b"sparse QSA" in p.stderr, p
    print("Indexed worker rejects non-FP16 KV at capacity 2052 before GPU setup")
    cmd = [binary, "-m", "missing"]
    for limit in ("512", "2052", "4096"):
        p = subprocess.run([*cmd, "--tree-auto", "--max-seq", limit, "--kv-fp16"],
                           capture_output=True, timeout=5)
        assert p.returncode == 1 and not p.stdout and b"GGUF" in p.stderr, p
    for option in ("--tree-worker", "--no-mtp"):
        for flags in (["--tree-auto", option], [option, "--tree-auto"]):
            p = subprocess.run([*cmd, *flags], capture_output=True, timeout=5)
            assert p.returncode == 1 and not p.stdout and b"--tree-auto" in p.stderr, (flags, p)
    for option in (["--serve-abi"], ["--inspect"], ["--chat"], ["-p", "text"],
                   ["--temp", "1"], ["--repeat-penalty", "2"], ["--input-ids", "file"], ["--tokens"]):
        for flags in (["--tree-worker", *option], [*option, "--tree-worker"]):
            p = subprocess.run([binary, "-m", "missing", *flags], capture_output=True, timeout=5)
            assert p.returncode == 1 and not p.stdout and b"--tree-worker" in p.stderr, flags
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "tiny.gguf"
        fixture(path, (0, 0, 1))
        p = subprocess.run([binary, "-m", path, "--tree-worker", "--gpu", "0"],
                           capture_output=True, timeout=5)
        assert p.returncode == 1 and not p.stdout and b"--tree-worker" in p.stderr, p
    print("Conflicting CLI modes and unsupported model rejected before GPU setup")


def smoke(proc, prompt):
    root, = exchange(proc, 1, prompt)
    ref = [root] + exchange(proc, 4, [root] + [0] * 8)
    assert exchange(proc, 1, prompt) == [root]
    assert exchange(proc, 4, [root] + [0] * 8) == ref[1:]
    assert exchange(proc, 1, prompt) == [root]
    for i in (0, 3, 6):
        a, b, c, bonus = ref[i:i+4]
        other = int(b == 0)
        compact = exchange(proc, 2, [a, other])
        assert compact[0] == b
        assert exchange(proc, 5, [a, other], [-1, 0]) == compact
        assert exchange(proc, 6, [a, other, c]) == [1, b]
        assert exchange(proc, 6, [a, b, c]) == [3, bonus]
        swapped = exchange(proc, 5, [a, b, other, c], [-1, 0, 0, 1])
        assert swapped == [b, c, compact[1], bonus], (i, swapped, compact)
        scores = exchange(proc, 5, [a, other, b, c], [-1, 0, 0, 2])
        assert scores == [b, compact[1], c, bonus], (i, scores, compact)
        assert exchange(proc, 6, [a, b, c]) == [3, bonus]
        assert exchange(proc, 3, [a, b, c]) == [b, c, bonus]
    assert exchange(proc, 1, prompt) == [root]
    assert exchange(proc, 4, [root] + [0] * 8) == ref[1:]
    print("Path probes, reset, sibling and commit checks matched greedy:", ref)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--engine")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--model")
    parser.add_argument("--ple")
    args = parser.parse_args()
    command = [args.binary]
    prompt = [1, 2, 0]
    if args.gpu is not None:
        if not args.model or not args.ple:
            parser.error("--gpu requires --model and --ple")
        command += ["--tree-worker", "--gpu", str(args.gpu), "-m", args.model,
                    "--ple-gguf", args.ple, "--kv-fp16", "--max-seq", "512"]
        prompt = [248045, 846, 198, 657, 279, 6511, 314, 9338,
                  13, 248046, 198, 248045, 74455, 198, 248068, 198]
    else:
        malformed(args.binary)
        sparse_forks(args.binary)
        client(args.binary)
        auto_routing(args.binary)
        if args.engine:
            worker_modes(args.engine)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if args.gpu is None:
            stress(proc)
            organic(proc)
            native(proc)
            # Straddle each boundary with op 5, then probe and commit long forks.
            for n in (63, 70):
                smoke(proc, list(range(n)))
        # Exercise opcode 7 on the same worker as the serial reference,
        # including a fresh prompt after the terminal continuation.
        repeated = [16, 11, 220, 15, 198, 15, 11, 220, 16, 11, 220, 17, 11, 220]
        for context in (prompt, repeated):
            root, = exchange(proc, 1, context)
            ref = [root] + exchange(proc, 4, [root] + [0] * 62)
            result = continue_history(proc, context, len(ref))
            assert result["tokens"] == ref, result
        print("Native continuation matched both 64-token serial probes")
        smoke(proc, prompt)
        if args.gpu is not None:
            # Cross the 16-row GEMM cutoff and reuse the same worker.
            for n in (15, 17, 32, 64):
                smoke(proc, (prompt * 4)[:n])
            smoke(proc, prompt)
        proc.stdin.close()
        assert not proc.stdout.read() and proc.wait() == 0
