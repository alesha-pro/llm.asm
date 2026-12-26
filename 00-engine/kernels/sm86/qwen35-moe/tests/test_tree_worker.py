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


def stress(proc):
    rng = random.Random(934)
    for case in range(450):
        n = case % 15 + 1
        prompt = rng.choices(range(256), k=65 if case < 15 else 3)
        ids = rng.choices(range(256), k=n)
        parents = [rng.randrange(-1, i) for i in range(n)]
        if case < 15:
            parents = list(range(-1, n - 1))
        paths = []
        for token, parent in zip(ids, parents):
            paths.append(([] if parent < 0 else paths[parent]) + [token])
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


def organic(proc):
    # A repeated suffix in the first prompt truly predicts the next IDs.
    # In the second the same proposer must recover from a partial match.
    for prompt in ([10, 242, 0, 0, 3, 0, 0], [11, 242, 0, 0, 1, 0, 0, 0, 1, 0], [1, 2, 3]):
        history = prompt[:]
        for _ in range(64):
            history.append(recurrence(history)[-1])
        result = generate(partial(exchange, proc), prompt, 64)
        assert result["tokens"] == history[len(prompt):], result
        if len(prompt) > 3:
            assert result["leaf_hits"], result
    print("History proposals, full leaf, partial matches and long-context replay passed")


def native(proc):
    rng = random.Random(27)
    cases = [([1, 254] + [0]*10, 68), ([13, 239, 0, 0, 0, 3] + [0]*6, 33),
             ([113] + [0]*6, 64), ([1, 2], 1)]
    cases += [(rng.choices(range(4), k=24), 56) for _ in range(32)]
    for i, (prompt, count) in enumerate(cases):
        history = prompt[:]
        for _ in range(count):
            history.append(recurrence(history)[-1])
        result = continue_history(proc, prompt, count)
        assert result["tokens"] == history[len(prompt):], (i, result)
        if i == 0:
            assert result["accepted_rows"] == 64 - len(prompt) and not result["replays"], result
        if i == 1:
            assert result["branches"] and result["accepted_rows"], result
        if i == 2:
            assert result["replays"], result
    print("Native continuation: confirmed chains, forks, rollback, split-K and capacity passed")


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
    cmd = [sys.executable, "-B", "tree_budget.py", "-n", "20", "--eos", "36", "--worker", binary]
    assert subprocess.check_output(cmd, input=b"1 2 0", timeout=5) == b"16\n68\n"
    for prompt in (b"", b"-1", b"abc", b"256"):
        p = subprocess.run(cmd, input=prompt, capture_output=True, timeout=5)
        assert p.returncode and not p.stdout and p.stderr, p
    print("ID client and EOS stop passed; malformed inputs and worker failures rejected")


def worker_modes(binary):
    check = Path(binary).absolute().with_name("check-tree-rope")
    p = subprocess.run([check, "sparse"], capture_output=True, timeout=5)
    assert p.returncode == 1 and not p.stdout and b"--max-seq <= 2051" in p.stderr, p
    print("Indexed worker rejects capacity 2052 before GPU setup")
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
    print("3 packed probes per checkpoint, reset, sibling and commit checks matched greedy:", ref)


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
        client(args.binary)
        if args.engine:
            worker_modes(args.engine)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if args.gpu is None:
            stress(proc)
            organic(proc)
            native(proc)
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
