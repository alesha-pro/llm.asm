"""Check the adaptive controller independently, or replay a live worker's own IDs."""
import argparse
from functools import partial
import subprocess
import unittest

from tree_budget import exchange, generate, number_tail, proposals as history_tails


class Target:
    """An exact token stream, with arbitrary answers off the winning path."""

    def __init__(self, truth, drift=False):
        self.truth = truth
        self.frames = []
        self.drift = drift

    def query(self, op, ids, parents=None):
        self.frames.append((op, ids[:], parents))
        if op == 1:
            self.start = 0
            return self.truth[:1]
        expected = self.truth[self.start:]
        assert ids[0] == expected[0]
        if op == 3:
            assert ids == expected[:len(ids)]
            self.start += len(ids)
            return expected[1:len(ids)+1]
        if op == 4:
            assert not any(ids[1:])
            return expected[1:len(ids)+1]
        if op == 6:
            for i, token in enumerate(ids):
                if token != expected[i]:
                    return [i, expected[i]]
            return [len(ids), expected[len(ids)]]
        assert op == 5 and parents[0] == -1
        paths = []
        scores = []
        for i, (token, parent) in enumerate(zip(ids, parents)):
            assert -1 <= parent < i
            path = ([] if parent == -1 else paths[parent]) + [token]
            assert path not in paths
            paths.append(path)
            scores.append(expected[len(path)] if path == expected[:len(path)] else 0)
        if self.drift:
            scores[0] = ids[1]
        return scores


def proposals(truth, prompt_len, misses=()):
    def propose(context, depth):
        at = len(context) - prompt_len
        assert context[prompt_len:] == truth[:at]
        tail = truth[at:at+depth]
        wrong = [int(tail[0] == 0), *tail[1:]]
        return [wrong] if at - 1 in misses else [wrong, tail, tail[:1], tail]
    return propose


class BudgetTests(unittest.TestCase):
    prompt = [1, 2, 0]
    truth = list(range(10, 110))

    def test_decimal_proposals(self):
        def encode(s):
            return [ord(c) - 33 for c in s]

        for prefix, expected in (("88:91:94:97:1", "00:103:"), ("9/7/5/3/", "1"),
                                 ("4,5,6,7,8,9,10", ",11,12")):
            self.assertEqual(number_tail(encode(prefix), len(expected)), encode(expected))
        for prefix in ("2.4.6.", "0.1.2,3,", "8,9,10,11,3", "2/4/6/7/"):
            self.assertEqual(number_tail(encode(prefix), 5), [])

    def test_history_rank_and_overlap(self):
        self.assertEqual(history_tails([1, 2] * 256, 7), [[1, 2, 1, 2, 1, 2, 1]])
        self.assertEqual(history_tails([1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 8, 9, 1, 2, 3, 4], 7),
                         [[5, 6, 7], [8, 9]])
        self.assertEqual(history_tails([1, 2, 3, 4, 5, 1, 2, 3, 6, 7, 1, 2, 3], 2),
                         [[6, 7], [4, 5]])

    def test_limits(self):
        for budget in range(1, 16):
            target = Target(self.truth)
            result = generate(target.query, self.prompt, 29, proposals(self.truth, 3), budget=budget)
            self.assertEqual(result["tokens"], self.truth[:29])
            self.assertEqual(bool(result["tree_batches"]), budget >= 3)
            self.assertEqual(result["bursts"], 0)
            self.assertEqual(result["short"], 0)
            for op, ids, _ in target.frames:
                if op in (5, 6):
                    self.assertLessEqual(len(ids), budget)
        target = Target(self.truth)
        generate(target.query, self.prompt, 10, proposals(self.truth, 3), budget=4)
        self.assertIn((5, [10, 0, 11, 12], [-1, 0, 0, 1]), target.frames)

    def test_no_evidence(self):
        def empty(context, depth):
            return []
        for budget in (1, 15):
            target = Target(self.truth)
            result = generate(target.query, self.prompt, 29, empty, budget=budget)
            self.assertEqual(result["unproposed_steps"], 28)
            self.assertEqual([op for op, _, _ in target.frames], [1, 4, 3, 4, 3, 4, 3, 4])
            stopped = generate(Target(self.truth).query, self.prompt, 29, empty,
                               budget=budget, eos=(self.truth[5],))
            self.assertEqual(stopped["tokens"], self.truth[:6])
            self.assertEqual(result["tokens"], self.truth[:29])
            self.assertFalse(result["short"] or result["bursts"] or result["tree_batches"])

    def test_packed_drift(self):
        target = Target(self.truth, drift=True)
        result = generate(target.query, self.prompt, 29, proposals(self.truth, 3), budget=5)
        self.assertEqual(result["tokens"], self.truth[:29])
        self.assertTrue(result["routed"])
        self.assertIn((6, [10, 0], None), target.frames)
        self.assertEqual(result["bursts"], 0)

    def test_backoff_and_recovery(self):
        for size in (2, 5, 64):
            target = Target(self.truth)
            result = generate(target.query, self.prompt, 90, proposals(self.truth, 3, {0, 2}),
                              budget=3, backoff=size)
            self.assertEqual(result["tokens"], self.truth[:90])
            self.assertEqual((result["bursts"], result["greedy_steps"]), (1, size))
            self.assertEqual(result["short"], 1)
            self.assertGreater(result["routed"], 0)
            self.assertIn((4, [14] + [0]*(size - 1), None), target.frames)
            self.assertIn((6, [14 + size, 0], None), target.frames)

    def test_partial_run_and_eos(self):
        for stop in range(10, 19):
            result = generate(Target(self.truth).query, self.prompt, 18,
                              proposals(self.truth, 3, {0, 2}), backoff=8, eos={stop})
            self.assertEqual(result["tokens"], self.truth[:stop - 9])
        result = generate(Target(self.truth).query, self.prompt, 7,
                          proposals(self.truth, 3, {0, 2}), backoff=8)
        self.assertEqual(result["tokens"], self.truth[:7])
        self.assertEqual(result["greedy_steps"], 2)

    def test_persistent_misses(self):
        target = Target(self.truth)
        result = generate(target.query, self.prompt, 10, proposals(self.truth, 3, range(10)),
                          budget=3, backoff=2)
        self.assertEqual(result["tokens"], self.truth[:10])
        self.assertEqual((result["bursts"], result["greedy_steps"]), (2, 3))
        self.assertEqual([ids for op, ids, _ in target.frames if op == 4], [[14, 0], [18]])

    def test_bad_replies(self):
        for broken in (3, 4, 5):
            target = Target(self.truth)

            def damaged(op, ids, parents=None):
                reply = target.query(op, ids, parents)
                if op == broken:
                    return [0] * len(reply) if op == 3 else reply[:-1]
                return reply

            with self.assertRaises(ValueError):
                generate(damaged, self.prompt, 20, proposals(self.truth, 3, {0, 2}), budget=3)

    def test_bad_requests(self):
        for options in (dict(budget=0), dict(budget=16), dict(backoff=1), dict(backoff=65)):
            with self.assertRaises(ValueError):
                generate(self.fail, self.prompt, 29, self.fail, **options)
        for bad in ([0, 9], [3, 9], [1, 2]):
            def invalid(op, ids):
                return [1] if op == 1 else bad
            with self.assertRaises(ValueError):
                generate(invalid, self.prompt, 4, lambda ctx, depth: [[2]])


def replay(command, prompt):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        query = partial(exchange, proc)
        root, = query(1, prompt)
        truth = [root] + query(4, [root] + [0] * 22)
        result = generate(query, prompt, len(truth), proposals(truth, len(prompt), {0, 2}),
                          budget=3, backoff=2)
        proc.stdin.close()
        if proc.stdout.read() or proc.wait():
            raise RuntimeError("unexpected worker output or exit status")
        print("Greedy replay with two forced misses:", result)
        if result["tokens"] != truth or not result["tree_batches"] or not result["routed"]:
            raise ValueError("missing packed or routed verification, or token mismatch")
        if (result["bursts"], result["greedy_steps"], result["short"]) != (1, 2, 1):
            raise ValueError("expected one two-step backoff and one recovery probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,2,0")
    parser.add_argument("--worker", nargs=argparse.REMAINDER, help="worker command and arguments")
    args = parser.parse_args()
    if args.worker is None:
        unittest.main(argv=["test_tree_budget"], verbosity=2)
    elif not args.worker:
        parser.error("missing worker command")
    else:
        replay(args.worker, list(map(int, args.tokens.split(","))))
