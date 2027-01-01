"""Generate decimal token IDs from a prompt of whitespace-separated IDs on stdin."""
import argparse
from functools import partial
import struct
import subprocess
import sys
from itertools import groupby


def number_tail(history, depth):
    """Continue a constant-stride run of decimal fields with the same separator."""
    # Qwen byte vocabulary: ASCII '0'..'9' map to token IDs 15..24.
    parts = []
    for numeric, group in groupby(history[-128:], lambda x: 15 <= x <= 24):
        parts.append((numeric, list(group)))
    # Anchor at the last four complete fields. The fifth can be half-written.
    for end in (len(parts) - 1, len(parts) - 2, len(parts) - 3):
        if end < 6 or not parts[end][0]:
            continue
        sep = parts[end-1][1]
        if len(sep) > 8 or any(parts[end-i][1] != sep for i in (3, 5)):
            continue
        fields = [parts[i][1] for i in range(end-6, end+1, 2)]
        if any(len(f) > 12 or (len(f) > 1 and f[0] == 15) for f in fields):
            continue
        a, b, c, d = (int("".join(str(x - 15) for x in f)) for f in fields)
        stride = d - c
        if not stride or c - b != stride or b - a != stride:
            continue
        partial = [x for _, part in parts[end+1:] for x in part]
        seq = []
        while len(seq) < depth + len(partial) and d + stride >= 0:
            d += stride
            seq.extend(sep)
            seq.extend(15 + int(x) for x in str(d))
        if seq[:len(partial)] == partial:
            return seq[len(partial):len(partial)+depth]
    return []


def proposals(history, depth):
    """Prefer long contexts, then recency. Extend overlapping periodic suffixes."""
    depth = min(depth, 7)
    predicted = number_tail(history, depth)
    choices = [predicted] if predicted else []
    history = history[-512:]
    # Rank each occurrence once. Shorter matches at the same end
    # predict the same continuation and cannot add another edge.
    matches = []
    for end in range(len(history) - 1, 1, -1):
        if history[end-1] != history[-1] or history[end-2] != history[-2]:
            continue
        n = 2
        while n < min(24, end) and history[end-n-1] == history[-n-1]:
            n += 1
        matches.append((n, end))
    for n, end in sorted(matches, reverse=True):
        size = min(depth, max(2, n - 1))
        period = history[end:end+size]
        tail = (period * ((size + len(period) - 1) // len(period)))[:size]
        if not choices:
            if n >= 3:
                choices.append(tail)
            continue
        common = min(2, len(choices[0]), len(tail))
        if choices[0][:common] != tail[:common]:
            choices.append(tail[:2])
            break
    return choices


def plan(root, tails, limit):
    """Pack complete prefixes by increasing depth, then by proposal rank."""
    ids, parents = [root], [-1]
    edges = {}
    previous = [0] * len(tails)
    for level in range(limit - 1):
        for rank, tail in enumerate(tails):
            if level >= len(tail):
                continue
            edge = previous[rank], tail[level]
            if edge not in edges:
                edges[edge] = len(ids)
                ids.append(tail[level])
                parents.append(previous[rank])
            previous[rank] = edges[edge]
            if len(ids) == limit:
                return ids, parents, edges
    return ids, parents, edges


def winning_rank(tails, confirmed, previous):
    """Count only confirmed successors. Keep the previous rank on a tie."""
    best, rank = 0, None
    for i, tail in enumerate(tails):
        length = 0
        for proposal, target in zip(tail, confirmed):
            if proposal != target:
                break
            length += 1
        if length > best or (length == best and length and i == previous):
            best, rank = length, i
    return rank


def generate(query, prompt, count, propose=proposals, *, budget=15, backoff=8, eos=()):
    """Return greedy IDs and work counts for a single request.

    query(opcode, ids[, parents]) returns the worker's raw reply words.
    propose(context, depth) returns ranked token sequences *after* the
    known root, which is the last ID in context. It may return no paths.
    """
    if not 1 <= budget <= 15 or not 2 <= backoff <= 64:
        raise ValueError("need 1..15 nodes and 2..64 greedy steps")
    if not prompt or count < 1 or len(prompt) + count > 65536:
        raise ValueError("invalid prompt or output length")
    output = []
    stats = dict(tokens=output, tree_batches=0, leaf_hits=0, routed=0, short=0, bursts=0,
                 greedy_steps=0, unproposed_steps=0)
    rank = None
    streak = misses = 0
    cooldown = False
    root, = query(1, prompt)
    while len(output) < count:
        left = count - len(output)
        if left == 1 or root in eos:
            output.append(root)
            break
        leaf_winner = None
        tails = []
        if not cooldown:
            limit = min(budget, left - 1)
            if misses >= 2 and limit > 1:
                limit = 2
                stats["short"] += 1
            if limit > 1:
                if propose is proposals:
                    history = output[-511:]
                    if len(history) < 511:
                        history = list(prompt[len(history)-511:]) + history
                    tails = propose([*history, root], limit - 1)
                else:
                    tails = propose([*prompt, *output, root], limit - 1)
                if any(len(tail) > limit - 1 for tail in tails):
                    raise ValueError("proposal exceeds requested depth")
        if cooldown or (not any(tails) and left > 2):
            n = min(backoff, left - 1)
            after = query(4, [root] + [0] * (n - 1))
            if len(after) != n:
                raise ValueError("short greedy reply")
            # Retain exactly the n consumed IDs on commit. The last winner
            # is free when it finishes the request.
            step = [root, *after] if n + 1 == left else [root, *after[:-1]]
            if cooldown:
                stats["bursts"] += 1
                stats["greedy_steps"] += n
            else:
                stats["unproposed_steps"] += n
            cooldown = False
        else:
            selected = tails
            if streak >= 2 and len(tails) > 1 and rank < len(tails) and tails[rank]:
                selected = [tails[rank]]
                stats["routed"] += 1
            ids, parents, edges = plan(root, selected, limit)
            leaf = False
            if len(ids) >= 3:
                scores = query(5, ids, parents)
                if len(scores) != len(ids):
                    raise ValueError("short packed reply")
                stats["tree_batches"] += 1
                node = 0
                path = [root]
                while (node, scores[node]) in edges:
                    node = edges[node, scores[node]]
                    path.append(ids[node])
                leaf = node == len(ids) - 1
            else:
                path = ids

            # Op 6 checks every edge. It replays the path at decode width
            # when packed state cannot be reused (including long prefixes).
            used, winner = query(6, path)
            if not 1 <= used <= len(path) or (used < len(path) and winner == path[used]):
                raise ValueError("invalid confirmed prefix")
            step = path[:used] + [winner]
            if leaf and used == len(path):
                stats["leaf_hits"] += 1
                if len(step) < left and winner not in eos:
                    step = path
                    leaf_winner = winner
            if any(tails):
                hit = winning_rank(tails, step[1:], rank)
                misses = misses + 1 if hit is None else 0
                streak = 0 if hit is None else (streak + 1 if hit == rank else 1)
                rank = hit
                cooldown = misses >= 2

        for token in step:
            output.append(token)
            if token in eos or len(output) == count:
                return stats
        committed = query(3, step)
        if len(committed) != len(step) or list(committed[:-1]) != step[1:]:
            raise ValueError("commit diverged from confirmed path")
        if leaf_winner is not None and committed[-1] != leaf_winner:
            raise ValueError("commit changed the next winner")
        root = committed[-1]
    return stats


def exchange(proc, op, ids, parents=()):
    """Send one frame to a resident --tree-worker subprocess."""
    if len(parents) != (len(ids) if op == 5 else 0):
        raise ValueError("expected one parent per tree node and none for serial requests")
    proc.stdin.write(struct.pack(f"<II{len(ids)}I{len(parents)}i",
                                 op, len(ids), *ids, *parents))
    proc.stdin.flush()
    n = {1: 1, 6: 2}.get(op, len(ids))
    data = proc.stdout.read(4 * n)
    if len(data) != 4 * n:
        raise EOFError("incomplete worker reply")
    return list(struct.unpack(f"<{n}I", data))


def continue_history(proc, prompt, count, *, auto=False):
    """Run the worker's bounded suffix policy without per-step round trips."""
    if not prompt or count < 1 or len(prompt) + count > 65536:
        raise ValueError("invalid prompt or output length")
    root, = exchange(proc, 1, prompt)
    proc.stdin.write(struct.pack("<II", 7, count))
    proc.stdin.flush()
    counters = 7 if auto else 5
    size = count - 1 + counters
    data = proc.stdout.read(4 * size)
    if len(data) != 4 * size:
        raise EOFError("incomplete continuation")
    words = struct.unpack(f"<{size}I", data)
    batches, branches, accepted, replays, single = words[count-1:count+4]
    if accepted + single != count - 1 or max(branches, replays) > batches:
        raise ValueError("inconsistent continuation counters")
    result = dict(tokens=[root, *words[:count-1]], tree_batches=batches, branches=branches,
                  accepted_rows=accepted, replays=replays)
    if auto:
        rounds, hits = words[-2:]
        if rounds > single or hits > 3 * rounds:
            raise ValueError("inconsistent MTP counters")
        result.update(mtp_steps=single, mtp_rounds=rounds, mtp_hits=hits)
    else:
        result["greedy_steps"] = single
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", type=int, default=64)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--auto", action="store_true", help="use MTP unless the token history repeats")
    policy.add_argument("--native", action="store_true", help="use four-row suffix verification inside the worker")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--backoff", type=int)
    parser.add_argument("--eos", type=int, help="stop before this ID")
    parser.add_argument("--worker", nargs=argparse.REMAINDER, help="qwen35 and its model options")
    args = parser.parse_args()
    if (args.native or args.auto) and (args.budget is not None or args.backoff is not None):
        parser.error("the worker chooses its own budget and backoff")
    if not args.worker:
        parser.error("expected --worker EXECUTABLE [OPTIONS...]")
    try:
        prompt = [int(token) for token in sys.stdin.buffer.read().split()]
        if not prompt or any(not 0 <= token < 262144 for token in prompt):
            parser.error("expected prompt IDs in 0..262143")
        command = [args.worker[0], "--tree-auto" if args.auto else "--tree-worker", *args.worker[1:]]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            if args.native or args.auto:
                result = continue_history(proc, prompt, args.n, auto=args.auto)
            else:
                result = generate(partial(exchange, proc), prompt, args.n,
                                  budget=15 if args.budget is None else args.budget,
                                  backoff=8 if args.backoff is None else args.backoff, eos=(args.eos,))
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait():
                sys.exit("unexpected worker output or exit status")
    except (OSError, EOFError, ValueError) as exc:
        sys.exit(str(exc))
    for token in result["tokens"]:
        if token == args.eos:
            break
        print(token)


if __name__ == "__main__":
    main()
