"""Compare resident Engine ABI v1 pipes and --serve-ring on Linux x86-64."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import signal
import struct
import subprocess
import time

from ring_client import BEGIN, NEXT, READY, TOKEN, END, Ring, exchange

now = time.monotonic_ns


def vocabulary(model):
    # The stock ABI returns a single GPT byte-mapped piece per NEXT, not IDs.
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    reverse = {chr(i): i for i in visible}
    reverse.update({chr(256 + j): i for j, i in enumerate(sorted(set(range(256)) - visible))})
    key = b"tokenizer.ggml.tokens"
    marker = struct.pack("<Q", len(key)) + key + struct.pack("<II", 9, 8)
    ids = {}
    with open(model, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        offset = m.find(marker)
        if offset < 0:
            raise ValueError("no GGUF token array")
        offset += len(marker)
        count, = struct.unpack_from("<Q", m, offset)
        offset += 8
        if not 0 < count <= 262144:
            raise ValueError("invalid vocabulary size")
        for i in range(count):
            n, = struct.unpack_from("<Q", m, offset)
            offset += 8
            if n > len(m) - offset:
                raise ValueError("truncated vocabulary")
            text = m[offset:offset+n].decode()
            offset += n
            piece = bytes(reverse.get(c, 0) for c in text)
            ids[piece] = None if piece in ids else i
    return ids


CODE = ("Write a complete Python standard library application implementing a chess game, "
        "including all rules, castling, promotion, move parsing, check, undo, board printing "
        "and unit tests. Provide one long Python code block with no explanations and no placeholders.")


def render(prompt):
    return (b"<|im_start|>user\n" + prompt +
            b"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def turn(proc, ring, rid, prompt, limit, depth=1):
    payload = struct.pack("<If", limit, 0.) + prompt
    start = now()
    stream = ring.start(proc, rid, payload, depth) if depth > 1 else None
    kind, data = stream.recv() if stream else exchange(proc, ring, BEGIN, rid, payload)
    ready = now()
    if kind != READY:
        raise ValueError(f"expected READY, got {kind:#x}")
    count, cached = struct.unpack("<II", data)
    if not 0 <= cached <= count or not count:
        raise ValueError("invalid READY counts")
    pieces, times = [], []
    for _ in range(limit + 1):
        kind, data = stream.recv() if stream else exchange(proc, ring, NEXT, rid)
        stamp = now()
        if (kind, data) == (END, b""):
            break
        if kind != TOKEN:
            raise ValueError(f"expected TOKEN, got {kind:#x}")
        times.append(stamp)
        pieces.append(data)
    else:
        raise ValueError("missing END")
    if not pieces:
        raise ValueError("zero output tokens")
    duration = times[-1] - times[0]
    return dict(peak_inflight=stream.peak if stream else 1, prompt_tokens=count, cached_tokens=cached, tokens=len(times),
                ready_ms=(ready-start)/1e6, ttft_ms=(times[0]-start)/1e6,
                decode_ms=duration/1e6, tok_s=(len(times)-1)*1e9/duration if duration else None,
                us=[(t-times[0])//1000 for t in times],
                piece_sha256=hashlib.sha256(b"".join(struct.pack("<I", len(p))+p for p in pieces)).hexdigest()), pieces


def alarm(*_):
    raise TimeoutError("engine timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", "-m", required=True)
    parser.add_argument("--ple-gguf")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--ring", action="store_true")
    parser.add_argument("--depth", type=int, choices=range(1, 5), default=1,
                        help="outstanding ring pulls; 1 uses synchronous NEXT")
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--max-seq", type=int, default=4096)
    parser.add_argument("--raw", action="store_true", help="already rendered prompt")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", default=CODE)
    group.add_argument("--prompt-file", type=Path)
    parser.add_argument("-n", "--tokens", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--reference", type=Path, help="stock JSONL; compare to first row")
    parser.add_argument("--expect-hit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.depth > 1 and not args.ring:
        parser.error("pipelining requires --ring")
    prompt = args.prompt_file.read_bytes() if args.prompt_file else args.prompt.encode()
    if not args.raw:
        prompt = render(prompt)
    if not 0 < len(prompt) <= 131072 or min(args.repeat, args.tokens, args.timeout) < 1:
        parser.error("invalid prompt size, limit, timeout or repeat")
    if args.expect_hit and args.repeat < 2:
        parser.error("--expect-hit needs two or more turns")
    cmd = [args.engine, "-m", args.model, "--gpu", str(args.gpu), "--max-seq", str(args.max_seq),
           "--serve-ring" if args.ring else "--serve-abi"]
    if args.ple_gguf:
        cmd += ["--ple-gguf", args.ple_gguf]
    if args.no_mtp:
        cmd += ["--no-mtp"]
    meta = dict(cmd=cmd, depth=args.depth, prompt_sha256=hashlib.sha256(prompt).hexdigest(), limit=args.tokens)
    if args.dry_run:
        print(json.dumps(meta))
        return
    meta["engine_sha256"] = hashlib.sha256(Path(args.engine).read_bytes()).hexdigest()
    ids = vocabulary(args.model)
    ref = json.loads(args.reference.read_text().splitlines()[0]) if args.reference else None
    signal.signal(signal.SIGALRM, alarm)
    ring = Ring() if args.ring else None
    proc = subprocess.Popen(cmd, stdin=ring.fd if ring else subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        signal.alarm(args.timeout)
        turn(proc, ring, 1, render(b"Name the capital of France."), 4, args.depth)
        for i in range(args.repeat):
            signal.alarm(args.timeout)
            row, pieces = turn(proc, ring, i+2, prompt, args.tokens, args.depth)
            row.update(meta, trial=i+1, ids=[ids[p] for p in pieces])
            print(json.dumps(row, separators=(",", ":")), flush=True)
            if args.expect_hit and i and row["cached_tokens"] != row["prompt_tokens"]:
                raise ValueError("missed repeated prompt")
            if ref is None:
                ref = row
            for key in ("prompt_sha256", "limit", "prompt_tokens", "piece_sha256", "ids"):
                if row[key] != ref[key]:
                    raise ValueError(f"parity failure: {key}")
        if ring:
            ring.shutdown()
        else:
            proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError(f"engine exit {proc.returncode}")
    finally:
        signal.alarm(0)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if ring:
            ring.close()


if __name__ == "__main__":
    main()
