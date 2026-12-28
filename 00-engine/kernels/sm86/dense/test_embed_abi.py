#!/usr/bin/env python3
"""Verify SM86 dense --embed --serve-abi (ABI_EMBED 0x1006) protocol and numerical parity on hardware.

Usage:
    python3 test_embed_abi.py --model /path/to/qwen3-embedding.gguf [--bin build/asm-llm-gpu] \
        [--max-seq 256] [--ollama-url http://127.0.0.1:11434 --ollama-model qwen3-embedding:0.6b]

Checks:
  1. --embed without --serve-abi exits non-zero with usage mentioning --embed.
  2. count=0 empty batch -> ABI_EMBED_OK (0x1107, count=0, dim>0, total=0, 0 float bytes).
  3. Single vs batch(3) (flags=5: L2-norm + EOS): unit L2 norm (|norm-1| < 1e-5),
     exact batch == single agreement (max_abs == 0.0), and 2x repeatability (0.0 diff).
  4. Truncate flag (flags=3 vs flags=1) on an input exceeding max_seq.
  5. Malformed frames (ABI_BEGIN in embed mode, reserved flags bit 3, truncated string length,
     trailing garbage bytes, count > 256) all return ABI_ERROR (0x1105) and leave the session
     healthy for subsequent valid ABI_EMBED requests.
  6. Optional reference cosine comparison against an Ollama /api/embed endpoint.
"""
import argparse
import json
import math
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

ABI_BEGIN = 0x1001
ABI_EMBED = 0x1006
ABI_ERROR = 0x1105
ABI_EMBED_OK = 0x1107


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"short read: got {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(proc, kind, req_id, payload=b""):
    proc.stdin.write(struct.pack("<IIQ", kind, len(payload), req_id))
    if payload:
        proc.stdin.write(payload)
    proc.stdin.flush()


def recv_frame(proc):
    kind, length, req_id = struct.unpack("<IIQ", read_exact(proc.stdout, 16))
    payload = read_exact(proc.stdout, length) if length else b""
    return kind, req_id, payload


def pack_embed_payload(flags, texts):
    parts = [struct.pack("<II", flags, len(texts))]
    for s in texts:
        b = s.encode("utf-8")
        parts.append(struct.pack("<I", len(b)) + b)
    return b"".join(parts)


def parse_embed_ok(payload):
    assert len(payload) >= 16, f"short ABI_EMBED_OK header: {len(payload)}"
    count, dim, total_tok, pad = struct.unpack("<IIII", payload[:16])
    assert pad == 0, f"non-zero reserved header field: {pad}"
    expected = 16 + count * dim * 4
    assert len(payload) == expected, f"payload len {len(payload)} != {expected}"
    vecs = []
    for i in range(count):
        off = 16 + i * dim * 4
        vecs.append(struct.unpack(f"<{dim}f", payload[off : off + dim * 4]))
    return count, dim, total_tok, vecs


def l2_norm(v):
    return math.sqrt(sum(x * x for x in v))


def cosine(a, b):
    na, nb = l2_norm(a), l2_norm(b)
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def ollama_embed(url, model, texts):
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/embed",
        data=json.dumps({"model": model, "input": texts}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))["embeddings"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", default=str(Path(__file__).resolve().parent / "build/asm-llm-gpu"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ollama-url", default=None)
    ap.add_argument("--ollama-model", default=None)
    args = ap.parse_args()

    # 1. --embed without --serve-abi must fail with usage mentioning --embed
    r = subprocess.run([args.bin, "--embed", "-m", args.model, "-p", "hi"], capture_output=True, text=True)
    assert r.returncode != 0 and "--embed" in r.stderr, f"expected usage error, got rc={r.returncode} stderr={r.stderr!r}"
    print("[PASS] --embed without --serve-abi rejected with usage")

    proc = subprocess.Popen(
        [args.bin, "--embed", "--serve-abi", "-m", args.model, "--max-seq", str(args.max_seq), "--gpu", str(args.gpu)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # 2. count=0 empty batch
        send_frame(proc, ABI_EMBED, 1, pack_embed_payload(5, []))
        kind, rid, pay = recv_frame(proc)
        assert kind == ABI_EMBED_OK and rid == 1, f"count=0 failed: {kind:#x} rid={rid}"
        count, dim, total_tok, vecs = parse_embed_ok(pay)
        assert (count, total_tok, len(vecs)) == (0, 0, 0) and dim > 0
        print(f"[PASS] count=0 empty batch -> ABI_EMBED_OK (dim={dim})")

        # 3. Single vs batch(3) + L2 norm + repeatability
        texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Hand-assembled GPU kernels remove driver and runtime overhead.",
            "Embedding vectors enable semantic search over technical documents.",
        ]
        singles = []
        for idx, txt in enumerate(texts, start=10):
            send_frame(proc, ABI_EMBED, idx, pack_embed_payload(5, [txt]))
            kind, rid, pay = recv_frame(proc)
            assert kind == ABI_EMBED_OK and rid == idx
            c, d, _, vs = parse_embed_ok(pay)
            assert c == 1 and d == dim
            assert abs(l2_norm(vs[0]) - 1.0) < 1e-5, f"bad L2 norm: {l2_norm(vs[0])}"
            singles.append(vs[0])

        t0 = time.monotonic()
        send_frame(proc, ABI_EMBED, 20, pack_embed_payload(5, texts))
        kind, rid, pay = recv_frame(proc)
        t_batch_ms = (time.monotonic() - t0) * 1000.0
        assert kind == ABI_EMBED_OK and rid == 20
        c, d, tot, batch = parse_embed_ok(pay)
        assert c == len(texts) and d == dim and tot >= len(texts)
        max_bs = max(abs(a - b) for s, bv in zip(singles, batch) for a, b in zip(s, bv))
        assert max_bs == 0.0, f"batch vs single max_abs_diff={max_bs}"

        send_frame(proc, ABI_EMBED, 21, pack_embed_payload(5, texts))
        kind, rid, pay2 = recv_frame(proc)
        assert kind == ABI_EMBED_OK and rid == 21 and pay2 == pay
        print(f"[PASS] batch(3) == single (max_abs=0.0, L2={l2_norm(batch[0]):.7f}, repeat byte-exact, {t_batch_ms:.2f} ms)")

        # 4. Over-length input: flags=1 (no truncate) -> ABI_ERROR; flags=3 (truncate) -> ABI_EMBED_OK
        long_text = " ".join(["token"] * (args.max_seq + 32))
        send_frame(proc, ABI_EMBED, 30, pack_embed_payload(1, [long_text]))
        kind, rid, _ = recv_frame(proc)
        assert kind == ABI_ERROR and rid == 30, f"expected ABI_ERROR for over-length without truncate, got {kind:#x}"
        send_frame(proc, ABI_EMBED, 31, pack_embed_payload(3, [long_text]))
        kind, rid, pay = recv_frame(proc)
        assert kind == ABI_EMBED_OK and rid == 31
        _, _, tot_tr, vs_tr = parse_embed_ok(pay)
        assert tot_tr <= args.max_seq and abs(l2_norm(vs_tr[0]) - 1.0) < 1e-5
        print(f"[PASS] over-length handling (no-truncate -> ABI_ERROR, truncate -> ABI_EMBED_OK tot={tot_tr})")

        # 5. Malformed frames + reserved flags bits + clean session recovery
        bad_cases = [
            ("ABI_BEGIN in embed mode", ABI_BEGIN, 40, struct.pack("<If", 4, 0.0) + b"hi"),
            ("reserved flags bit 3", ABI_EMBED, 41, pack_embed_payload(0x8 | 5, ["hi"])),
            ("truncated payload", ABI_EMBED, 42, struct.pack("<III", 5, 1, 99) + b"short"),
            ("trailing garbage bytes", ABI_EMBED, 43, pack_embed_payload(5, ["hi"]) + b"X"),
            ("count > 256", ABI_EMBED, 44, struct.pack("<II", 5, 257)),
        ]
        for label, k_in, rid_in, p_in in bad_cases:
            send_frame(proc, k_in, rid_in, p_in)
            kind, rid, _ = recv_frame(proc)
            assert kind == ABI_ERROR and rid == rid_in, f"{label}: expected ABI_ERROR, got {kind:#x} rid={rid}"
        send_frame(proc, ABI_EMBED, 50, pack_embed_payload(5, [texts[0]]))
        kind, rid, pay_rec = recv_frame(proc)
        assert kind == ABI_EMBED_OK and rid == 50
        _, _, _, vs_rec = parse_embed_ok(pay_rec)
        assert vs_rec[0] == singles[0]
        print(f"[PASS] {len(bad_cases)} malformed/reserved frames -> ABI_ERROR + bit-exact recovery")

        # 6. Optional Ollama reference check
        if args.ollama_url and args.ollama_model:
            ref = ollama_embed(args.ollama_url, args.ollama_model, texts)
            cosines = [cosine(a, b) for a, b in zip(batch, ref)]
            assert min(cosines) > 0.999, f"low cosine vs Ollama: {cosines}"
            print(f"[PASS] Ollama ({args.ollama_model}) cosines: {[round(c, 5) for c in cosines]}")
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert proc.returncode == 0, f"engine exited {proc.returncode}: {proc.stderr.read().decode(errors='replace')}"
    print("[PASS] test_embed_abi: all checks passed")


if __name__ == "__main__":
    main()
