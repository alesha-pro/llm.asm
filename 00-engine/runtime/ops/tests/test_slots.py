"""Exercise the op host with trace_nvrm and the synthetic Qwen3-4B GGUF."""
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/trace"))
import cmp


def frame(op, slot=0, text=b""):
    return struct.pack("<III", op, slot, len(text)) + text


def reply(mask, *pairs):
    return b"".join(struct.pack("<II", *p) for p in (*pairs, (0xffffffff, mask)))


def check(engine, model, q35):
    # This file has a graph program, but slot mode belongs to qwen35.
    proc = subprocess.run([engine, "--slot-stream", "--slots", "2", "-m", q35,
                           "--gpu", "0", "--kv-fp16"], input=b"", capture_output=True,
                          env={"LLM_OPS_HYBRID": "/nonexistent/qwen35"}, timeout=30)
    assert proc.returncode == 126 and b"running /nonexistent/qwen35" in proc.stderr, proc
    assert not proc.stdout
    print("test_slots: Qwen3.5 slot requests go to qwen35")

    # No kernels execute under trace_nvrm. The token word stays zero.
    a, b = (0, 0), (1, 0)
    reject = 0xfffffffe
    cases = [
        (frame(1, 1, b"abc"), reply(2)),
        (frame(1, 0, b"x" * 30), reply(2, (reject, 0))),
        (frame(1, 0, b"x" * 29), reply(3)),  # prompt + generation = 32
        (frame(1, 1, b"busy"), reply(3, (reject, 1))),
        (frame(1, 2, b"bad slot"), reply(3, (reject, 2))),
        (frame(2, 1), reply(3, a, b)),
        (frame(2), reply(3, a, b)),
        (frame(3, 0), reply(2)),
        (frame(1, 0, b"a\0b"), reply(2, (reject, 0))),
        (frame(1, 0, b"x" * 131073), reply(2, (reject, 0))),
        (frame(1, 0, b"xy"), reply(3)),
        (frame(2), reply(1, a, b)),
        (frame(2), reply(1, a)),
        (frame(2), reply(0, a)),
        (frame(2), reply(0)),
    ]
    args = [engine, "--slot-stream", "--slots", "2", "-m", model, "--kv-fp16",
            "--raw", "--max-seq", "32", "-n", "3"]
    proc = subprocess.run(args, input=b"".join(cmd for cmd, _ in cases),
                          stdout=subprocess.PIPE, check=True, timeout=180)
    assert proc.stdout == reply(0) + b"".join(r for _, r in cases), proc.stdout

    # In both kernels the state pointer follows K, V and the two RoPE tables.
    launches, allocation, *_ = cmp.load(engine, "trace.bin", False)
    offsets = {"k_qk_norm_rope_kv_batch_f16": 6, "k_fused_qk_rope_gqa_f16": 12}
    rows = []
    heads = []
    prompts = []
    for kernel, _, params in launches:
        if kernel in offsets:
            i = offsets[kernel]
            rows.append(tuple(params[j] | params[j + 1] << 32 for j in (i, i + 2, i + 8)))
        elif kernel == "k_argmax_p2":
            heads.append(params[2] | params[3] << 32)
        elif kernel.startswith("k_embed_batch_"):
            prompts.append(params[4] | params[5] << 32)
    layers = 36
    first, second = rows[:layers], rows[layers:2 * layers]
    assert len(first) == len(second) == layers
    visits = (0, 1, 0, 1, 0, 1, 0, 0)
    assert rows == [row for s in visits for row in (first, second)[s]]
    assert [state for _, _, state in rows] == [addr for addr in heads for _ in range(layers)]
    assert len(prompts) == 3 and prompts[0] == prompts[2] != prompts[1]
    owners = [{allocation(addr) for row in slot for addr in row} for slot in (first, second)]
    assert all(None not in ids and len(ids) == 3 for ids in owners)
    assert owners[0].isdisjoint(owners[1])
    print("test_slots: separate KV and token state across prefill, decode, cancel and reuse")


if __name__ == "__main__":
    check(*sys.argv[1:])
