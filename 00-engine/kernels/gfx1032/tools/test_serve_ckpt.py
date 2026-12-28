#!/usr/bin/env python3
"""Verify QWEN4 serve_abi system-prompt checkpoint parity on hardware.

Runs three cases against --serve-abi at temperature 0:
  1. Cold B on a fresh process (cached_tokens == 0).
  2. Request A (same system prompt, different user message) followed by B on a
     second fresh process (B must hit the checkpoint: cached_tokens > 0) and
     checks that B's generated token pieces are byte-identical to Cold B.
  3. Request C (system prompt modified in its last token) after B on the warm
     process (checkpoint must be dropped: cached_tokens == 0) and checks that
     C's generated token pieces match a Cold C run on a fresh process.
"""
import struct
import subprocess
import sys
import time

ABI_BEGIN = 0x1001
ABI_NEXT = 0x1002
ABI_READY = 0x1101
ABI_TOKEN = 0x1102
ABI_END = 0x1103
ABI_ERROR = 0x1105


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


def run_request(proc, req_id, prompt, n_tokens):
    payload = struct.pack("<If", n_tokens, 0.0) + prompt.encode("utf-8")
    t0 = time.monotonic()
    send_frame(proc, ABI_BEGIN, req_id, payload)
    kind, rid, pay = recv_frame(proc)
    t_ready = time.monotonic() - t0
    assert kind == ABI_READY and rid == req_id, f"unexpected reply: {kind:#x} rid={rid}"
    prompt_toks, cached_toks = struct.unpack("<II", pay)
    pieces = []
    for _ in range(n_tokens):
        send_frame(proc, ABI_NEXT, req_id)
        kind, rid, pay = recv_frame(proc)
        assert rid == req_id
        if kind == ABI_END:
            break
        assert kind == ABI_TOKEN, f"unexpected token reply: {kind:#x}"
        pieces.append(pay)
    return prompt_toks, cached_toks, t_ready, pieces


def start_engine(binary, model, max_seq):
    cmd = [binary, "-m", model, "--max-seq", str(max_seq), "--serve-abi"]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def main():
    if len(sys.argv) < 3:
        sys.exit(f"usage: {sys.argv[0]} <asm-llm-qwen4> <model.gguf> [n_tokens=32] [max_seq=2048]")
    binary, model = sys.argv[1], sys.argv[2]
    n_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    max_seq = int(sys.argv[4]) if len(sys.argv) > 4 else 2048

    # System prompt >= 128 tokens so the <|im_end|> checkpoint triggers;
    # full prompts >= 256 tokens.
    sys_body = (
        "You are a concise, deterministic technical assistant. "
        "Follow every instruction literally and answer in plain English. "
    ) * 14
    sys_prompt = f"<|im_start|>system\n{sys_body}End.<|im_end|>\n"
    sys_mutated = f"<|im_start|>system\n{sys_body}Done.<|im_end|>\n"

    user_a = (
        "<|im_start|>user\n"
        + ("Context filler sentence about networking and storage systems. " * 14)
        + "What is 7 + 8?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    user_b = (
        "<|im_start|>user\n"
        + ("Background note about European geography and capitals. " * 14)
        + "Name the capital of France and the capital of Germany.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    prompt_a = sys_prompt + user_a
    prompt_b = sys_prompt + user_b
    prompt_c = sys_mutated + user_b

    # 1. Cold B
    p1 = start_engine(binary, model, max_seq)
    try:
        pt_b_cold, ct_b_cold, dt_b_cold, tok_b_cold = run_request(p1, 1, prompt_b, n_tokens)
    finally:
        p1.stdin.close()
        p1.wait()
    print(f"[cold B]    prompt={pt_b_cold} cached={ct_b_cold} ready={dt_b_cold:.3f}s text={b''.join(tok_b_cold).decode('utf-8', 'replace')!r}")
    assert pt_b_cold >= 256 and ct_b_cold == 0

    # 2. Warm A -> B (restored) -> C (mutated system prompt, must invalidate)
    p2 = start_engine(binary, model, max_seq)
    try:
        pt_a, ct_a, dt_a, _ = run_request(p2, 10, prompt_a, 4)
        print(f"[warm A]    prompt={pt_a} cached={ct_a} ready={dt_a:.3f}s")
        assert ct_a == 0
        pt_b_warm, ct_b_warm, dt_b_warm, tok_b_warm = run_request(p2, 11, prompt_b, n_tokens)
        print(f"[restored B] prompt={pt_b_warm} cached={ct_b_warm} ready={dt_b_warm:.3f}s text={b''.join(tok_b_warm).decode('utf-8', 'replace')!r}")
        assert ct_b_warm >= 128, f"expected checkpoint restore (cached >= 128), got {ct_b_warm}"
        assert tok_b_warm == tok_b_cold, f"restored B diverged from cold B!\n  cold={tok_b_cold}\n  warm={tok_b_warm}"

        pt_c_warm, ct_c_warm, dt_c_warm, tok_c_warm = run_request(p2, 12, prompt_c, n_tokens)
        print(f"[mutated C] prompt={pt_c_warm} cached={ct_c_warm} ready={dt_c_warm:.3f}s text={b''.join(tok_c_warm).decode('utf-8', 'replace')!r}")
        assert ct_c_warm == 0, f"expected checkpoint invalidation (cached == 0), got {ct_c_warm}"
    finally:
        p2.stdin.close()
        p2.wait()

    # 3. Cold C reference
    p3 = start_engine(binary, model, max_seq)
    try:
        pt_c_cold, ct_c_cold, dt_c_cold, tok_c_cold = run_request(p3, 20, prompt_c, n_tokens)
    finally:
        p3.stdin.close()
        p3.wait()
    print(f"[cold C]    prompt={pt_c_cold} cached={ct_c_cold} ready={dt_c_cold:.3f}s text={b''.join(tok_c_cold).decode('utf-8', 'replace')!r}")
    assert ct_c_cold == 0
    assert tok_c_warm == tok_c_cold, f"invalidated C diverged from cold C!\n  cold={tok_c_cold}\n  warm={tok_c_warm}"

    print(f"[PASS] serve_abi checkpoint parity: {len(tok_b_cold)}/{len(tok_b_cold)} pieces identical (restored vs cold B), invalidation exact (C)")


if __name__ == "__main__":
    main()
