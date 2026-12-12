#!/usr/bin/env python3
"""Compare Phase 1 and llama-bench on the same Linux CPU and Q8_0 weights."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess


def run(cmd, *, discard_stdout=False):
    print(shlex.join(cmd), flush=True)
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL if discard_stdout else subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, errors="replace", stdin=subprocess.DEVNULL)
    if p.returncode:
        raise ValueError(f"{cmd[0]} exited with {p.returncode}:\n{p.stderr.strip()}")
    return p.stderr if discard_stdout else p.stdout


def asm_sample(stderr, tokens, steps, threads):
    prompt = re.search(r"^PROMPT_TOKENS:([0-9,]+)$", stderr, re.M)
    prefill = re.search(r"^\[asm-llm\] prefill: (\d+) tok in [\d.]+ ms \(([\d.]+) tok/s\)$", stderr, re.M)
    decode = re.search(r"^\[asm-llm\] decode : (\d+) tok in [\d.]+ ms \(([\d.]+) tok/s, threads=(\d+)\)$",
                       stderr, re.M)
    if not (prompt and prefill and decode):
        raise ValueError(f"missing asm-llm timing or prompt IDs:\n{stderr.strip()}")
    if prompt[1] != tokens or int(prefill[1]) != tokens.count(",") + 1 or int(decode[3]) != threads:
        raise ValueError("asm-llm ran with a different prompt or thread count")
    if int(decode[1]) != steps + 1:
        raise ValueError(f"asm-llm emitted {decode[1]} tokens, expected {steps + 1}; "
                         "choose prompt IDs that don't end early or lower --decode-steps")
    return float(prefill[2]), float(decode[2])


def llama_sample(cmd, prompt, decode, depth, threads, repeats):
    rows = json.loads(run(cmd))
    if len(rows) != 1:
        raise ValueError(f"expected one llama-bench record, got {len(rows)}")
    row, = rows
    actual = tuple(row[k] for k in ("n_prompt", "n_gen", "n_depth", "n_threads", "n_gpu_layers"))
    if actual != (prompt, decode, depth, threads, 0):
        raise ValueError(f"llama-bench returned unexpected workload {actual}")
    samples = row["samples_ns"]
    if len(samples) != repeats or any(ns <= 0 for ns in samples):
        raise ValueError("llama-bench returned missing or invalid timing samples")
    return row, [(prompt + decode) * 1e9 / ns for ns in samples]


def identify(path):
    path = path.resolve(strict=True)
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return {"path": str(path), "sha256": sha.hexdigest()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asm-llm", type=Path, default=Path("build/asm-llm"))
    ap.add_argument("--llama-bench", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--asmbin", type=Path, required=True, help="Q8_0 import of the same GGUF")
    ap.add_argument("--tokens", required=True, help="exact comma-separated asm-llm prompt IDs")
    ap.add_argument("--decode-steps", type=int, default=64, help="timed decode forward passes (default: 64)")
    ap.add_argument("--threads", type=int, nargs="+", default=[1])
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--report", type=Path, help="save raw timing samples, commands and provenance as JSON")
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", a.tokens):
        ap.error("--tokens must contain nonnegative decimal IDs separated by commas")
    tokens = ",".join(str(int(t)) for t in a.tokens.split(","))
    prompt = tokens.count(",") + 1
    steps, repeats = a.decode_steps, a.repetitions
    if prompt > 8192 or steps < 1 or repeats < 2 or any(t < 1 for t in a.threads):
        ap.error("need 1..8192 prompt IDs, positive decode steps and threads, and at least two repetitions")

    try:
        inputs = {k: identify(getattr(a, k)) for k in ("asm_llm", "llama_bench", "gguf", "asmbin")}
        report = {"host": platform.platform(), "inputs": inputs, "prompt_ids": tokens,
                  "decode_steps": steps, "repetitions": repeats, "runs": []}
        for threads in a.threads:
            asm = [inputs["asm_llm"]["path"], "-m", inputs["asmbin"]["path"], "--tokens", tokens,
                   "-n", str(steps + 1), "-c", str(prompt + steps + 1), "-t", str(threads), "--print-tokens"]
            bench = [inputs["llama_bench"]["path"], "-m", inputs["gguf"]["path"], "-t", str(threads),
                     "-ngl", "0", "-dev", "none", "-r", str(repeats), "-o", "json"]
            pp = bench + ["-p", str(prompt), "-n", "0", "-d", "0"]
            tg = bench + ["-p", "0", "-n", str(steps), "-d", str(prompt)]

            run(asm, discard_stdout=True)  # untimed warmup, like llama-bench's default
            asm_rates = [asm_sample(run(asm, discard_stdout=True), tokens, steps, threads) for _ in range(repeats)]
            pp_record, llama_pp = llama_sample(pp, prompt, 0, 0, threads, repeats)
            tg_record, llama_tg = llama_sample(tg, 0, steps, prompt, threads, repeats)
            asm_pp, asm_tg = zip(*asm_rates)
            report["runs"].append({"threads": threads, "commands": {"asm": asm, "llama_pp": pp, "llama_tg": tg},
                                   "llama_pp_record": pp_record, "llama_tg_record": tg_record,
                                   "tok_s": {"asm_pp": asm_pp, "asm_tg": asm_tg,
                                             "llama_pp": llama_pp, "llama_tg": llama_tg}})

        llama = report["runs"][0]["llama_pp_record"]
        print(f"\nllama.cpp {llama['build_commit']} (build {llama['build_number']}), {llama['cpu_info']}")
        print(f"{prompt} prefill tokens / {steps} decode passes at prompt depth {prompt}; "
              f"{repeats} repetitions, tok/s as mean ± sample standard deviation\n")
        print("| Threads | asm-llm prefill | asm-llm decode | llama-bench pp | llama-bench tg |")
        print("|---:|---:|---:|---:|---:|")
        for row in report["runs"]:
            stats = [f"{statistics.mean(s):.2f} ± {statistics.stdev(s):.2f}" for s in row["tok_s"].values()]
            print("| " + " | ".join([str(row["threads"]), *stats]) + " |")
        if a.report:
            a.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as e:
        ap.exit(2, f"error: {e}\n")


if __name__ == "__main__":
    main()
