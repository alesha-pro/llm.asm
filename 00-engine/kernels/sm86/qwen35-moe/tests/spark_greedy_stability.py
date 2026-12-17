"""Greedy decode must be identical across runs on a given GPU (GB10 gate)."""
import argparse
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("executable")
    p.add_argument("model")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("-n", type=int, default=16)
    p.add_argument("--kv", choices=("fp16", "fp32"), default="fp16")
    args = p.parse_args()
    kv = f"--kv-{args.kv}"
    base = [
        args.executable,
        "-m",
        args.model,
        "--gpu",
        str(args.gpu),
        kv,
        "-p",
        "Name the capital of France.",
        "--tokens",
        "-n",
        str(args.n),
    ]

    def once():
        return list(map(int, subprocess.check_output(base, timeout=180).split()))

    ref = once()
    bad = 0
    for i in range(1, args.runs):
        got = once()
        if got != ref:
            bad += 1
            print(f"run {i + 1} mismatch at first diff:", file=sys.stderr)
            for j, (a, b) in enumerate(zip(ref, got)):
                if a != b:
                    print(f"  token {j}: {a} vs {b}", file=sys.stderr)
                    break
            if len(ref) != len(got):
                print(f"  lengths {len(ref)} vs {len(got)}", file=sys.stderr)
    rate = bad / max(1, args.runs - 1)
    print(f"greedy stability: {args.runs} runs, {bad} mismatches, flake_rate={rate:.3g}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()