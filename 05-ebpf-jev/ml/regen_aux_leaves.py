#!/usr/bin/env python3
"""Regenerate ml/out/gbdt_aux_leaves.npy without torch.

The guest e2e (testbed/verify.py) reads this gitignored derived artifact:
the GBDT tree-head banks the warden loads for its oblivious_gbdt and
recurrent_jev modes (--tree-heads). evaluate.py writes it as a side effect
of the full evaluation, but that path imports torch for the neural
comparators, which a bare Pi 4 host does not carry. This script reproduces
only the deployed GBDT leaf banks:

    deployed = rint(leaves * 8 * rt / (256 * tz))
    leaves   = trees.fit(X_train, Y_train)         (symmetric depth-4 GBDT)
    tz       = temperature(predict(..., X_cal), Y_cal)
    rt       = frozen recurrent temperature (eval_metrics.json)

X/Y replicate neural.Data's extraction: each row's final non-fork event's
16 embedding coordinates followed by 16 zero pad coordinates, paired with
the 4 per-head labels. A sanity assert checks deployed[:,:,0] still equals
the committed ebpf_jev_gbdt.bin leaf bank so any drift is caught.

    python3 ml/generate_dataset.py    # only if ml/data/ is empty
    python3 ml/regen_aux_leaves.py
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from trees import ABI, fit, predict


def temperature(z, y):
    ts = np.exp(np.linspace(np.log(.125), np.log(8), 257))
    return float(min(ts, key=lambda t: np.mean(np.logaddexp(0, z / t) - y * z / t)))


def load_xy(split):
    rows = [json.loads(s) for s in gzip.open(ROOT / "data" / f"{split}.jsonl.gz", "rt")]
    X, Y = [], []
    for r in rows:
        steps = [e for e in r["events"] if e["kind"] != "fork"]
        X.append(list(steps[-1]["x"]) + [0] * 16)
        Y.append(r["labels"])
    return np.array(X, dtype=np.int8), np.array(Y, dtype=np.int64)


def main():
    if not (ROOT / "data" / "train.jsonl.gz").exists():
        sys.exit("ml/data is empty — run: python3 ml/generate_dataset.py")
    out = ROOT / "out"
    with open(out / "eval_metrics.json") as f:
        rt = json.load(f)["models"]["recurrent_jev"]["temperature"]
    x_train, y_train = load_xy("train")
    x_cal, y_cal = load_xy("cal")
    a, leaves = fit(x_train, y_train)
    tz = temperature(predict(a, leaves, x_cal), y_cal)
    deployed = np.rint(leaves.astype(float) * 8 * rt / (256 * tz)).astype("<i2")
    committed = np.frombuffer((out / "ebpf_jev_gbdt.bin").read_bytes(), dtype=ABI)[0]
    if not np.array_equal(deployed[:, :, 0], committed["leaves"]):
        sys.exit("regeneration drifted from committed ebpf_jev_gbdt.bin leaf bank")
    np.save(out / "gbdt_aux_leaves.npy", deployed[:, :, 1:])
    print(f"wrote ml/out/gbdt_aux_leaves.npy  tz={tz:.6f} rt={rt:.6f}  sanity=OK")


if __name__ == "__main__":
    main()