"""SM89 instruction emulation, Qwen3.5 Q2_K launch checks and optional GPU logits."""
import argparse
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from sass_emu import Kernels, Memory
from test_model import fixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "quant-lab"))
sys.path.insert(0, str(HERE.parents[3] / "tools/trace"))
from cmp import load
from quant import dequantize


def emulate(obj):
    kernels = Kernels.from_object(obj, arch="SM89")
    memory = Memory()
    # A row crosses a 4 GiB boundary. Every pointer in the launch is 64-bit.
    memory.top = 0x7f00ffffffc0
    rng = np.random.default_rng(89)
    batch, ranks, experts, n, k = 2, 2, 3, 3, 512
    row = 84 * (k//256)

    def put(a, align=256):
        va = memory.alloc(a.nbytes, align=align)
        memory.put(va, a)
        return va

    def weights():
        buf = rng.integers(0, 256, (experts*n*k//256, 84), dtype=np.uint8)
        buf[:, 80:] = np.frombuffer(struct.pack("<ee", 1/1024, 1/512), np.uint8)
        ref = np.frombuffer(dequantize("Q2_K", buf.tobytes()), "<f4")
        return put(buf, 4), ref.reshape(experts, n, k).astype(np.float64)

    g, gate = weights()
    u, up = weights()
    ids = np.array([[2, 0], [1, 2]], np.uint32)
    probs = np.array([[0.25, 0.75], [0.625, 0.375]], np.float32)
    x = rng.standard_normal((batch, ranks, k)).astype(np.float32)
    index = put(ids)

    def run(name, grid, inputs, expected, active=1, stride=1, indexed=0, aux=0, tokens=index):
        dest = put(np.full(expected.size + 1, np.nan, np.float32))
        params = struct.pack("<11Q", g, put(inputs), dest, tokens, k, row, n,
                             active, stride, indexed, aux)
        kernels.launch("k_" + name + "_q2k", grid, 32, params, memory, regs=64, shmem=1024)
        actual = memory.get(dest, np.float32, expected.size + 1)
        assert np.isnan(actual[-1]), name
        np.testing.assert_allclose(actual[:-1].reshape(expected.shape), expected,
                                   atol=2e-6, rtol=2e-5, err_msg=name)

    t = np.array([2, 0], np.uint32)
    run("embed", (1, batch, 1), x, gate[0, t], tokens=put(t))
    run("gemv", (n, batch, 1), x[:, 0], x[:, 0] @ gate[0].T)
    run("gemv", (n, batch, ranks), x[:, 0],
        np.einsum("brnk,bk->brn", gate[ids], x[:, 0]), ranks, 1, 1)
    a = np.einsum("brnk,bk->brn", gate[ids], x[:, 0])
    b = np.einsum("brnk,bk->brn", up[ids], x[:, 0])
    run("moe_expert_gate_up_swiglu", (n, batch, ranks), x[:, 0],
        a*b/(1+np.exp(-a)), ranks, 1, 1, u)
    run("moe_expert_down_accum", (n, batch, 1), x,
        np.einsum("brnk,brk,br->bn", gate[ids], x, probs), ranks, ranks, 1, put(probs))
    print("SM89 Q2_K emulation passed for embed, GEMV, indexed GEMV, Gate/Up and Down")


def dispatch(build, gpu):
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "q2.gguf"
        trace = build / "qwen35-trace"
        for kinds in ((10, 10, 10), (10, 12, 13)):
            count, expected = fixture(model, kinds)
            cmd = [build / "qwen35", "-m", model]
            assert subprocess.check_output(cmd + ["--inspect"]).strip() == f"tensor count = {count}".encode()
            subprocess.run([trace, "-m", model, "--gpu", "0", "--raw", "--max-seq", "256",
                            "-p", "01234567890123456", "-n", "2"], cwd=work, check=True,
                           stdout=subprocess.DEVNULL, timeout=30)
            launches = load(trace, Path(work) / "trace.bin", True)[0]
            names = ["gate_up_swiglu", "down_accum"]
            kernels = ["k_moe_expert_" + s + "_q2k" for s in names] if kinds[1] == 10 else ["k_gemv_q2k"]
            hits = [(name, p[10]) for name, _, p in launches if name.endswith("_q2k")]
            assert hits == [(s, 84) for s in kernels]*3, hits
            if gpu is not None:
                data = subprocess.check_output(cmd + ["--gpu", str(gpu), "--token", "65", "--dump-logits"])
                actual = np.frombuffer(data, "<f4")
                np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4, equal_nan=False)
                print(kinds, "GPU max logit error", np.max(np.abs(actual-expected)))
    print("Q2_K prefill and decode launch checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    emulate(args.build / "kernels.o")
    dispatch(args.build.resolve(), args.gpu)
