"""Check Qwen3.5-MoE IQ dispatch without a driver, PLE or a model download."""
from pathlib import Path
import subprocess
import sys
import tempfile

from test_model import fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/trace"))
from cmp import load


def main(binary):
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "iq2.gguf"
        fixture(model, (16, 16, 22))
        subprocess.run([binary, "-m", model, "--gpu", "0", "--raw", "--max-seq", "256",
                        "-p", "01234567890123456", "-n", "2"], cwd=work, check=True,
                       stdout=subprocess.DEVNULL, timeout=30)
        launches, alloc_of, sizes, weights, *_ = load(binary, Path(work) / "trace.bin", True)
        experts = [(name, shape, p) for name, shape, p in launches if name.startswith("k_moe_expert_")]
        assert len(experts) == 6, [name for name, _, _ in experts]
        for i, batch in enumerate((17, 1, 1)):
            gate, down = experts[2*i:2*i+2]
            for (name, shape, p), suffix, row, ranks in (
                    (gate, "gate_up_swiglu_iq2xxs", 66, 2), (down, "down_accum_iq2s", 82, 1)):
                assert name == "k_moe_expert_" + suffix, name
                assert shape.startswith(f"g(64,{batch},{ranks}) b128 r64 "), shape
                assert (p[8], p[10], p[12], p[14], p[18]) == (256, row, 256, 2, 1)
                assert alloc_of(p[0] | p[1] << 32) == weights
                lut = p[22] | p[23] << 32
                base, size = sizes[alloc_of(lut)]
                assert base <= lut and lut + 33920 <= base + size
            assert gate[2][4:6] == down[2][2:4]  # SwiGLU output feeds Down
            assert gate[2][22:24] == down[2][22:24]
    print("Qwen3.5 IQ2 expert dispatch passed for prefill and decode")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
