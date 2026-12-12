"""Check the SM37 kernel pack and sass_sm37.inc against the SASS toolchain.

Run with `make test` in this directory, which builds the objects first.
- k_smoke must equal tools/sass-toolchain/hello_sm37.sass, which the
  toolchain's tests hold to CUDA 11.4 ptxas's bytes.
- test_sass_sm37.asm must equal test_sass_sm37.sass: every macro, with
  edge-case operands, labels, branches and alignment.
- Bad operands must stop NASM.
`make verify-sass TARGET=nvidia-gk210 NVDISASM=...` in 00-engine checks the
pack against CUDA 11.4 nvdisasm as well.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / "tools" / "sass-toolchain"
BUILD = HERE / "build"
NASM = os.environ.get("NASM", "nasm")
sys.path.insert(0, str(TOOLS))

import kepler  # noqa: E402
from images import read_image  # noqa: E402


def kernels(obj):
    """{name: bytes} for each k_* entry of a NASM object, in address order."""
    image = read_image(obj)
    bounds = [start for start, _ in image.entries] + [len(image.data)]
    return image, {name: image.data[bounds[i]:bounds[i + 1]]
                   for i, (_, name) in enumerate(image.entries)}


def assemble_with_nasm(body):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.asm"
        src.write_text(f'bits 64\n%include "sass_sm37.inc"\nsection .rodata align=256\n{body}\n')
        return subprocess.run([NASM, "-Werror", "-f", "elf64", f"-I{HERE}/", "-o",
                               Path(tmp) / "t.o", src], capture_output=True, text=True)


class KernelPackTests(unittest.TestCase):
    def test_smoke_kernel_matches_ptxas(self):
        _, ks = kernels(BUILD / "kernels_sm37.o")
        listing = (TOOLS / "hello_sm37.sass").read_text()
        self.assertEqual(ks["k_smoke"], kepler.assemble(listing))

    def test_pack_layout(self):
        image, ks = kernels(BUILD / "kernels_sm37.o")
        self.assertTrue(ks)
        for start, name in image.entries:
            with self.subTest(kernel=name):
                self.assertEqual(start % 256, 0)
        ops = list(kepler.instructions(image.data))
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), image.data)

    def test_macros_match_toolchain(self):
        image, ks = kernels(BUILD / "test_sass_sm37.o")
        self.assertEqual([s for s, _ in image.entries], [0, 0x100, 0x200])
        listing = (HERE / "test_sass_sm37.sass").read_text()
        self.assertEqual(image.data, kepler.assemble(listing))

    def test_bad_operands_stop_the_build(self):
        good = "K_MOV_C0 R1, 0x44, 0x30\nK_END_KERNEL\nK_PACK_END"
        self.assertEqual(assemble_with_nasm(good).returncode, 0, assemble_with_nasm(good).stderr)
        for body in ["K_MOV_C0 R1, 0x42, 0x30",          # unaligned constant offset
                     "K_MOV_C0 R1, 0x8000, 0x30",        # beyond the signed 14-bit word index
                     "K_MOV_C0 256, 0x44, 0x30",         # no such register
                     "K_MOV_C0 R1, 0x44, 0x100",         # schedule byte
                     "K_EXIT 0x2e, 16",                  # guard
                     "K_ISCADD_CC_C0 R2, R0, 0x140, 32, 0x20",
                     "K_EXIT 0x2e\nK_PACK_END"]:         # group left open
            with self.subTest(body=body):
                if "K_PACK_END" not in body:
                    body += "\nK_END_KERNEL\nK_PACK_END"
                self.assertNotEqual(assemble_with_nasm(body).returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
