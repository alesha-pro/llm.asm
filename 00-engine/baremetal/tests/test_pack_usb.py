"""qwen35/pack_usb.sh: the layout of the USB image.

Builds images from small stand-in files and reads them back: the partition
table with sgdisk and by hand, the two FAT volumes with fsck.fat and mtools,
the model area as the loader reads it.

    python3 tests/test_pack_usb.py
"""
import os
import shutil
import struct
import subprocess
import unittest
import uuid
from pathlib import Path

BM = Path(__file__).resolve().parent.parent
WORK = BM / "build/pack_usb_test"
MIB = 1 << 20
ENV = dict(os.environ, MTOOLS_SKIP_CHECK="1")
ESP_TYPE = "C12A7328-F81F-11D2-BA4B-00A0C93EC93B"
DATA_TYPE = "EBD0A0A2-B9E5-4433-87C0-68B6B72699C7"      # basic data: other systems mount it
LINUX_TYPE = "0FC63DAF-8483-4772-8E79-3D69D8477DE4"


def sh(*cmd, check=True):
    p = subprocess.run([str(c) for c in cmd], cwd=BM, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check and p.returncode:
        raise AssertionError(f"{cmd}: {p.stdout.decode()}")
    return p.returncode, p.stdout


class Image:
    def __init__(self, path):
        self.path = path
        self.size = path.stat().st_size
        with open(path, "rb") as f:
            f.seek(512)
            hdr = f.read(512)
            assert hdr[:8] == b"EFI PART"
            entries_lba, count, esize = struct.unpack_from("<QII", hdr, 72)
            f.seek(entries_lba * 512)
            raw = f.read(count * esize)
        self.parts = []
        for i in range(count):
            e = raw[i * esize:(i + 1) * esize]
            if e[:16] != bytes(16):
                first, last = struct.unpack_from("<QQ", e, 32)
                self.parts.append((str(uuid.UUID(bytes_le=e[:16])).upper(), first * 512, (last - first + 1) * 512,
                                   e[56:].decode("utf-16le").rstrip("\0")))

    def read(self, off, n):
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(n)

    def part(self, name):
        return next(p for p in self.parts if p[3] == name)

    def models(self):
        """The model table as the loader reads it, from the start of the model partition."""
        off = self.part("LLM_ASM_GGUF")[1]
        sb = self.read(off, 4096)
        assert sb[:8] == b"ASMLGGUF" and sb[64:72] == b"ASMLMENU"
        out = []
        for i in range(struct.unpack_from("<I", sb, 72)[0]):
            g_sz, g_off, p_sz, p_off, name = struct.unpack_from("<QQQQ96s", sb, 128 + i * 128)
            out.append((name.split(b"\0")[0].decode(), self.read(g_off, g_sz), self.read(p_off, p_sz) if p_sz else None))
        assert struct.unpack_from("<QQQQ", sb, 8) == struct.unpack_from("<QQQQ", sb, 128)
        return out

    def vol(self, name):
        return f"{self.path}@@{self.part(name)[1]}"

    def fsck(self, name):
        _, off, size, _ = self.part(name)
        tmp = WORK / "vol.img"
        tmp.write_bytes(self.read(off, size))
        return sh("fsck.fat", "-n", tmp, check=False)


class PackUsb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True)
        cls.gguf = WORK / "model.gguf"
        cls.gguf.write_bytes(b"GGUF" + os.urandom(70001))
        cls.big = WORK / "big.gguf"                             # an image far longer than its data partition
        with open(cls.big, "wb") as f:
            f.write(b"GGUF")
            f.truncate(700 * MIB)
        cls.gguf2 = WORK / "second.gguf"
        cls.gguf2.write_bytes(b"GGUF" + os.urandom(5000))
        cls.ple = WORK / "ple.gguf"
        cls.ple.write_bytes(b"GGUF" + os.urandom(12345))
        cls.efi = WORK / "BOOTX64.EFI"
        cls.efi.write_bytes(b"MZ" + os.urandom(300000))
        cls.gsp = WORK / "GSP.DAT"
        cls.gsp.write_bytes(os.urandom(100000))

    def pack(self, *opts, name="out.img", check=True):
        out = WORK / name
        out.unlink(missing_ok=True)
        rc, text = sh("bash", "qwen35/pack_usb.sh", self.gguf, out, self.efi, self.gsp, "", *opts, check=check)
        return (Image(out) if out.exists() else None), rc, text.decode()

    def common(self, img):
        rc, out = sh("sgdisk", "-v", img.path, check=False)
        self.assertIn(b"No problems found", out, out.decode())
        self.assertEqual(img.parts[0], (ESP_TYPE, MIB, 100 * MIB, "LLM_ASM_ESP"))
        self.assertEqual(sh("mcopy", "-i", img.vol("LLM_ASM_ESP"), "::/EFI/BOOT/BOOTX64.EFI", "-")[1], self.efi.read_bytes())
        self.assertEqual(sh("mcopy", "-i", img.vol("LLM_ASM_ESP"), "::/GSP.DAT", "-")[1], self.gsp.read_bytes())
        self.assertEqual(img.fsck("LLM_ASM_ESP")[0], 0)
        typ, off, size, _ = img.part("LLM_ASM_GGUF")
        self.assertEqual(typ, LINUX_TYPE)
        self.assertEqual(img.parts[-1][3], "LLM_ASM_GGUF")                  # the last one, to the end of the disk
        self.assertEqual(off + size, img.size - 34 * 512 + 512)
        for a, b in zip(img.parts, img.parts[1:]):                          # in order, none over another
            self.assertLessEqual(a[1] + a[2], b[1])

    def assert_fat_clusters(self, img, expect_bits):
        b = img.read(img.part("LLM_ASM_DATA")[1], 512)
        spc = b[13]
        rsvd = struct.unpack_from("<H", b, 14)[0]
        fats = b[16]
        rents = struct.unpack_from("<H", b, 17)[0]
        tot = struct.unpack_from("<H", b, 19)[0] or struct.unpack_from("<I", b, 32)[0]
        spf = struct.unpack_from("<H", b, 22)[0] or struct.unpack_from("<I", b, 36)[0]
        data = rsvd + fats * spf + ((rents * 32 + 511) // 512)
        clus = (tot - data) // spc
        if expect_bits == 32:
            self.assertGreaterEqual(clus, 65525, f"FAT32 requires >=65525 clusters, got {clus} (spc={spc})")
        else:
            self.assertTrue(4085 <= clus < 65525, f"FAT16 requires 4085..65524 clusters, got {clus} (spc={spc})")

    def test_default_omits_data_partition_matching_existing_layout(self):
        img, _, text = self.pack()
        self.common(img)
        self.assertEqual([p[3] for p in img.parts], ["LLM_ASM_ESP", "LLM_ASM_GGUF"])
        self.assertEqual(img.part("LLM_ASM_GGUF")[1], 104 * MIB)            # where a loader without the table lookup reads
        self.assertEqual(img.read(104 * MIB, 8), b"ASMLGGUF")
        self.assertEqual(img.models(), [("model", self.gguf.read_bytes(), None)])
        self.assertEqual(img.size, 106 * MIB)
        self.assertIn("no data partition", text)

    def test_256_mib_data_partition(self):
        img, _, text = self.pack("--data-mib", "256")
        self.common(img)
        self.assertEqual([p[3] for p in img.parts], ["LLM_ASM_ESP", "LLM_ASM_DATA", "LLM_ASM_GGUF"])
        self.assertEqual(img.part("LLM_ASM_DATA"), (DATA_TYPE, 104 * MIB, 256 * MIB, "LLM_ASM_DATA"))
        self.assertEqual(img.part("LLM_ASM_GGUF")[1], 360 * MIB)
        self.assertEqual(img.models(), [("model", self.gguf.read_bytes(), None)])
        rc, out = img.fsck("LLM_ASM_DATA")
        self.assertEqual(rc, 0, out.decode())
        self.assertIn(b"FAT (32 bit)", sh("file", "-s", WORK / "vol.img")[1])
        self.assert_fat_clusters(img, 32)
        self.assertEqual(sh("mdir", "-b", "-i", img.vol("LLM_ASM_DATA"), "::/")[1].strip(), b"")      # empty
        self.assertEqual(img.size, 362 * MIB)                               # 360 + the models (under 1 MiB) + 1 for the backup table
        self.assertIn("256 MiB", text)

    def test_explicit_zero_data_partition_is_the_layout_of_before(self):
        img, _, _ = self.pack("--data-mib", "0")
        self.common(img)
        self.assertEqual([p[3] for p in img.parts], ["LLM_ASM_ESP", "LLM_ASM_GGUF"])
        self.assertEqual(img.part("LLM_ASM_GGUF")[1], 104 * MIB)
        self.assertEqual(img.read(104 * MIB, 8), b"ASMLGGUF")
        self.assertEqual(img.models(), [("model", self.gguf.read_bytes(), None)])
        self.assertEqual(img.size, 106 * MIB)

    def test_other_sizes(self):
        for mib, kind in ((16, b"FAT (16 bit)"), (63, b"FAT (16 bit)"), (64, b"FAT (32 bit)"), (1024, b"FAT (32 bit)")):
            with self.subTest(mib=mib):
                img, _, _ = self.pack("--data-mib", str(mib))
                self.common(img)
                self.assertEqual(img.part("LLM_ASM_DATA"), (DATA_TYPE, 104 * MIB, mib * MIB, "LLM_ASM_DATA"))
                self.assertEqual(img.part("LLM_ASM_GGUF")[1], (104 + mib) * MIB)
                self.assertEqual(img.models(), [("model", self.gguf.read_bytes(), None)])
                rc, out = img.fsck("LLM_ASM_DATA")
                self.assertEqual(rc, 0, out.decode())
                self.assertIn(kind, sh("file", "-s", WORK / "vol.img")[1])
                self.assert_fat_clusters(img, 32 if mib >= 64 else 16)
                (WORK / "a.c").write_bytes(b"int a;")                       # and it takes a file
                sh("mmd", "-i", img.vol("LLM_ASM_DATA"), "::/LLMASM")
                sh("mcopy", "-i", img.vol("LLM_ASM_DATA"), WORK / "a.c", "::/LLMASM/A.C")
                self.assertEqual(img.fsck("LLM_ASM_DATA")[0], 0)
                self.assertEqual(img.models(), [("model", self.gguf.read_bytes(), None)])
                self.assertLess(os.stat(img.path).st_blocks * 512, 140 * MIB)   # the empty space is not stored

    def test_a_small_data_partition_before_large_models(self):
        out = WORK / "big.img"
        out.unlink(missing_ok=True)
        sh("bash", "qwen35/pack_usb.sh", self.big, out, self.efi, self.gsp, "", "--data-mib", "16")
        img = Image(out)
        self.common(img)
        rc, text = img.fsck("LLM_ASM_DATA")
        self.assertEqual(rc, 0, text.decode())
        self.assertIn(b"FAT (16 bit)", sh("file", "-s", WORK / "vol.img")[1])
        self.assert_fat_clusters(img, 16)
        self.assertEqual(img.read(img.part("LLM_ASM_GGUF")[1] + 4096, 4), b"GGUF")
        out.unlink()
        # A 256 MiB FAT32 data partition before a multi-GiB model must still have >= 65525 clusters.
        sh("bash", "qwen35/pack_usb.sh", self.big, out, self.efi, self.gsp, "", "--data-mib", "256")
        img = Image(out)
        self.common(img)
        rc, text = img.fsck("LLM_ASM_DATA")
        self.assertEqual(rc, 0, text.decode())
        self.assert_fat_clusters(img, 32)
        out.unlink()

    def test_several_models_after_the_data_partition(self):
        img, _, _ = self.pack("--data-mib", "32", "--name", "First one", "--add", self.gguf2, self.ple, "Second", "--add", self.gguf2, "", "Third")
        self.common(img)
        self.assertEqual(img.models(), [("First one", self.gguf.read_bytes(), None),
                                        ("Second", self.gguf2.read_bytes(), self.ple.read_bytes()),
                                        ("Third", self.gguf2.read_bytes(), None)])
        self.assertEqual(img.part("LLM_ASM_GGUF")[1], 136 * MIB)

    def test_the_flasher_knows_the_size_before_it_builds(self):
        # buildusb-writeusb.sh checks that the image fits the drive before the long build, with its own sum.
        script = (BM.parent.parent / "buildusb-writeusb.sh").read_text()
        start = script.index("DATA_MIB=0\npacked_image_bytes() {")
        func = script[start:script.index("\n}\n", start) + 3]
        for mib, opts, payload in ((0, (), [self.gguf]), (256, ("--data-mib", "256"), [self.gguf]),
                                   (48, ("--data-mib", "48", "--add", self.gguf2, self.ple, "Second"), [self.gguf, self.gguf2, self.ple])):
            with self.subTest(mib=mib):
                img, _, _ = self.pack(*opts)
                sizes = " ".join(str(p.stat().st_size) for p in payload)
                rc, out = sh("bash", "-c", f"{func}\nDATA_MIB={mib}\npacked_image_bytes {sizes}")
                self.assertEqual(int(out), img.size)
        self.assertIn('--data-mib "$DATA_MIB"', script)        # and builds with the same number

    def test_sizes_it_refuses(self):
        for bad in ("15", "1", "-5", "abc", "", "16.5", "2097049", "2097100"):   # under 16 MiB; no number; ends past 2 TiB (2^32 sectors)
            with self.subTest(size=bad):
                img, rc, text = self.pack("--data-mib", bad, check=False)
                self.assertNotEqual(rc, 0)
                self.assertIsNone(img)
                self.assertIn("data-mib", text)
        img, rc, _ = self.pack("--data-mib", check=False)
        self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
