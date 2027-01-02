"""drivers/usb_storage/fat.inc against volumes that mkfs.fat made.

The driver runs in this process (build/libfat_test.so) over a disk held in
memory. fsck.fat and mtools judge what it wrote; it reads what they wrote.
The partition sits between two guard areas, and every test ends by checking
that no transfer left the partition and that the guards are unchanged.

    python3 tests/test_fat.py build/libfat_test.so
"""
import ctypes
import os
from pathlib import Path
import random
import re
import signal
import struct
import subprocess
import sys
import unittest

LIB = ctypes.CDLL(str(Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/libfat_test.so").resolve()))
WORK = Path("build/fat_test")
WORK.mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ, MTOOLS_SKIP_CHECK="1")

(OK, E_IO, E_NOFS, E_CORRUPT, E_NOTFOUND, E_FULL, E_NAME, E_BIG, E_TYPE, E_DIRFULL, E_WP,
 E_NOTMOUNTED) = range(12)
S_BUDGET, S_RFAIL, S_WFAIL, S_VIOL, S_READS, S_WBLOCKS, S_FLUSHES, S_WP, S_WCALLS, S_WLAND, S_FFAIL, S_FFAIL_AT, S_LOG_PTR, S_LOG_CAP, S_LOG_LEN = range(2, 17)
LEAD, TAIL = 2048, 64                   # blocks in front of and behind the partition

LIB.t_setup.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
LIB.t_get.argtypes = [ctypes.c_uint64]
LIB.t_get.restype = ctypes.c_int64
LIB.t_set.argtypes = [ctypes.c_uint64, ctypes.c_int64]
LIB.t_stamp.argtypes = [ctypes.c_uint32]
LIB.t_cd.argtypes = [ctypes.c_char_p, ctypes.c_int]
LIB.t_write.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
LIB.t_read.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
LIB.t_delete.argtypes = [ctypes.c_char_p]
LIB.t_list.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
LIB.t_rd.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
LIB.t_wr.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
LIB.t_text.argtypes = [ctypes.c_int]
LIB.t_text.restype = ctypes.c_char_p


def blob(n, seed=0):
    return random.Random(n * 7919 + seed).randbytes(n)


def run(*cmd, check=True, **kw):
    return subprocess.run(cmd, env=ENV, check=check, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, **kw)


_made = {}


def mkfs(mib, *opts):
    """A new, empty volume: the bytes."""
    key = (mib, opts)
    if key not in _made:
        path = WORK / "mkfs.img"
        path.unlink(missing_ok=True)
        with open(path, "wb") as f:
            f.truncate(mib << 20)
        run("mkfs.fat", *opts, str(path))
        _made[key] = path.read_bytes()
    return _made[key]


def F16():
    return mkfs(8, "-F", "16", "-s", "1")           # 16223 clusters of one sector


def F16C4():
    return mkfs(16, "-F", "16", "-s", "4")


def F32():
    return mkfs(34, "-F", "32", "-s", "1")          # the smallest FAT32 there is


def F32C8():
    return mkfs(264, "-F", "32", "-s", "8")


def ESP():
    return mkfs(100, "-F", "32", "-n", "QWEN35EFI")  # as qwen35/pack_usb.sh makes it


class Geo:
    """The layout of a volume, worked out here (not by the driver)."""

    def __init__(self, vol):
        b = vol
        self.spc = b[13]
        self.rsvd = struct.unpack_from("<H", b, 14)[0]
        self.nfats = b[16]
        rootent = struct.unpack_from("<H", b, 17)[0]
        total = struct.unpack_from("<H", b, 19)[0] or struct.unpack_from("<I", b, 32)[0]
        self.fatsz = struct.unpack_from("<H", b, 22)[0] or struct.unpack_from("<I", b, 36)[0]
        self.root_sec = self.rsvd + self.nfats * self.fatsz
        self.root_secs = (rootent * 32 + 511) // 512
        self.data = self.root_sec + self.root_secs
        self.clusters = (total - self.data) // self.spc
        self.bits = 16 if self.clusters < 65525 else 32
        self.root_clus = struct.unpack_from("<I", b, 44)[0] if self.bits == 32 else 0

    def clus_off(self, c):
        return (self.data + (c - 2) * self.spc) * 512

    def fat_off(self, c, copy=0):
        return (self.rsvd + copy * self.fatsz) * 512 + c * self.bits // 8

    def get(self, vol, c):
        if self.bits == 16:
            return struct.unpack_from("<H", vol, self.fat_off(c))[0]
        return struct.unpack_from("<I", vol, self.fat_off(c))[0] & 0x0FFFFFFF

    def put(self, vol, c, v):
        for copy in range(self.nfats):
            struct.pack_into("<H" if self.bits == 16 else "<I", vol, self.fat_off(c, copy), v)

    def chain(self, vol, c):
        out = [c]
        while self.get(vol, out[-1]) < (0xFFF8 if self.bits == 16 else 0x0FFFFFF8):
            out.append(self.get(vol, out[-1]))
        return out

    def pieces(self, vol, name11):
        """How many runs of neighbouring clusters the file is made of."""
        chain = self.chain(vol, self.first(vol, name11))
        return 1 + sum(b != a + 1 for a, b in zip(chain, chain[1:]))

    def scatter(self, vol, name11):
        """Move a file's clusters apart and out of order; the volume stays well-formed."""
        old = self.chain(vol, self.first(vol, name11))
        new = [self.clusters - 10 - 3 * i for i in range(len(old))]
        assert all(self.get(vol, c) == 0 for c in new)
        size = self.spc * 512
        for a, b in zip(old, new):
            vol[self.clus_off(b):self.clus_off(b) + size] = vol[self.clus_off(a):self.clus_off(a) + size]
            self.put(vol, a, 0)
        for i, c in enumerate(new):
            self.put(vol, c, new[i + 1] if i + 1 < len(new) else (0xFFFF if self.bits == 16 else 0x0FFFFFFF))
        e = self.entry(vol, name11)
        struct.pack_into("<H", vol, e + 26, new[0] & 0xFFFF)
        struct.pack_into("<H", vol, e + 20, new[0] >> 16 if self.bits == 32 else 0)

    def root_off(self):
        return self.root_sec * 512 if self.bits == 16 else self.clus_off(self.root_clus)

    def entry(self, vol, name11):
        """Offset of a directory entry in the root."""
        if self.bits == 16:
            runs = [(self.root_sec * 512, self.root_secs * 512)]
        else:
            runs = [(self.clus_off(c), self.spc * 512) for c in self.chain(vol, self.root_clus)]
        for off, size in runs:
            for i in range(0, size, 32):
                if vol[off + i:off + i + 11] == name11:
                    return off + i
        raise KeyError(name11)

    def first(self, vol, name11):
        e = self.entry(vol, name11)
        return struct.unpack_from("<H", vol, e + 26)[0] | struct.unpack_from("<H", vol, e + 20)[0] << 16


class Img:
    """A volume as a file, for mtools and fsck.fat."""

    def __init__(self, vol, name="t.img"):
        self.path = WORK / name
        self.path.write_bytes(vol)

    def bytes(self):
        return self.path.read_bytes()

    def put(self, data, dest):
        src = WORK / "put.bin"
        src.write_bytes(data)
        run("mcopy", "-o", "-i", str(self.path), str(src), "::/" + dest)
        return self

    def get(self, name):
        """The file's bytes, or None when there is no such file."""
        p = run("mcopy", "-i", str(self.path), "::/" + name, "-", check=False)
        if p.returncode:
            return None
        return p.stdout

    def mdir(self, where=""):
        return run("mdir", "-i", str(self.path), "::/" + where).stdout.decode()

    def names(self, where=""):
        p = run("mdir", "-b", "-i", str(self.path), "::/" + where, check=False)
        return sorted(x.rstrip("/").rsplit("/", 1)[1] for x in p.stdout.decode().split() if "/" in x)

    def run(self, tool, *args):
        run(tool, "-i", str(self.path), *args)
        return self

    def fsck(self):
        p = run("fsck.fat", "-n", str(self.path), check=False)
        return p.returncode, p.stdout.decode()

    def free(self):
        """Free clusters, counted by fsck.fat from the FAT."""
        used, total = re.search(r"(\d+)/(\d+) clusters", self.fsck()[1]).groups()
        return int(total) - int(used)


# What fsck.fat says about a volume whose power went while it was being written,
# when nothing is wrong that it cannot put right without losing a file: clusters
# that are marked used and belong to no file, a free count that is behind, and
# a second FAT that is one sector behind the first.
HARMLESS = [
    r"^fsck\.fat \d.*$",
    r"^FATs differ but appear to be intact\.$",
    r"^  Using first FAT\.$",
    r"^Reclaimed \d+ unused clusters? \(\d+ bytes\)\.$",
    r"^Free cluster summary wrong \(\d+ vs\. really \d+\)$",
    r"^  Auto-correcting\.$",
    r"^Leaving filesystem unchanged\.$",
    r"^.*: \d+ files, \d+/\d+ clusters$",
    r"^$",
]


# Left when the power goes while a file whose long name spans two directory sectors is deleted.
ORPHANS = [r'^Orphaned long file name part ".*"$', r"^  Auto-deleting\.$"]


def damage(fsck_out, also_harmless=()):
    return [line for line in fsck_out.splitlines()
            if not any(re.match(p, line) for p in HARMLESS + list(also_harmless))]


class Disk:
    """The driver over a volume in memory, inside a disk with guard areas."""

    def __init__(self, vol, mount=True):
        self.blocks = len(vol) // 512
        self.lead, self.tail = os.urandom(LEAD * 512), os.urandom(TAIL * 512)
        self.mem = bytearray(self.lead) + bytearray(vol) + bytearray(self.tail)
        self.c = (ctypes.c_ubyte * len(self.mem)).from_buffer(self.mem)
        LIB.t_setup(self.c, len(self.mem) // 512, LEAD, self.blocks)
        if mount:
            rc = LIB.t_mount()
            assert rc == OK, rc

    def vol(self):
        return bytes(self.mem[LEAD * 512:(LEAD + self.blocks) * 512])

    def img(self, name="t.img"):
        return Img(self.vol(), name)

    def kept_inside(self):
        return (LIB.t_get(S_VIOL) == 0 and bytes(self.mem[:LEAD * 512]) == self.lead
                and bytes(self.mem[-TAIL * 512:]) == self.tail)

    mount = staticmethod(LIB.t_mount)

    def cd(self, name, create=False):
        return LIB.t_cd(name.encode() if name is not None else None, int(create))

    def write(self, name, data):
        return LIB.t_write(name.encode(), bytes(data), len(data))

    def read(self, name, cap=1 << 20):
        buf = ctypes.create_string_buffer(cap + 64)
        ctypes.memset(buf, 0xEE, cap + 64)
        size = ctypes.c_uint32(0xDEAD)
        rc = LIB.t_read(name.encode(), buf, cap, ctypes.byref(size))
        assert buf.raw[cap:] == b"\xEE" * 64, "read wrote past the buffer"
        return rc, (buf.raw[:size.value] if rc == OK else size.value)

    def delete(self, name):
        return LIB.t_delete(name.encode())

    def ls(self, cap=4096, skip=0):
        buf = ctypes.create_string_buffer(cap * 16 + 16)
        ctypes.memset(buf, 0xEE, cap * 16 + 16)
        n = ctypes.c_uint32()
        rc = LIB.t_list(buf, cap, ctypes.byref(n), skip)
        assert buf.raw[cap * 16:] == b"\xEE" * 16, "list wrote past the buffer"
        out = {}
        for i in range(n.value):
            rec = buf.raw[i * 16:i * 16 + 16]
            out[rec[:12].split(b"\0")[0].decode("latin-1")] = struct.unpack_from("<I", rec, 12)[0]
        return rc, out


class Case(unittest.TestCase):
    _disk = None

    def disk(self, vol, mount=True):
        """A new disk. The one before it is checked and let go (they are large)."""
        self.inside()
        Case._disk = None
        Case._disk = Disk(vol, mount)
        return Case._disk

    def inside(self):
        if Case._disk is not None:
            self.assertTrue(Case._disk.kept_inside(), "a transfer left the partition")

    def tearDown(self):
        self.inside()
        Case._disk = None

    def clean(self, d_or_img):
        img = d_or_img.img() if isinstance(d_or_img, Disk) else d_or_img
        rc, out = img.fsck()
        self.assertEqual(rc, 0, out)
        return img


SIZES = [0, 1, 511, 512, 513, 2047, 2048, 2049, 4096, 16384, 100000]
VOLUMES = {"FAT16 1-sector clusters": F16, "FAT16 4-sector clusters": F16C4,
           "FAT32 1-sector clusters": F32, "FAT32 as the USB image has it": ESP}


class ReadsWhatOthersWrote(Case):
    def test_files_of_every_size(self):
        for label, make in VOLUMES.items():
            img = Img(make())
            for n in SIZES:
                img.put(blob(n), f"S{n}.BIN")
            d = self.disk(img.bytes())
            for n in SIZES:
                with self.subTest(volume=label, size=n):
                    self.assertEqual(d.read(f"S{n}.BIN"), (OK, blob(n)))
            self.assertEqual(d.ls(), (OK, {f"S{n}.BIN": n for n in SIZES}))

    def test_fragmented_file(self):
        for label, make in VOLUMES.items():
            img = Img(make()).put(blob(900), "A.BIN").put(blob(30000, 5), "FRAG.BIN").put(blob(900, 1), "Z.BIN")
            vol = bytearray(img.bytes())
            g = Geo(vol)
            g.scatter(vol, b"FRAG    BIN")                      # every cluster apart, last one first
            self.assertEqual(g.pieces(vol, b"FRAG    BIN"), len(g.chain(vol, g.first(vol, b"FRAG    BIN"))))
            self.assertEqual(self.clean(Img(bytes(vol))).get("FRAG.BIN"), blob(30000, 5))
            d = self.disk(bytes(vol))
            with self.subTest(volume=label):
                self.assertEqual(d.read("FRAG.BIN"), (OK, blob(30000, 5)))
                self.assertEqual(d.read("Z.BIN"), (OK, blob(900, 1)))

    def test_in_a_directory_with_long_names_and_a_label(self):
        img = Img(ESP())
        img.run("mmd", "::/APPS")
        img.put(b"long", "APPS/a long file name.text").put(b"short", "APPS/S.C").put(b"root", "R.TXT")
        d = self.disk(img.bytes())
        self.assertEqual(d.read("S.C"), (E_NOTFOUND, 0))        # still in the root
        self.assertEqual(d.ls(), (OK, {"R.TXT": 4}))            # the label and APPS are not files
        self.assertEqual(d.cd("APPS"), OK)
        self.assertEqual(d.read("S.C"), (OK, b"short"))
        self.assertEqual(d.read("ALONGF~1.TEX"), (OK, b"long"))
        self.assertEqual(d.ls(), (OK, {"S.C": 5, "ALONGF~1.TEX": 4}))
        self.assertEqual(d.cd(None), OK)
        self.assertEqual(d.read("R.TXT"), (OK, b"root"))
        self.assertEqual(d.cd("NONE"), E_NOTFOUND)
        self.assertEqual(d.cd("R.TXT"), E_TYPE)
        self.assertEqual(d.read("APPS"), (E_TYPE, 0))

    def test_buffer_too_small(self):
        d = self.disk(Img(F16()).put(blob(1000), "A.BIN").bytes())
        self.assertEqual(d.read("A.BIN", cap=999), (E_BIG, 1000))
        self.assertEqual(d.read("A.BIN", cap=1000), (OK, blob(1000)))

    def test_big_volume_with_8_sector_clusters(self):
        img = Img(F32C8())
        img.put(blob(70000), "IN.BIN")
        d = self.disk(img.bytes())
        self.assertEqual(d.read("IN.BIN"), (OK, blob(70000)))
        self.assertEqual(d.write("OUT.BIN", blob(70001, 1)), OK)
        self.assertEqual(d.write("IN.BIN", blob(5000, 2)), OK)
        out = self.clean(d)
        self.assertEqual((out.get("OUT.BIN"), out.get("IN.BIN")), (blob(70001, 1), blob(5000, 2)))
        vol = bytearray(d.vol())                                # a start cluster so far outside that its
        g = Geo(vol)                                            # sector number wraps round into the volume
        e = g.entry(vol, b"IN      BIN")
        struct.pack_into("<I", vol, e + 28, 300)
        for bad in (0x20000000 + 9, 0x0FFFFFF0):
            struct.pack_into("<H", vol, e + 26, bad & 0xFFFF)
            struct.pack_into("<H", vol, e + 20, bad >> 16)
            d = self.disk(bytes(vol))
            self.assertEqual(d.read("IN.BIN"), (E_CORRUPT, 0), hex(bad))
            self.assertEqual(d.cd("IN.BIN"), E_TYPE)


class OthersReadWhatItWrote(Case):
    def test_files_of_every_size(self):
        for label, make in VOLUMES.items():
            d = self.disk(make())
            for n in SIZES:
                self.assertEqual(d.write(f"S{n}.BIN", blob(n, 1)), OK, (label, n))
            img = self.clean(d)
            for n in SIZES:
                with self.subTest(volume=label, size=n):
                    self.assertEqual(img.get(f"S{n}.BIN"), blob(n, 1))
            self.assertEqual(img.names(), sorted(f"S{n}.BIN" for n in SIZES))
            again = self.disk(img.bytes())                      # and after a new mount
            self.assertEqual(again.read("S100000.BIN"), (OK, blob(100000, 1)))
            vol = d.vol()                                       # after the last byte: zeros, not
            g = Geo(vol)                                        # whatever was in memory
            for n in (1, 511, 513, 100000):
                at = g.clus_off(g.chain(vol, g.first(vol, f"S{n:<7}BIN".encode()))[-1]) + n % (g.spc * 512)
                self.assertEqual(vol[at:at + 512 - n % 512], bytes(512 - n % 512), (label, n))

    def test_into_fragmented_free_space(self):
        for label, make in VOLUMES.items():
            img = Img(make())
            for i in range(40):
                img.put(blob(700, i), f"P{i}.BIN")
            cluster = Geo(img.bytes()).spc * 512
            img.put(bytes(img.free() * cluster), "FILL.BIN")    # nothing is free,
            img.run("mdel", *[f"::/P{i}.BIN" for i in range(0, 40, 2)])   # then 20 holes are
            room = img.free() * cluster
            new = blob(room - 100, 9)
            d = self.disk(img.bytes())
            self.assertEqual(d.write("FRAG.BIN", new), OK)      # all of them are needed
            out = self.clean(d)
            with self.subTest(volume=label):
                self.assertEqual(Geo(d.vol()).pieces(d.vol(), b"FRAG    BIN"), 20)
                self.assertEqual(out.get("FRAG.BIN"), new)
                self.assertEqual(out.free(), 0)
                for i in range(1, 40, 2):
                    self.assertEqual(out.get(f"P{i}.BIN"), blob(700, i))

    def test_replace_keeps_one_file_and_gives_the_space_back(self):
        for label, make in VOLUMES.items():
            img = Img(make()).put(blob(900), "KEEP.BIN").put(blob(20000), "A.BIN")
            free = img.free()
            d = self.disk(img.bytes())
            for n in (50000, 0, 3, 20000):
                self.assertEqual(d.write("A.BIN", blob(n, n)), OK)
                out = self.clean(d)
                with self.subTest(volume=label, size=n):
                    self.assertEqual(out.get("A.BIN"), blob(n, n))
                    self.assertEqual(out.names(), ["A.BIN", "KEEP.BIN"])
                    self.assertEqual(out.get("KEEP.BIN"), blob(900))
            self.assertEqual(out.free(), free)                  # same size as at the start

    def test_delete(self):
        for label, make in VOLUMES.items():
            img = Img(make())
            free = img.free()
            img.put(blob(900), "KEEP.BIN").put(blob(20000), "A.BIN").put(b"", "EMPTY.BIN")
            img.put(blob(3000), "a file with a long name.text")
            d = self.disk(img.bytes())
            for name in ("A.BIN", "EMPTY.BIN", "AFILEW~1.TEX"):
                self.assertEqual(d.delete(name), OK)
                self.assertEqual(d.delete(name), E_NOTFOUND)
            out = self.clean(d)                                 # no long-name entries left behind
            with self.subTest(volume=label):
                self.assertEqual(out.names(), ["KEEP.BIN"])
                self.assertEqual(out.get("KEEP.BIN"), blob(900))
                self.assertEqual(d.delete("KEEP.BIN"), OK)
                self.assertEqual(self.clean(d).free(), free)

    def test_delete_writes_the_directory_sector_once(self):
        img = Img(F16())
        for i in range(18):
            img.put(b"x", f"F{i}.BIN")
        counts = []
        for name in ("F17.BIN", "F16.BIN", "F3.BIN"):           # F16 is the first entry of the second sector
            d = self.disk(img.bytes())
            self.assertEqual(d.delete(name), OK)
            counts.append(LIB.t_get(S_WCALLS))
            self.clean(d)
        self.assertEqual(counts, [counts[0]] * 3)

    def test_long_name_entries_in_an_earlier_sector_go_too(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):    # FAT32: an earlier cluster, too
            img = Img(make())
            for i in range(13):
                img.put(b"x", f"F{i}.BIN")
            img.put(b"long", "x" * 100 + ".txt")                # 8 long-name entries: slots 13..20,
            vol = img.bytes()                                   # the short one is slot 21
            g = Geo(vol)
            short = g.entry(vol, b"XXXXXX~1TXT")
            if label == "FAT32":
                first, second = g.chain(vol, g.root_clus)
                self.assertEqual(short, g.clus_off(second) + 5 * 32)
            else:
                first = second = None
                self.assertEqual(short, g.root_off() + 21 * 32)
            d = self.disk(vol)
            self.assertEqual(d.delete("XXXXXX~1.TXT"), OK)
            with self.subTest(volume=label):
                out = self.clean(d)
                self.assertEqual(len(out.names()), 13)
                after = d.vol()
                a = g.root_off() + 13 * 32
                marks = [after[a + i] for i in range(0, 3 * 32, 32)]
                b = g.clus_off(second) if second else g.root_off() + 512
                marks += [after[b + i] for i in range(0, 6 * 32, 32)]
                self.assertEqual(marks, [0xE5] * 9)

    def test_names_that_differ_only_in_the_extension(self):
        d = self.disk(F16())
        for name in ("SAME.A", "SAME.B", "SAME", "SAME.AB"):
            self.assertEqual(d.write(name, name.encode()), OK)
        for name in ("SAME.A", "SAME.B", "SAME", "SAME.AB"):
            self.assertEqual(d.read(name), (OK, name.encode()))
        self.assertEqual(d.delete("SAME.A"), OK)
        self.assertEqual(d.write("SAME.B", b"new"), OK)
        self.assertEqual(d.ls(), (OK, {"SAME.B": 3, "SAME": 4, "SAME.AB": 7}))   # the deleted one is not listed
        out = self.clean(d)
        self.assertEqual([out.get(n) for n in ("SAME.A", "SAME.B", "SAME", "SAME.AB")], [None, b"new", b"SAME", b"SAME.AB"])

    def test_will_not_touch_directories_read_only_files_or_the_label(self):
        img = Img(ESP()).put(b"ro", "RO.TXT")
        img.run("mmd", "::/SUB").run("mattrib", "+r", "::/RO.TXT")
        d = self.disk(img.bytes())
        before = d.vol()
        for name in ("SUB", "RO.TXT"):
            self.assertEqual(d.write(name, b"new"), E_TYPE)
            self.assertEqual(d.delete(name), E_TYPE)
        self.assertEqual(d.write("QWEN35EF.I", b"x"), OK)       # the label is no file of that name
        self.assertEqual(d.delete("QWEN35EF.I"), OK)
        self.assertEqual(d.read("RO.TXT"), (OK, b"ro"))
        self.assertEqual(Geo(before).entry(d.vol(), b"QWEN35EFI  "), Geo(before).entry(before, b"QWEN35EFI  "))
        self.clean(d)

    def test_date_and_time(self):
        d = self.disk(F16())
        LIB.t_stamp((2031 - 1980) << 25 | 7 << 21 | 4 << 16 | 13 << 11 | 37 << 5)
        self.assertEqual(d.write("NEW.TXT", b"x"), OK)
        self.assertRegex(d.img().mdir(), r"NEW +TXT +1 2031-07-04 +13:37")
        LIB.t_stamp(0)                                          # no clock: a fixed, valid date
        self.assertEqual(d.write("OLD.TXT", b"x"), OK)
        self.assertRegex(d.img().mdir(), r"OLD +TXT +1 2026-01-01 +0:00")

    def test_names(self):
        d = self.disk(F16())
        for good, on_disk in (("a.c", "A.C"), ("ABCDEFGH.XYZ", "ABCDEFGH.XYZ"), ("NOEXT", "NOEXT"),
                              ("m_1-2~3.w", "M_1-2~3.W")):
            self.assertEqual(d.write(good, b"1"), OK, good)
            self.assertIn(on_disk, d.img().names())
            self.assertEqual(d.read(on_disk), (OK, b"1"))
        for bad in ("", ".", ".C", "A.", "ABCDEFGHI", "A.BCDE", "A.B.C", "A B", "A/B", "A\\B", "A*", "A?",
                    "\u00e9", "A:B", 'A"', "A+B", "A,B", "A;B", "A=B", "A[B", "A]B", "A|B", "A<B", "A>B",
                    "\x05A", "A\x7f", "A@B", "A`B", "A^B", "A{B", "A}B", "A!B", "A#B", "A$B", "A%B", "A&B", "A'B",
                    "A(B", "A)B"):
            before = d.vol()
            self.assertEqual(d.write(bad, b"1"), E_NAME, repr(bad))
            self.assertEqual(d.read(bad), (E_NAME, 0), repr(bad))
            self.assertEqual(d.delete(bad), E_NAME, repr(bad))
            self.assertEqual(d.cd(bad, True) if bad else E_NAME, E_NAME, repr(bad))
            self.assertEqual(d.vol(), before)
        self.clean(d)

    def test_what_a_refused_write_wanted_is_not_written_later(self):
        for make in (F16, F32):
            d = self.disk(Img(make()).put(b"old", "A.TXT").bytes())
            LIB.t_set(S_WP, 1)
            self.assertEqual(d.write("W.TXT", blob(3000)), E_WP)
            self.assertEqual(d.write("A.TXT", blob(3000)), E_WP)
            LIB.t_set(S_WP, 0)
            self.assertEqual(d.write("B.TXT", b"next"), OK)     # its FAT entries are in the same sector
            out = self.clean(d)                                 # no cluster is taken for nothing
            self.assertEqual(out.names(), ["A.TXT", "B.TXT"])
            self.assertEqual(out.get("A.TXT"), b"old")

    def test_a_flush_that_fails_is_an_error(self):
        # The drive took the blocks and then could not say they are safe: the call must not say so either,
        # and pre-publish barriers stop new/replaced entries from becoming visible when flush fails.
        d = self.disk(Img(F16()).put(b"old", "A.TXT").put(b"gone", "B.TXT").bytes())
        LIB.t_set(S_FFAIL, 1)
        self.assertEqual(d.write("A.TXT", b"new"), E_IO)
        self.assertEqual(d.write("N.TXT", b"new"), E_IO)
        self.assertEqual(d.delete("B.TXT"), E_IO)
        self.assertEqual(d.cd("D", True), E_IO)
        # Failed fat_cd(create=True) must leave the current directory at root (without calling cd(None)).
        self.assertEqual(d.read("A.TXT"), (OK, b"old"))
        LIB.t_set(S_WP, 1)                                      # the first error is the one reported
        self.assertEqual(d.write("W.TXT", b"x"), E_WP)
        LIB.t_set(S_WP, 0)
        LIB.t_set(S_FFAIL, 0)
        self.assertEqual(d.write("A.TXT", b"newer"), OK)
        self.assertEqual(d.cd("D", True), OK)
        self.assertEqual(d.cd(None), OK)
        self.assertEqual(d.write("N.TXT", b"new"), OK)
        # Also verify failing specifically on fat_cd's final fat_end flush still leaves root selected.
        flushes_before = LIB.t_get(S_FLUSHES)
        self.assertEqual(d.cd("D2", True), OK)
        flushes_for_mkdir = LIB.t_get(S_FLUSHES) - flushes_before
        self.assertEqual(d.cd(None), OK)
        LIB.t_set(S_FFAIL_AT, flushes_for_mkdir)                # fail the final fat_end flush of mkdir
        self.assertEqual(d.cd("D3", True), E_IO)
        LIB.t_set(S_FFAIL_AT, 0)
        rc, listing = d.ls()                                    # must still be in root, NOT D3!
        self.assertEqual(rc, OK)
        self.assertIn("A.TXT", listing)
        out = d.img()
        self.assertTrue(d.kept_inside())
        self.assertEqual(damage(out.fsck()[1]), [])
        self.assertEqual(out.names(), ["A.TXT", "D", "D2", "D3", "N.TXT"])
        self.assertEqual(out.get("A.TXT"), b"newer")

    def test_reordered_writeback_cache_power_cut(self):
        # Model a volatile write-back disk cache that reorders writes freely between msc_flush barriers:
        # within any unflushed epoch, persisting only the later writes (dropping earlier ones) must still
        # leave every file whole (old or new) and never expose uninitialized or reclaimed clusters.
        REC_SZ = 520
        MAX_RECS = 4096
        log_buf = (ctypes.c_ubyte * (REC_SZ * MAX_RECS))()
        log_addr = ctypes.addressof(log_buf)

        def trace_and_check(start_vol, op_fn, check_fn):
            d = self.disk(start_vol)
            base_disk = bytes(d.mem)
            LIB.t_set(S_LOG_PTR, log_addr)
            LIB.t_set(S_LOG_CAP, MAX_RECS)
            LIB.t_set(S_LOG_LEN, 0)
            rc = op_fn(d)
            nrecs = LIB.t_get(S_LOG_LEN)
            LIB.t_set(S_LOG_PTR, 0)
            self.assertEqual(rc, OK)
            # Split trace into epochs separated by flush barriers (lba == 0xFFFFFFFFFFFFFFFF).
            epochs, cur = [], []
            raw = bytes(log_buf[:nrecs * REC_SZ])
            for i in range(nrecs):
                lba = struct.unpack_from("<Q", raw, i * REC_SZ)[0]
                if lba == 0xFFFFFFFFFFFFFFFF:
                    if cur:
                        epochs.append(cur)
                        cur = []
                else:
                    cur.append((lba, raw[i * REC_SZ + 8:(i + 1) * REC_SZ]))
            self.assertFalse(cur, "operation left unflushed writes after returning OK")
            # For every epoch, apply all prior epochs cleanly, then test reverse-order suffixes of this epoch
            # (worst-case write-back reordering: metadata/later writes land while earlier writes are lost).
            durable = bytearray(base_disk)
            for ep_idx, ep in enumerate(epochs):
                for cut in range(1, len(ep)):
                    cand = bytearray(durable)
                    for lba, blk in ep[cut:]:
                        cand[lba * 512:(lba + 1) * 512] = blk
                    vol = bytes(cand[LEAD * 512:(LEAD + d.blocks) * 512])
                    ctx = f"epoch={ep_idx} suffix_from={cut}/{len(ep)}"
                    self.assertEqual(damage(Img(vol).fsck()[1]), [], ctx)
                    check_fn(vol, ctx)
                for lba, blk in ep:
                    durable[lba * 512:(lba + 1) * 512] = blk

        for label, make in (("FAT16", F16), ("FAT32", F32)):
            # 1. New file: either absent or whole new payload (never visible with zeroed/stale clusters).
            new_data = blob(6000)
            def chk_new(vol, ctx):
                img = Img(vol)
                if "NEW.BIN" in img.names():
                    self.assertEqual(img.get("NEW.BIN"), new_data, f"{label} new {ctx}")
            trace_and_check(Img(make()).put(b"keep", "KEEP.TXT").bytes(),
                            lambda d: d.write("NEW.BIN", new_data), chk_new)

            # 2. Replace file: always either whole old payload or whole new payload (never reclaimed/uninit).
            old_data, rep_data = blob(5000), blob(7000)
            def chk_rep(vol, ctx):
                img = Img(vol)
                self.assertIn("REP.BIN", img.names(), f"{label} replace missing {ctx}")
                got = img.get("REP.BIN")
                self.assertIn(got, (old_data, rep_data), f"{label} replace corrupt {ctx}")
            trace_and_check(Img(make()).put(old_data, "REP.BIN").bytes(),
                            lambda d: d.write("REP.BIN", rep_data), chk_rep)

            # 3. Delete file: either absent or whole old payload (never entry pointing to freed clusters).
            del_data = blob(5000)
            def chk_del(vol, ctx):
                img = Img(vol)
                if "DEL.BIN" in img.names():
                    self.assertEqual(img.get("DEL.BIN"), del_data, f"{label} delete {ctx}")
            trace_and_check(Img(make()).put(del_data, "DEL.BIN").bytes(),
                            lambda d: d.delete("DEL.BIN"), chk_del)

            # 4. mkdir: if D is visible in root, listing D must succeed ('.' and '..' already durable).
            def chk_mkdir(vol, ctx):
                img = Img(vol)
                if "D" in img.names():
                    d2 = self.disk(vol)
                    self.assertEqual(d2.cd("D"), OK, f"{label} mkdir cd {ctx}")
                    self.assertEqual(d2.ls(), (OK, {}), f"{label} mkdir ls {ctx}")
            trace_and_check(make(), lambda d: d.cd("D", True), chk_mkdir)

            # 5. Directory growth (fill 1 cluster of a subdir, then add one more file that grows the subdir):
            #    newly linked subdir cluster must already be zeroed so no garbage entries ever appear.
            seed = Img(make())
            d_seed = self.disk(seed.bytes())
            self.assertEqual(d_seed.cd("SUB", True), OK)
            # Fill entries until the subdir cluster is full (32B entries: '.' + '..' + 14 files = 512B for 1-sec cluster;
            # use 64 files to be sure we cross at least one cluster boundary on F16/F32).
            nfill = 62
            for i in range(nfill):
                self.assertEqual(d_seed.write(f"F{i:03d}.T", b"x"), OK)
            grown_vol = d_seed.vol()
            grow_data = blob(2000)
            def chk_grow(vol, ctx):
                d2 = self.disk(vol)
                self.assertEqual(d2.cd("SUB"), OK, f"{label} grow cd {ctx}")
                rc, ls = d2.ls()
                self.assertEqual(rc, OK, f"{label} grow ls {ctx}")
                if "GROW.BIN" in ls:
                    self.assertEqual(d2.read("GROW.BIN"), (OK, grow_data), f"{label} grow read {ctx}")
            trace_and_check(grown_vol, lambda d: (d.cd("SUB"), d.write("GROW.BIN", grow_data))[1], chk_grow)

    def test_is_on_the_disk_when_the_call_returns(self):
        d = self.disk(F16())
        for op in (lambda: d.write("A.TXT", b"x"), lambda: d.delete("A.TXT"), lambda: d.cd("D", True)):
            flushes = LIB.t_get(S_FLUSHES)
            self.assertEqual(op(), OK)
            self.assertGreater(LIB.t_get(S_FLUSHES), flushes)

    def test_fsinfo_outside_reserved_sectors_is_ignored(self):
        # A crafted/out-of-range BPB_FSInfo (pointing into file data or 0xFFFF) must never let
        # fat_fsinfo_sync overwrite sectors outside BPB_RsvdSecCnt.
        fake_fsinfo = bytearray(512)
        struct.pack_into("<I", fake_fsinfo, 0, 0x41615252)
        struct.pack_into("<I", fake_fsinfo, 484, 0x61417272)
        struct.pack_into("<II", fake_fsinfo, 488, 12345, 6789)
        struct.pack_into("<I", fake_fsinfo, 508, 0xAA550000)
        vol = bytearray(Img(F32()).put(bytes(fake_fsinfo), "PAYLOAD.BIN").bytes())
        # Locate the data sector holding PAYLOAD.BIN (guaranteed >= BPB_RsvdSecCnt).
        pos = vol.find(bytes(fake_fsinfo))
        self.assertGreater(pos, 0)
        self.assertEqual(pos % 512, 0)
        payload_sec = pos // 512
        rsvd = struct.unpack_from("<H", vol, 14)[0]
        self.assertGreaterEqual(payload_sec, rsvd)
        self.assertLess(payload_sec, 0xFFFF)
        for bad_fsinfo in (payload_sec, 0xFFFF, 0):
            v = bytearray(vol)
            struct.pack_into("<H", v, 48, bad_fsinfo)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("OTHER.TXT", b"hello"), OK)
            self.assertEqual(d.read("PAYLOAD.BIN"), (OK, bytes(fake_fsinfo)))


class Directories(Case):
    def test_make_and_use(self):
        for label, make in VOLUMES.items():
            d = self.disk(Img(make()).put(b"root", "A.TXT").bytes())
            self.assertEqual(d.cd("LLMASM"), E_NOTFOUND)
            self.assertEqual(d.cd("LLMASM", True), OK)
            self.assertEqual(d.cd("LLMASM", True), OK)          # there already: just entered
            self.assertEqual(d.ls(), (OK, {}))
            self.assertEqual(d.write("A.TXT", b"inside"), OK)
            out = self.clean(d)
            with self.subTest(volume=label):
                self.assertEqual(out.names(), ["A.TXT", "LLMASM"])
                self.assertEqual((out.get("A.TXT"), out.get("LLMASM/A.TXT")), (b"root", b"inside"))
                self.assertRegex(out.mdir("LLMASM"), r"(?m)^\. +<DIR>.*\n\.\. +<DIR>")
            out.put(b"from mtools", "LLMASM/B.TXT")             # others can write into it too
            again = self.disk(out.bytes())
            self.assertEqual(again.cd("llmasm"), OK)
            self.assertEqual(again.ls(), (OK, {"A.TXT": 6, "B.TXT": 11}))

    def test_grows_and_reuses_slots(self):
        for label, make in VOLUMES.items():
            d = self.disk(make())
            self.assertEqual(d.cd("APPS", True), OK)
            files = {f"F{i}.C": blob(i * 37 % 1500, i) for i in range(150)}
            for name, data in files.items():
                self.assertEqual(d.write(name, data), OK, name)
            for i in range(0, 150, 3):                          # holes, then fill them again
                self.assertEqual(d.delete(f"F{i}.C"), OK)
                del files[f"F{i}.C"]
            used = Geo(d.vol())
            size = self.dir_clusters(d.vol(), used, b"APPS       ")
            for i in range(50):
                files[f"N{i}.C"] = blob(100 + i, i)
                self.assertEqual(d.write(f"N{i}.C", files[f"N{i}.C"]), OK)
            with self.subTest(volume=label):
                self.assertEqual(self.dir_clusters(d.vol(), used, b"APPS       "), size)
                self.assertEqual(d.ls(), (OK, {k: len(v) for k, v in files.items()}))
                out = self.clean(d)
                self.assertEqual(out.names("APPS"), sorted(files))
                for name in ("F1.C", "F149.C", "N0.C", "N49.C"):
                    self.assertEqual(out.get("APPS/" + name), files[name])
                self.assertEqual(d.read("F148.C"), (OK, files["F148.C"]))

    def dir_clusters(self, vol, g, name11):
        c, n = g.first(vol, name11), 1
        while g.get(vol, c) < (0xFFF8 if g.bits == 16 else 0x0FFFFFF8):
            c, n = g.get(vol, c), n + 1
        return n

    def test_new_directory_clusters_are_emptied(self):
        """Free space holds what deleted files left: none of it may show up as entries."""
        junk = (b"JUNK    BIN\x20" + bytes(14) + b"\x00\x30\x00\x00\x00\x10") * 16
        for label, make in (("FAT16 4-sector clusters", F16C4), ("FAT32", F32)):
            img = Img(make()).put(junk * 400, "JUNK.BIN")
            img.run("mdel", "::/JUNK.BIN")
            vol = bytearray(img.bytes())
            if label == "FAT32":
                struct.pack_into("<I", vol, 512 + 492, 2)       # start the search where the junk is
            d = self.disk(bytes(vol))
            self.assertEqual(d.cd("APPS", True), OK)
            with self.subTest(volume=label):
                self.assertEqual(d.ls(), (OK, {}))
                names = [f"F{i}.C" for i in range(70)]
                for name in names:                              # and it grows into more of the same
                    self.assertEqual(d.write(name, b""), OK)
                self.assertEqual(sorted(d.ls()[1]), sorted(names))
                self.assertEqual(self.clean(d).names("APPS"), sorted(names))

    def test_list_stops_at_the_room_given(self):
        img = Img(F16())
        for i in range(5):
            img.put(bytes(i), f"F{i}.BIN")
        d = self.disk(img.bytes())
        self.assertEqual(d.ls(cap=2), (OK, {"F0.BIN": 0, "F1.BIN": 1}))
        self.assertEqual(d.ls(cap=0), (OK, {}))
        self.assertEqual(len(d.ls(cap=5)[1]), 5)
        self.assertEqual(d.ls(cap=2, skip=2), (OK, {"F2.BIN": 2, "F3.BIN": 3}))     # and goes on from there
        self.assertEqual(d.ls(cap=2, skip=4), (OK, {"F4.BIN": 4}))
        self.assertEqual(d.ls(cap=2, skip=5), (OK, {}))
        self.assertEqual(d.ls(cap=2, skip=99), (OK, {}))
        d = self.disk(Img(d.vol()).run("mmd", "::/SUB").run("mdel", "::/F1.BIN").put(b"long", "a long name.bin").bytes())
        self.assertEqual(d.ls(cap=3, skip=1), (OK, {"F2.BIN": 2, "F3.BIN": 3, "F4.BIN": 4}))   # only files count

    def test_fat32_root_grows(self):
        d = self.disk(F32())
        for i in range(40):                                     # 16 entries to the cluster
            self.assertEqual(d.write(f"R{i}.TXT", bytes([i])), OK)
        out = self.clean(d)
        self.assertEqual(len(out.names()), 40)
        self.assertEqual(out.get("R39.TXT"), bytes([39]))

    def test_fat16_root_is_full(self):
        vol = mkfs(8, "-F", "16", "-s", "1", "-r", "32")        # room for 32 entries
        d = self.disk(vol)
        for i in range(32):
            self.assertEqual(d.write(f"R{i}.TXT", blob(600, i)), OK)
        free = d.img().free()
        self.assertEqual(d.write("MORE.TXT", blob(600)), E_DIRFULL)
        self.assertEqual(d.cd("MORE", True), E_DIRFULL)
        out = self.clean(d)
        self.assertEqual(out.free(), free)                      # what it had taken is given back
        self.assertEqual(d.write("R7.TXT", b"replaced"), OK)    # replacing needs no new entry
        self.assertEqual(d.delete("R8.TXT"), OK)
        self.assertEqual(d.write("MORE.TXT", blob(600)), OK)
        out = self.clean(d)
        for i in range(32):                                     # the data area after the root directory
            want = {7: b"replaced", 8: None}.get(i, blob(600, i))   # was not taken for more of it
            self.assertEqual(out.get(f"R{i}.TXT"), want)

    def test_directory_at_its_size_limit(self):
        d = self.disk(F32())
        self.assertEqual(d.cd("BIG", True), OK)
        vol = bytearray(d.vol())                                # make it 65536 entries by hand:
        g = Geo(vol)                                            # 4096 one-sector clusters
        c = g.first(vol, b"BIG        ")
        nxt = 5000
        for i in range(4095):
            g.put(vol, c, nxt)
            c, nxt = nxt, nxt + 1
            vol[g.clus_off(c):g.clus_off(c) + 512] = (b"\xE5" + b"X" * 10 + b"\x20" + bytes(20)) * 16
        g.put(vol, c, 0x0FFFFFFF)
        first = g.clus_off(g.first(vol, b"BIG        "))
        vol[first + 64:first + 512] = (b"\xE5" + b"X" * 10 + b"\x20" + bytes(20)) * 14
        vol[g.clus_off(c) + 480] = ord("L")                     # the very last slot is taken
        d = self.disk(bytes(vol))
        self.assertEqual(d.cd("BIG"), OK)
        self.assertEqual(d.write("A.TXT", b"fits"), OK)         # a deleted slot is reused
        full = bytearray(d.vol())
        cc = g.first(full, b"BIG        ")
        while True:                                             # now no slot is free
            off = g.clus_off(cc)
            for i in range(0, 512, 32):
                if full[off + i] == 0xE5:
                    full[off + i] = ord("U")
            if g.get(full, cc) >= 0x0FFFFFF8:
                break
            cc = g.get(full, cc)
        d = self.disk(bytes(full))
        self.assertEqual(d.cd("BIG"), OK)
        before = d.vol()
        self.assertEqual(d.write("B.TXT", b"no room"), E_DIRFULL)
        self.assertEqual(Geo(before).get(d.vol(), cc), 0x0FFFFFFF)   # and it did not grow
        self.assertEqual(d.read("A.TXT"), (OK, b"fits"))

    def test_garbage_after_the_end_mark_does_not_become_files(self):
        junk = (b"JUNK    BIN\x20" + bytes(14) + b"\x00\x30\x00\x00\x00\x10") * 16
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            for present in (3, 15, 16):                         # the mark mid-sector, last in it, first in the next
                img = Img(make())
                for i in range(present):
                    img.put(b"x", f"F{i}.BIN")
                if label == "FAT32":
                    img.run("mmd", "::/D")                      # FAT32 root: make room for a second cluster
                    img.run("mrd", "::/D")
                vol = bytearray(img.bytes())
                g = Geo(vol)
                end = g.root_off() + present * 32
                if label == "FAT32" and present >= 15:          # the root needs a second cluster to hold junk
                    g.put(vol, g.root_clus, 9000)
                    g.put(vol, 9000, 0x0FFFFFFF)
                    span = [(end, g.root_off() + 512), (g.clus_off(9000), g.clus_off(9000) + 512)]
                    if present == 16:
                        span = [(g.clus_off(9000), g.clus_off(9000) + 512)]
                else:
                    span = [(end, g.root_off() + 1024 if label == "FAT16" else g.root_off() + 512)]
                for a, b in span:
                    vol[a:b] = (junk * 2)[:b - a]
                first = span[0][0]
                vol[first:first + 32] = bytes(32)               # the end mark itself
                d = self.disk(bytes(vol))
                with self.subTest(volume=label, entries=present):
                    self.assertEqual(len(d.ls()[1]), present)
                    self.assertEqual(d.write("NEW.TXT", b"new"), OK)
                    self.assertEqual(sorted(d.ls()[1]), sorted([f"F{i}.BIN" for i in range(present)] + ["NEW.TXT"]))
                    self.assertEqual(d.img().names(), sorted([f"F{i}.BIN" for i in range(present)] + ["NEW.TXT"]))


class WhenItCannot(Case):
    def test_full_disk(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            img = Img(make()).put(blob(5000), "OLD.BIN")
            room = img.free() * 512
            img.put(bytes(room - 20000), "FILL.BIN")            # 20000 bytes are left
            free = img.free()
            d = self.disk(img.bytes())
            with self.subTest(volume=label):
                self.assertEqual(d.write("NEW.BIN", blob(20481)), E_FULL)
                self.assertEqual(d.write("OLD.BIN", blob(20481)), E_FULL)   # a replacement needs room first
                out = self.clean(d)
                self.assertEqual(out.free(), free)
                self.assertEqual(out.names(), ["FILL.BIN", "OLD.BIN"])
                self.assertEqual(out.get("OLD.BIN"), blob(5000))
                self.assertEqual(d.write("NEW.BIN", blob(free * 512, 3)), OK)   # exactly what is left
                self.assertEqual(d.write("ONE.BIN", b"1"), E_FULL)
                self.assertEqual(d.write("ZERO.BIN", b""), OK)              # an empty file takes no cluster
                out = self.clean(d)
                self.assertEqual(out.free(), 0)
                self.assertEqual(out.get("NEW.BIN"), blob(free * 512, 3))
                self.assertEqual(d.cd("DIR", True), E_FULL)
                self.clean(d)

    def test_the_one_free_cluster_is_found_wherever_it_is(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            img = Img(make())
            img.put(bytes(img.free() * 512), "FILL.BIN")
            full = bytearray(img.bytes())
            g = Geo(full)
            whole = g.chain(full, g.first(full, b"FILL    BIN"))
            self.assertEqual(whole[-1], g.clusters + 1)         # the last cluster of the volume
            for free in (whole[0], whole[1], whole[1000], whole[-2], whole[-1]):
                vol = bytearray(full)
                chain = whole
                at = chain.index(free)                          # take that cluster out of the big file
                data = b"".join(bytes(vol[g.clus_off(c):g.clus_off(c) + 512]) for c in chain)
                keep = chain[:at] + chain[at + 1:]
                for a, b in zip(keep, keep[1:] + [0xFFFF if g.bits == 16 else 0x0FFFFFFF]):
                    g.put(vol, a, b)
                g.put(vol, free, 0)
                e = g.entry(vol, b"FILL    BIN")
                struct.pack_into("<H", vol, e + 26, keep[0] & 0xFFFF)
                struct.pack_into("<H", vol, e + 20, keep[0] >> 16)
                struct.pack_into("<I", vol, e + 28, len(keep) * 512)
                if g.bits == 32:
                    struct.pack_into("<I", vol, 512 + 488, 1)
                self.assertEqual(Img(bytes(vol)).fsck()[0], 0)
                for hint in (2, free, free + 1, g.clusters + 1) if g.bits == 32 else (2,):
                    if g.bits == 32:
                        struct.pack_into("<I", vol, 512 + 492, hint)
                    d = self.disk(bytes(vol))
                    with self.subTest(volume=label, free=free, hint=hint):
                        self.assertEqual(d.write("ONE.BIN", b"1"), OK)
                        self.assertEqual(g.first(d.vol(), b"ONE     BIN"), free)
                        self.assertEqual(d.write("TWO.BIN", b"2"), E_FULL)
                        self.assertEqual(self.clean(d).get("ONE.BIN"), b"1")

    def test_write_protected(self):
        d = self.disk(Img(F16()).put(b"old", "A.TXT").bytes())
        before = d.vol()
        LIB.t_set(S_WP, 1)
        self.assertEqual(d.write("A.TXT", b"new"), E_WP)
        self.assertEqual(d.write("B.TXT", b"new"), E_WP)
        self.assertEqual(d.delete("A.TXT"), E_WP)
        self.assertEqual(d.cd("D", True), E_WP)
        self.assertEqual(d.read("A.TXT"), (OK, b"old"))
        self.assertEqual(d.vol(), before)

    def test_not_mounted(self):
        d = self.disk(bytes(1 << 20), mount=False)
        self.assertEqual(d.mount(), E_NOFS)
        self.assertEqual(d.write("A.TXT", b"x"), E_NOTMOUNTED)
        self.assertEqual(d.read("A.TXT"), (E_NOTMOUNTED, 0))
        self.assertEqual(d.delete("A.TXT"), E_NOTMOUNTED)
        self.assertEqual(d.cd("D", True), E_NOTMOUNTED)
        self.assertEqual(d.ls(), (E_NOTMOUNTED, {}))
        self.assertEqual(LIB.t_get(S_WCALLS), 0)
        good = self.disk(F16())                                 # and a failed mount leaves it unmounted
        self.assertEqual(good.write("A.TXT", b"x"), OK)
        LIB.t_set(S_RFAIL, 1)
        self.assertEqual(good.mount(), E_IO)
        self.assertEqual(good.read("A.TXT"), (E_NOTMOUNTED, 0))

    def test_every_error_has_its_own_sentence(self):
        texts = [LIB.t_text(code) for code in range(1, 12)]
        self.assertEqual(len(set(texts)), 11)
        self.assertTrue(all(len(t) > 10 for t in texts))


def bpb(vol, **fields):
    at = {"sig": (510, "<H"), "bytes_per_sec": (11, "<H"), "spc": (13, "B"), "reserved": (14, "<H"),
          "nfats": (16, "B"), "rootent": (17, "<H"), "total16": (19, "<H"), "fatsz16": (22, "<H"),
          "total32": (32, "<I"), "fatsz32": (36, "<I"), "flags": (40, "<H"), "version": (42, "<H"),
          "root_clus": (44, "<I"), "fsinfo": (48, "<H")}
    vol = bytearray(vol)
    for name, value in fields.items():
        struct.pack_into(at[name][1], vol, at[name][0], value)
    return bytes(vol)


class VolumesItMustRefuse(Case):
    def refused(self, vol, why):
        d = self.disk(vol, mount=False)
        self.assertEqual(d.mount(), E_NOFS, why)
        self.assertEqual(d.write("A.TXT", b"x"), E_NOTMOUNTED, why)
        self.assertEqual(d.vol(), vol, why)

    def test_boot_sectors(self):
        f16, f32 = F16(), F32()
        g16, g32 = Geo(f16), Geo(f32)
        self.assertEqual(self.disk(bpb(f16), mount=False).mount(), OK)
        self.assertEqual(self.disk(bpb(f32), mount=False).mount(), OK)
        for vol, why in (
            (bpb(f16, sig=0xAA54), "no boot signature"),
            (bpb(f16, bytes_per_sec=4096), "4 KiB sectors"),
            (bpb(f16, spc=0), "no cluster size"),
            (bpb(f16, spc=3), "cluster size not a power of two"),
            (bpb(f16, reserved=0), "no reserved sector"),
            (bpb(f16, nfats=0), "no FAT"),
            (bpb(f16, nfats=3), "three FATs"),
            (bpb(f16, total16=0, total32=0), "no size"),
            (bpb(f16, total16=0, total32=len(f16) // 512 + 1), "one sector longer than its partition"),
            (bpb(f32, total32=len(f32) // 512 + 1), "FAT32 one sector longer than its partition"),
            (bpb(f16, fatsz16=0), "no FAT size"),
            (bpb(f16, fatsz16=g16.fatsz - 1), "FAT16 too short for its clusters"),
            (bpb(f32, fatsz32=g32.fatsz - 2), "FAT32 too short for its clusters"),
            (bpb(f32, fatsz32=0x7FFFFFFF), "FAT longer than the volume"),
            (bpb(f16, rootent=0), "FAT16 without a root directory"),
            (bpb(f32, rootent=16), "FAT32 with a fixed root directory"),
            (bpb(f32, flags=0x80), "FAT32 with one active FAT"),
            (bpb(f32, version=1), "FAT32 of a later version"),
            (bpb(f32, root_clus=1), "root directory before the first cluster"),
            (bpb(f32, root_clus=g32.clusters + 2), "root directory after the last cluster"),
            (mkfs(2, "-F", "12"), "FAT12"),
            (bytes(512), "one empty sector"),
        ):
            with self.subTest(why=why):
                self.refused(vol, why)
        def sized(vol, g, clusters):
            total = g.data + clusters * g.spc
            return bpb(vol, total16=total if total < 65536 else 0, total32=total if total >= 65536 else 0)
        self.refused(sized(f16, g16, 4084), "4084 clusters: FAT12")
        self.assertEqual(self.disk(sized(f16, g16, 4085), mount=False).mount(), OK)
        self.refused(sized(f32, g32, 65524), "65524 clusters: FAT16, with a FAT32 boot sector")
        d = self.disk(sized(f32, g32, 65525), mount=False)      # the fewest FAT32 can have
        self.assertEqual(d.mount(), OK)
        self.assertEqual(d.write("A.BIN", blob(3000)), OK)
        self.assertEqual(d.img().get("A.BIN"), blob(3000))
        for none in (0, 0xFFFF):                                # FAT32 without FSInfo
            d = self.disk(bpb(f32, fsinfo=none), mount=False)
            self.assertEqual(d.mount(), OK)
            self.assertEqual(d.write("A.BIN", blob(3000)), OK)
            self.assertEqual(d.img().get("A.BIN"), blob(3000))
            self.assertEqual(d.vol()[512:1024], f32[512:1024])
        last = bpb(f32, root_clus=g32.clusters + 1)             # the last cluster there is: fine
        self.assertEqual(self.disk(last, mount=False).mount(), OK)

    def test_no_sector_outside_the_volume_passes(self):
        """The driver's one way to the disk, asked directly for what its callers never ask."""
        f16 = F16()
        total = len(f16) // 512
        vol = f16 + os.urandom(64 * 512)                        # 64 sectors of partition after the volume
        d = self.disk(vol)
        buf = ctypes.create_string_buffer(2 * 512)
        self.assertEqual(LIB.t_rd(total - 1, 1, buf), OK)
        self.assertEqual(buf.raw[:512], vol[(total - 1) * 512:total * 512])
        self.assertEqual(LIB.t_rd(total - 2, 2, buf), OK)
        reads = LIB.t_get(S_READS)
        for sector, count in ((total, 1), (total - 1, 2), (total + 63, 1), (0xFFFFFFFF, 1), (0xFFFFFFFF, 2),
                              (1, 0xFFFFFFFF), (0x80000000, 0x80000000)):
            with self.subTest(sector=sector, count=count):
                self.assertEqual(LIB.t_rd(sector, count, buf), E_CORRUPT)
                self.assertEqual(LIB.t_wr(sector, count, buf), E_CORRUPT)
        self.assertEqual((LIB.t_get(S_READS), LIB.t_get(S_WCALLS)), (reads, 0))
        self.assertEqual(d.vol(), vol)

    def test_odd_but_sound_boot_sectors(self):
        img = Img(F16()).put(blob(3000), "A.BIN")
        vol = img.bytes()
        with self.subTest("a root directory that does not fill its last sector"):
            d = self.disk(bpb(vol, rootent=500))                # 31.25 sectors: 32, as with 512
            self.assertEqual(d.read("A.BIN"), (OK, blob(3000)))
            self.assertEqual(d.write("B.BIN", blob(700)), OK)    # (mtools rounds the other way: not asked)
            self.assertEqual(d.read("B.BIN"), (OK, blob(700)))
            self.assertEqual(d.read("A.BIN"), (OK, blob(3000)))
        with self.subTest("a FAT with exactly as many entries as there are clusters"):
            def tiny(clusters):                                 # 16 sectors of FAT16: 4096 entries
                return bpb(F16(), fatsz16=16, total16=1 + 2 * 16 + 32 + clusters, total32=0)
            self.assertEqual(self.disk(tiny(4094), mount=False).mount(), OK)
            self.refused(tiny(4095), "one cluster more than the FAT has entries for")

    def test_volume_shorter_than_its_partition_is_not_written_past(self):
        vol = F16() + os.urandom(64 * 512)                      # the partition is longer than the volume
        d = self.disk(vol)
        self.assertEqual(d.write("A.BIN", blob(4000)), OK)
        self.assertEqual(d.vol()[-64 * 512:], vol[-64 * 512:])
        self.clean(Img(d.vol()[:-64 * 512]))


class DamagedVolumes(Case):
    def volume(self, make):
        img = Img(make()).put(blob(3000, 1), "A.BIN").put(blob(3000, 2), "B.BIN")
        img.run("mmd", "::/SUB")
        vol = bytearray(img.bytes())
        return vol, Geo(vol)

    def test_chains(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            eoc = 0xFFFF if label == "FAT16" else 0x0FFFFFFF
            vol, g = self.volume(make)
            a = g.first(vol, b"A       BIN")
            with self.subTest(volume=label, what="chain ends before the file does"):
                v = bytearray(vol)
                g.put(v, a + 2, eoc)
                d = self.disk(bytes(v))
                self.assertEqual(d.read("A.BIN"), (E_CORRUPT, 0))
                self.assertEqual(d.read("B.BIN"), (OK, blob(3000, 2)))
            for bad, what in ((0, "free"), (1, "reserved"), (g.clusters + 2, "past the end"),
                              (0xFFF7 if label == "FAT16" else 0x0FFFFFF7, "marked bad")):
                with self.subTest(volume=label, what=f"chain runs into a cluster that is {what}"):
                    v = bytearray(vol)
                    g.put(v, a + 1, bad)
                    d = self.disk(bytes(v))
                    self.assertEqual(d.read("A.BIN"), (E_CORRUPT, 0))
            for offset, what in ((0, "starts at"), (1, "runs into")):
                with self.subTest(volume=label, what=f"replacing a file whose old chain {what} a free cluster"):
                    v = bytearray(vol)
                    g.put(v, a + offset, 0)
                    d = self.disk(bytes(v))
                    want = blob(4000, 9 + offset)
                    self.assertEqual(d.write("A.BIN", want), OK)
                    self.assertEqual(d.write("C.BIN", blob(4000, 20 + offset)), OK)
                    self.assertEqual(d.read("A.BIN"), (OK, want))
                    out = d.img()
                    self.assertEqual(out.get("A.BIN"), want)
                    self.assertEqual(out.get("C.BIN"), blob(4000, 20 + offset))
                    self.assertEqual(out.get("B.BIN"), blob(3000, 2))
            with self.subTest(volume=label, what="file starts outside the volume"):
                v = bytearray(vol)
                struct.pack_into("<H", v, g.entry(v, b"A       BIN") + 26, 1)
                d = self.disk(bytes(v))
                self.assertEqual(d.read("A.BIN"), (E_CORRUPT, 0))
                self.assertEqual(d.write("A.BIN", b"new"), OK)  # replacing it frees nothing it should not
                self.assertEqual(d.read("A.BIN"), (OK, b"new"))
                self.assertEqual(d.read("B.BIN"), (OK, blob(3000, 2)))
            for bad in (0, 1, g.clusters + 2, 0x10002, 0x0FFFFFFF):
                with self.subTest(volume=label, what="a file of one cluster starts outside the volume", start=bad):
                    v = bytearray(Img(bytes(vol)).put(b"small", "S.BIN").bytes())
                    struct.pack_into("<H", v, g.entry(v, b"S       BIN") + 26, bad & 0xFFFF)
                    struct.pack_into("<H", v, g.entry(v, b"S       BIN") + 20, bad >> 16)
                    if label == "FAT32" and bad == 0x10002:
                        continue                                # a cluster like any other there
                    d = self.disk(bytes(v))
                    self.assertEqual(d.read("S.BIN"), (E_CORRUPT, 0))
            with self.subTest(volume=label, what="chain is a loop"):
                v = bytearray(vol)
                g.put(v, a + 3, a)
                struct.pack_into("<I", v, g.entry(v, b"A       BIN") + 28, 200000)
                d = self.disk(bytes(v))
                rc, data = d.read("A.BIN")                      # ends, with as much as the size says
                self.assertEqual((rc, len(data)), (OK, 200000))
                self.assertEqual(d.delete("A.BIN"), OK)         # ends too, and frees each cluster once
                out = d.img()
                self.assertEqual([g.get(d.vol(), a + i) for i in range(4)], [0, 0, 0, 0])
                if label == "FAT32":                            # four more are free, by its count too
                    self.assertEqual(struct.unpack_from("<I", d.vol(), 512 + 488)[0],
                                     struct.unpack_from("<I", vol, 512 + 488)[0] + 4)
                self.assertEqual(out.get("B.BIN"), blob(3000, 2))
            with self.subTest(volume=label, what="replacing a file whose old chain is a cross-sector loop"):
                v = bytearray(vol)
                far = a + 300                                   # different FAT sector on both FAT16 and FAT32
                g.put(v, a, far)
                g.put(v, far, a)
                d = self.disk(bytes(v))
                reads0 = LIB.t_get(S_READS)
                want = blob(2000, 31)
                self.assertEqual(d.write("A.BIN", want), OK)
                self.assertLess(LIB.t_get(S_READS) - reads0, 64)
                self.assertEqual(d.read("A.BIN"), (OK, want))
                self.assertEqual(d.img().get("A.BIN"), want)
                self.assertEqual((g.get(d.vol(), a), g.get(d.vol(), far)), (0, 0))
                self.assertEqual(d.img().get("B.BIN"), blob(3000, 2))

    def test_every_end_of_chain_mark(self):
        for label, make, marks in (("FAT16", F16, (0xFFF8, 0xFFFB, 0xFFFF)),
                                   ("FAT32", F32, (0x0FFFFFF8, 0x0FFFFFFB, 0x0FFFFFFF, 0xFFFFFFF8))):
            vol, g = self.volume(make)
            last = g.chain(vol, g.first(vol, b"A       BIN"))[-1]
            sub = g.first(vol, b"SUB        ")
            for mark in marks:
                v = bytearray(vol)
                g.put(v, last, mark)
                g.put(v, sub, mark)
                d = self.disk(bytes(v))
                with self.subTest(volume=label, mark=hex(mark)):
                    self.assertEqual(d.read("A.BIN"), (OK, blob(3000, 1)))
                    self.assertEqual(d.delete("A.BIN"), OK)
                    self.assertEqual(d.cd("SUB"), OK)
                    for i in range(20):                         # and the directory grows from there
                        self.assertEqual(d.write(f"N{i}.TXT", b"x"), OK)
                    self.assertEqual(len(d.img().names("SUB")), 20)

    def test_fat32_reserved_bits(self):
        """The top four bits of a FAT32 entry are not part of it, and are kept."""
        vol, g = self.volume(F32)
        v = bytearray(vol)
        for c in range(2, 200):
            for copy in (0, 1):
                at = g.fat_off(c, copy)
                struct.pack_into("<I", v, at, struct.unpack_from("<I", v, at)[0] | 0xA0000000)
        d = self.disk(bytes(v))
        self.assertEqual(d.read("A.BIN"), (OK, blob(3000, 1)))
        self.assertEqual(d.write("NEW.BIN", blob(40000, 3)), OK)        # "free" is 0xA0000000 here
        self.assertEqual(d.read("NEW.BIN"), (OK, blob(40000, 3)))
        self.assertEqual(d.delete("A.BIN"), OK)
        after = d.vol()
        self.assertEqual({struct.unpack_from("<I", after, g.fat_off(c))[0] >> 28 for c in range(2, 200)}, {0xA})
        self.assertLess(g.first(after, b"NEW     BIN"), 200)
        plain = bytearray(after)                                # without those bits: a sound volume
        for c in range(2, 200):
            for copy in (0, 1):
                at = g.fat_off(c, copy)
                struct.pack_into("<I", plain, at, struct.unpack_from("<I", plain, at)[0] & 0x0FFFFFFF)
        self.assertEqual(self.clean(Img(bytes(plain))).get("NEW.BIN"), blob(40000, 3))

    def test_directories(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            vol, g = self.volume(make)
            sub = g.first(vol, b"SUB        ")
            with self.subTest(volume=label, what="directory chain is a loop"):
                v = bytearray(vol)
                g.put(v, sub, sub)
                v[g.clus_off(sub) + 64:g.clus_off(sub) + 512] = (b"\xE5" + b"X" * 10 + b"\x20" + bytes(20)) * 14
                v[g.clus_off(sub) + 64] = ord("Y")
                d = self.disk(bytes(v))
                self.assertEqual(d.cd("SUB"), OK)
                self.assertEqual(d.read("NONE.TXT"), (E_NOTFOUND, 0))
                rc, names = d.ls(cap=70000)
                self.assertEqual(rc, OK)
                self.assertEqual(d.write("N.TXT", b"x"), OK)    # into a deleted slot
                self.assertEqual(d.read("N.TXT"), (OK, b"x"))
            with self.subTest(volume=label, what="directory starts outside the volume"):
                for bad in (0, 1, g.clusters + 2):
                    v = bytearray(vol)
                    e = g.entry(v, b"SUB        ")
                    struct.pack_into("<H", v, e + 26, bad & 0xFFFF)
                    struct.pack_into("<H", v, e + 20, bad >> 16 if label == "FAT32" else 0)
                    d = self.disk(bytes(v))
                    self.assertEqual(d.cd("SUB"), E_CORRUPT)
                    self.assertEqual(d.read("A.BIN"), (OK, blob(3000, 1)))   # back in the root
            with self.subTest(volume=label, what="directory chain runs into a free cluster"):
                v = bytearray(vol)
                g.put(v, sub, 0)
                v[g.clus_off(sub) + 64:g.clus_off(sub) + 512] = (b"FULL    BIN\x20" + bytes(20)) * 14
                d = self.disk(bytes(v))
                self.assertEqual(d.cd("SUB"), OK)
                before = d.vol()
                self.assertEqual(d.write("N.TXT", b"x"), E_CORRUPT)
                self.assertEqual(d.vol(), before)

    def test_fsinfo(self):
        vol = bytearray(Img(F32()).put(blob(2000), "A.BIN").bytes())
        with self.subTest("a hint outside the volume is not used"):
            v = bytearray(vol)
            struct.pack_into("<I", v, 512 + 492, 0x0FFFFFF0)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            self.assertEqual(self.clean(d).get("B.BIN"), blob(2000, 1))
        with self.subTest("a sector that is not FSInfo is left alone"):
            v = bytearray(vol)
            v[512:1024] = os.urandom(512)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            self.assertEqual(d.vol()[512:1024], bytes(v[512:1024]))
            self.assertEqual(d.img().get("B.BIN"), blob(2000, 1))
        with self.subTest("the search for free clusters starts at the hint"):
            v = bytearray(vol)
            struct.pack_into("<I", v, 512 + 492, 5000)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            self.assertEqual(Geo(vol).chain(d.vol(), Geo(vol).first(d.vol(), b"B       BIN")), [5000, 5001, 5002, 5003])
            self.clean(d)
        for wrong in ((0,), (484,), (508,), (0, 484, 508)):
            with self.subTest("a sector with not all three signatures is not FSInfo", wrong=wrong):
                v = bytearray(vol)
                for at in wrong:
                    v[512 + at] ^= 0x01
                struct.pack_into("<I", v, 512 + 492, 5000)
                d = self.disk(bytes(v))
                self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
                self.assertNotEqual(Geo(vol).first(d.vol(), b"B       BIN"), 5000)
                self.assertEqual(d.vol()[512:1024], bytes(v[512:1024]))
        with self.subTest("a free count that cannot be right becomes unknown"):
            v = bytearray(vol)
            struct.pack_into("<I", v, 512 + 488, Geo(vol).clusters + 3)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            self.assertEqual(struct.unpack_from("<I", d.vol(), 512 + 488)[0], 0xFFFFFFFF)
            self.clean(d)
        for count, what in ((1, "low"), (Geo(vol).clusters, "high")):
            with self.subTest(f"a free count too {what} for what is then taken or freed becomes unknown"):
                v = bytearray(vol)
                struct.pack_into("<I", v, 512 + 488, count)
                d = self.disk(bytes(v))
                self.assertEqual(d.write("B.BIN", blob(2000, 1)) if what == "low" else d.delete("A.BIN"), OK)
                self.assertEqual(struct.unpack_from("<I", d.vol(), 512 + 488)[0], 0xFFFFFFFF)
        with self.subTest("an unknown free count stays unknown"):
            v = bytearray(vol)
            struct.pack_into("<I", v, 512 + 488, 0xFFFFFFFF)
            d = self.disk(bytes(v))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            self.assertEqual(struct.unpack_from("<I", d.vol(), 512 + 488)[0], 0xFFFFFFFF)
            self.clean(d)
        with self.subTest("the hint moves on, so the next mount does not search from the start"):
            d = self.disk(bytes(vol))
            self.assertEqual(d.write("B.BIN", blob(2000, 1)), OK)
            hint = struct.unpack_from("<I", d.vol(), 512 + 492)[0]
            self.assertEqual(hint, Geo(vol).first(d.vol(), b"B       BIN") + 4)

    def test_random_damage(self):
        """Whatever is on the disk: no crash, no endless loop, nothing outside the partition."""
        def alarm(*_):
            raise TimeoutError
        signal.signal(signal.SIGALRM, alarm)
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            img = Img(make())
            for i in range(20):
                img.put(blob(200 + i * 300, i), f"F{i}.BIN")
            img.run("mmd", "::/SUB")
            img.put(blob(5000), "SUB/IN.BIN")
            vol = img.bytes()
            g = Geo(vol)
            sub = g.clus_off(g.first(vol, b"SUB        "))
            spots = [(0, 512), (g.rsvd * 512, g.rsvd * 512 + 1024), (g.root_off(), g.root_off() + 1024),
                     (sub, sub + 512)]
            if g.bits == 32:
                spots.append((512, 1024))
            for seed in range(400):
                rnd = random.Random(seed)
                v = bytearray(vol)
                for _ in range(rnd.choice((1, 1, 2, 8, 40))):
                    a, b = rnd.choice(spots)
                    at = rnd.randrange(a, b)
                    v[at] = rnd.choice((0, 1, 2, 0xFF, 0xE5, 0x0F, 0x10, rnd.randrange(256)))
                d = self.disk(bytes(v), mount=False)
                signal.alarm(20)
                try:
                    if d.mount() == OK:
                        for where in (None, "SUB"):
                            if d.cd(where) != OK:
                                continue
                            rc, names = d.ls()
                            for name in list(names)[:6] + ["F3.BIN", "IN.BIN"]:
                                d.read(name)
                            d.write("NEW.BIN", blob(3000, seed))
                            d.write("F5.BIN", blob(900, seed))
                            d.delete("F7.BIN")
                            d.delete("NEW.BIN")
                        d.cd("MADE", True)
                except TimeoutError:
                    self.fail(f"{label} seed {seed}: no end")
                finally:
                    signal.alarm(0)
                self.assertTrue(d.kept_inside(), f"{label} seed {seed}")


class PowerCuts(Case):
    """The power goes after every possible number of blocks written."""

    def cuts(self, base, op, states, bystanders, need=(0, 1), also_harmless=()):
        """op(disk) -> code. states: what the files op touches may hold afterwards,
        as a list of {name: bytes or None}. bystanders: {name: bytes} that must not change."""
        d = self.disk(base)
        self.assertEqual(op(d), OK)
        total = LIB.t_get(S_WBLOCKS)
        self.assertEqual({k: d.img().get(k) for k in states[-1]}, states[-1])
        self.assertGreaterEqual(total, 3)
        seen = set()
        for n in range(total):
            d = self.disk(base)
            LIB.t_set(S_BUDGET, n)
            self.assertNotEqual(op(d), OK, f"cut after {n} of {total} blocks, and no error")
            self.assertEqual(LIB.t_get(S_WBLOCKS), n)
            img = d.img("cut.img")
            rc, out = img.fsck()
            self.assertEqual(damage(out, also_harmless), [], f"cut after {n} of {total} blocks:\n{out}")
            state = {k: img.get(k) for k in states[0]}
            self.assertIn(state, states, f"cut after {n} of {total} blocks")
            seen.add(states.index(state))
            for name, data in bystanders.items():
                self.assertEqual(img.get(name), data, f"cut after {n} of {total} blocks: {name}")
            # the driver goes on with the volume as it is (no fsck in between), and
            # then nothing is wrong that fsck would not just count again
            d = self.disk(img.bytes())
            self.assertEqual(op(d), OK, f"again after a cut at {n}")
            img = d.img("cut.img")
            rc, out = img.fsck()
            self.assertEqual(damage(out, also_harmless), [], f"again after a cut at {n}:\n{out}")
            self.assertEqual({k: img.get(k) for k in states[-1]}, states[-1])
            for name, data in bystanders.items():
                self.assertEqual(img.get(name), data)
            run("fsck.fat", "-a", str(img.path), check=False)   # and fsck can make it spotless
            self.assertEqual(img.fsck()[0], 0)
            self.assertEqual({k: img.get(k) for k in states[-1]}, states[-1])
        self.assertLessEqual(set(need), seen, "a state the cuts never produced")

    def base(self, make):
        img = Img(make())
        for i in range(14):                                     # the next entry made is the 16th: the
            img.put(blob(300 + i, i), f"B{i}.BIN")              # end mark moves into a second sector
        img.put(blob(3000, 77), "OLD.BIN")
        return img.bytes(), {f"B{i}.BIN": blob(300 + i, i) for i in range(14)}

    def test_new_file(self):
        for make in (F16, F32):
            vol, others = self.base(make)
            new = blob(2600, 5)
            self.cuts(vol, lambda d: d.write("NEW.BIN", new), [{"NEW.BIN": None}, {"NEW.BIN": new}],
                      dict(others, **{"OLD.BIN": blob(3000, 77)}), need=(0,))

    def test_replace(self):
        for make in (F16, F32):
            vol, others = self.base(make)
            for new in (blob(2600, 5), b""):
                self.cuts(vol, lambda d: d.write("OLD.BIN", new),
                          [{"OLD.BIN": blob(3000, 77)}, {"OLD.BIN": new}], others)

    def test_delete(self):
        for make in (F16, F32):
            vol, others = self.base(make)
            self.cuts(vol, lambda d: d.delete("OLD.BIN") if d.read("OLD.BIN")[0] == OK else OK,
                      [{"OLD.BIN": blob(3000, 77)}, {"OLD.BIN": None}], others)

    def test_delete_a_file_with_a_long_name(self):
        LONG, SHORT = "a file with a long name.text", "AFILEW~1.TEX"

        def op(d):
            return d.delete(SHORT) if d.read(SHORT)[0] == OK else OK
        for make in (F16, F32):
            # All its entries in one sector: gone together or not at all.
            img = Img(make())
            others = {f"B{i}.BIN": blob(300 + i, i) for i in range(4)}
            for name, data in others.items():
                img.put(data, name)
            img.put(blob(3000, 77), LONG)
            vol = img.bytes()
            g = Geo(vol)
            self.assertEqual(g.entry(vol, b"AFILEW~1TEX") // 512, (g.entry(vol, b"AFILEW~1TEX") - 3 * 32) // 512)
            self.cuts(vol, op, [{LONG: blob(3000, 77)}, {LONG: None}], others)
            # Its long name starts in the sector before: between the two writes the file is gone and
            # entries of its name are left, which belong to nothing and which fsck removes.
            img = Img(make())
            others = {f"F{i}.BIN": b"x" for i in range(13)}
            for name, data in others.items():
                img.put(data, name)
            img.put(b"long", "x" * 100 + ".txt")                # slots 13..20, the short entry is slot 21
            self.cuts(img.bytes(), lambda d: d.delete("XXXXXX~1.TXT") if d.read("XXXXXX~1.TXT")[0] == OK else OK,
                      [{"x" * 100 + ".txt": b"long"}, {"x" * 100 + ".txt": None}], others, also_harmless=ORPHANS)

    def test_new_directory_and_a_file_in_it(self):
        for make in (F16, F32):
            vol, others = self.base(make)
            new = blob(700, 5)

            def op(d):
                return d.cd("APPS", True) or d.write("A.C", new)
            self.cuts(vol, op, [{"APPS/A.C": None}, {"APPS/A.C": new}],
                      dict(others, **{"OLD.BIN": blob(3000, 77)}), need=(0,))

    def test_directory_grows(self):
        for make in (F16, F32):
            img = Img(make())
            img.run("mmd", "::/APPS")
            others = {}
            for i in range(14):                                 # with . and ..: the cluster is full
                others[f"APPS/B{i}.BIN"] = blob(100 + i, i)
                img.put(others[f"APPS/B{i}.BIN"], f"APPS/B{i}.BIN")
            new = blob(700, 5)

            def op(d):
                return d.cd("APPS") or d.write("A.C", new)
            self.cuts(img.bytes(), op, [{"APPS/A.C": None}, {"APPS/A.C": new}], others, need=(0,))


class IoErrors(Case):
    """One read or one write fails, and the disk goes on working."""

    def test_any_single_failure(self):
        for make in (F16, F32):
            img = Img(make())
            others = {f"B{i}.BIN": blob(300 + i, i) for i in range(14)}
            for name, data in others.items():
                img.put(data, name)
            img.put(blob(3000, 77), "OLD.BIN")
            vol = img.bytes()
            new = blob(2600, 5)
            ops = {
                "new": (lambda d: d.write("NEW.BIN", new), "NEW.BIN", (None, new)),
                "replace": (lambda d: d.write("OLD.BIN", new), "OLD.BIN", (blob(3000, 77), new)),
                "delete": (lambda d: d.delete("OLD.BIN"), "OLD.BIN", (blob(3000, 77), None)),
            }
            for what, (op, name, may) in ops.items():
                d = self.disk(vol)
                r0, w0 = LIB.t_get(S_READS), LIB.t_get(S_WCALLS)
                self.assertEqual(op(d), OK)
                reads, writes = LIB.t_get(S_READS) - r0, LIB.t_get(S_WCALLS) - w0
                # a write that fails may be on the disk all the same (the drive answered too late)
                for knob, count, lands in ((S_RFAIL, reads, 0), (S_WFAIL, writes, 0), (S_WFAIL, writes, 1)):
                    for n in range(1, count + 1):
                        d = self.disk(vol)
                        LIB.t_set(knob, n)
                        LIB.t_set(S_WLAND, lands)
                        where = (f"{what}: {'read' if knob == S_RFAIL else 'write'} {n} of {count} fails"
                                 + (", but is on the disk" if lands else ""))
                        self.assertEqual(op(d), E_IO, where)
                        img = d.img("io.img")
                        self.assertEqual(damage(img.fsck()[1]), [], where)
                        self.assertIn(img.get(name), may, where)
                        for other, data in others.items():
                            self.assertEqual(img.get(other), data, where)
                        if what != "delete" or img.get(name) is not None:
                            self.assertEqual(op(d), OK, where + ", then again")     # same mount
                        img = d.img("io.img")
                        self.assertEqual(damage(img.fsck()[1]), [], where)
                        self.assertEqual(img.get(name), may[1], where)

    def test_read_error_while_reading(self):
        size = 200000                                           # its chain is in two sectors of the FAT
        vol = Img(F16()).put(blob(size), "A.BIN").bytes()
        g = Geo(vol)
        chain = g.chain(vol, g.first(vol, b"A       BIN"))
        self.assertNotEqual(chain[0] // 256, chain[-1] // 256)
        d = self.disk(vol)
        r0 = LIB.t_get(S_READS)
        self.assertEqual(d.read("A.BIN"), (OK, blob(size)))
        reads = LIB.t_get(S_READS) - r0
        self.assertGreater(reads, 3)
        for n in range(1, reads + 1):
            d = self.disk(vol)
            LIB.t_set(S_RFAIL, n)
            self.assertEqual(d.read("A.BIN"), (E_IO, 0), n)
            self.assertEqual(d.read("A.BIN"), (OK, blob(size)), n)   # what the failed read left is not used

    def test_reading_never_writes(self):
        for label, make in (("FAT16", F16), ("FAT32", F32)):
            d = self.disk(make())
            self.assertEqual(d.cd("APPS", True), OK)
            for i in range(3):
                self.assertEqual(d.write(f"F{i}.BIN", blob(70000, i)), OK)   # 137 clusters each: the three
            self.assertEqual(d.delete("F1.BIN"), OK)                         # span sectors of the FAT
            writes, flushes = LIB.t_get(S_WCALLS), LIB.t_get(S_FLUSHES)
            with self.subTest(volume=label):
                self.assertEqual(d.cd(None), OK)
                self.assertEqual(d.cd("APPS"), OK)
                self.assertEqual(d.ls(), (OK, {"F0.BIN": 70000, "F2.BIN": 70000}))
                self.assertEqual(d.read("F0.BIN"), (OK, blob(70000, 0)))
                self.assertEqual(d.read("F2.BIN"), (OK, blob(70000, 2)))
                self.assertEqual(d.read("NONE.BIN"), (E_NOTFOUND, 0))
                self.assertEqual((LIB.t_get(S_WCALLS), LIB.t_get(S_FLUSHES)), (writes, flushes))


if __name__ == "__main__":
    unittest.main(verbosity=1)
