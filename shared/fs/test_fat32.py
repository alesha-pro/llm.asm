#!/usr/bin/env python3
"""Host test for fat32.asm: build it as a shared object and run it on disk images.

Images are generated here (superfloppy and MBR, fragmented, damaged, random damage) and,
when mtools is installed, also made with mformat / mcopy, written into and checked with
fsck.fat. The property that matters for a caller that writes: every sector reported lies
in the volume's data area and inside its partition, is reported once, and is not part of
the root directory.

    python3 shared/fs/test_fat32.py          (needs nasm and ld)
"""
import ctypes
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

os.environ["PATH"] += os.pathsep + "/sbin" + os.pathsep + "/usr/sbin"  # fsck.fat
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = b"TLOG1   BIN"
MAXEXT = 64
WORK_SIZE = 1696
OK, NOVOL, NOFILE, UNUSABLE, READONLY, IOERR = 0, 1, 2, 3, 4, -1
RD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p)


class File(ctypes.Structure):
    _fields_ = [("sectors", ctypes.c_uint64), ("next", ctypes.c_uint32), ("pad", ctypes.c_uint32),
                ("ext", (ctypes.c_uint32 * 2) * MAXEXT)]


def build(tmp):
    obj, so = os.path.join(tmp, "fat32.o"), os.path.join(tmp, "fat32.so")
    subprocess.run(["nasm", "-f", "elf64", "-I" + HERE + "/", os.path.join(HERE, "fat32.asm"), "-o", obj], check=True)
    subprocess.run(["ld", "-shared", "-z", "noexecstack", obj, "-o", so], check=True)
    lib = ctypes.CDLL(so)
    lib.fat32_find.argtypes = [RD, ctypes.c_uint64, ctypes.c_char_p, ctypes.POINTER(File), ctypes.c_void_p]
    lib.fat32_map.argtypes = [ctypes.POINTER(File), ctypes.c_uint64]
    lib.fat32_map.restype = ctypes.c_uint64
    return lib


def find(lib, img, name=NAME, fail_at=None):
    reads = []

    def rd(_ctx, lba, count, buf):
        assert count == 1
        reads.append(lba)
        if lba == fail_at or (lba + 1) * 512 > len(img):
            return -1
        ctypes.memmove(buf, bytes(img[lba * 512:(lba + 1) * 512]), 512)
        return 0

    f = File()
    work = ctypes.create_string_buffer(b"\xcc" * WORK_SIZE, WORK_SIZE)  # nothing may rely on zeroes
    r = lib.fat32_find(RD(rd), 7, name, ctypes.byref(f), work)
    return r, f, reads


def make(spc=1, clusters=600, chain=(3, 4, 5, 6), size=None, part=0, root_extra=0, flags=0, nfats=2):
    """A minimal FAT32 image: root directory in cluster 2, one file over `chain`."""
    rsvd, fatsz = 32, (clusters + 2 + 127) // 128
    total = rsvd + nfats * fatsz + clusters * spc
    vol = bytearray(total * 512)
    struct.pack_into("<HBHBHHBHHHII", vol, 11, 512, spc, rsvd, nfats, 0, 0, 0xF8, 0, 0, 0, part, total)
    struct.pack_into("<IHHI", vol, 36, fatsz, flags, 0, 2)
    vol[510:512] = b"\x55\xaa"
    fat = [0] * (fatsz * 128)
    fat[0], fat[1] = 0x0FFFFFF8, 0x0FFFFFFF
    fat[2] = 0x0FFFFFFF
    for a, b in zip(chain, chain[1:]):
        fat[a] = b
    if chain:
        fat[chain[-1]] = 0x0FFFFFFF
    data = rsvd + nfats * fatsz
    entries = [bytes([0xE5]) + NAME[1:] + bytes(21), b"LONGNAME???\x0f" + bytes(20),
               b"TLOG1   BIN\x08" + bytes(20)] + [b"OTHER   TXT\x20" + bytes(20)] * root_extra
    size = len(chain) * spc * 512 if size is None else size
    first = chain[0] if chain else 0
    e = bytearray(32)
    e[0:12] = NAME + b"\x20"
    struct.pack_into("<H", e, 20, first >> 16)
    struct.pack_into("<HI", e, 26, first & 0xFFFF, size)
    root = b"".join(entries + [bytes(e)])
    if len(root) > spc * 512:  # a second directory cluster
        spare = clusters + 1
        fat[2], fat[spare] = spare, 0x0FFFFFFF
        vol[data * 512:(data + spc) * 512] = root[:spc * 512]
        at = (data + (spare - 2) * spc) * 512
        rest = root[spc * 512:]
        vol[at:at + len(rest)] = rest
    else:
        vol[data * 512:data * 512 + len(root)] = root
    for i in range(nfats):
        at = (rsvd + i * fatsz) * 512
        vol[at:at + fatsz * 512] = struct.pack(f"<{fatsz * 128}I", *fat)
    if not part:
        return vol, data, total
    mbr = bytearray(part * 512)
    struct.pack_into("<B3xBxxxII", mbr, 446, 0, 0x0C, part, total)
    mbr[510:512] = b"\x55\xaa"
    return mbr + vol, part + data, part + total


def set_fat(img, cluster, value, start=0, copies=(0, 1), fatsz=5):
    """Change a FAT entry of an image from make() with the default cluster count."""
    for i in copies:
        struct.pack_into("<I", img, (start + 32 + i * fatsz) * 512 + cluster * 4, value)


def check_safe(img, f, mbr):
    """What fat32.asm promises about a found file, checked against the image on our own."""
    spans = sorted((f.ext[i][0], f.ext[i][0] + f.ext[i][1]) for i in range(f.next))
    assert f.next <= MAXEXT and all(a < b for a, b in spans)
    assert sum(b - a for a, b in spans) == f.sectors
    assert all(x[1] <= y[0] for x, y in zip(spans, spans[1:])), ("overlap", spans)
    vols = [(0, 0xFFFFFFFF)]
    if mbr:
        vols.append(struct.unpack_from("<II", img, 446 + 8))

    def fits(v, limit):
        if (v + 1) * 512 > len(img):
            return False
        spc, rsvd, nf = struct.unpack_from("<BHB", img, v * 512 + 13)
        tot = struct.unpack_from("<H", img, v * 512 + 19)[0] or struct.unpack_from("<I", img, v * 512 + 32)[0]
        fatsz, flags, _, root = struct.unpack_from("<IHHI", img, v * 512 + 36)
        data = v + rsvd + nf * fatsz
        if not spc or tot > limit:
            return False
        end = data + (tot - (data - v)) // spc * spc
        if not all(data <= a and b <= end for a, b in spans):
            return False
        fat = v + rsvd + ((flags & 15) if flags & 0x80 else 0) * fatsz
        c, steps = root, 0
        while c < 0x0FFFFFF8:
            lo = data + (c - 2) * spc
            if any(a < lo + spc and lo < b for a, b in spans):
                return False
            off = fat * 512 + c * 4
            if off + 4 > len(img) or steps > 4096:
                return False
            c, steps = struct.unpack_from("<I", img, off)[0] & 0x0FFFFFFF, steps + 1
        return True

    assert any(fits(v, limit) for v, limit in vols), ("unsafe extents", spans)


def sectors_of(lib, f):
    out, n = [], 0
    while True:
        lba = lib.fat32_map(ctypes.byref(f), n)
        if not lba:
            return out
        out.append(lba)
        n += 1


def check_found(lib, img, data, spc, chain, size=None):
    r, f, _ = find(lib, img)
    assert r == 0, r
    want = [data + (c - 2) * spc + s for c in chain for s in range(spc)]
    want = want[:(len(want) * 512 if size is None else size) // 512]
    assert f.sectors == len(want), (f.sectors, len(want))
    assert sectors_of(lib, f) == want


def main():
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        for spc in (1, 8):
            for part in (0, 63):
                for chain in ([3, 4, 5, 6], [9, 3, 4, 100, 101, 7]):
                    img, data, _ = make(spc=spc, chain=chain, part=part)
                    check_found(lib, img, data, spc, chain)
        img, data, _ = make(chain=[3, 4, 5], size=1300)          # the part sector is not reported
        check_found(lib, img, data, 1, [3, 4, 5], size=1300)
        img, data, _ = make(root_extra=20)                       # entry in the second root cluster
        check_found(lib, img, data, 1, [3, 4, 5, 6])
        img, data, _ = make(flags=0x81)                          # only the second FAT is current
        img[32 * 512:(32 + 5) * 512] = bytes(5 * 512)
        check_found(lib, img, data, 1, [3, 4, 5, 6])
        print("ok   found: superfloppy, MBR, fragmented, two root clusters, second FAT")

        def two(names):
            """An MBR disk with two FAT32 partitions; names says which have the file."""
            mbr, parts, lba = bytearray(8 * 512), [], 8
            starts = []
            for i, has in enumerate(names):
                vol, data, total = make()
                if not has:
                    vol = vol.replace(NAME + b"\x20", b"OTHER   BIN\x20")
                struct.pack_into("<B3xBxxxII", mbr, 446 + 16 * i, 0, 0x0C, lba, total)
                starts.append(lba + data)
                parts.append(vol)
                lba += total
            mbr[510:512] = b"\x55\xaa"
            return mbr + b"".join(parts), starts

        for names, want in (((True, False), 0), ((False, True), 1), ((True, True), 0)):
            img, starts = two(names)
            check_found(lib, img, starts[want], 1, [3, 4, 5, 6])
        r, _, _ = find(lib, two((False, False))[0])
        assert r == 2, r
        print("ok   two partitions: each searched in order, the first with the file wins")

        def expect(code, img, what, **kw):
            r, f, _ = find(lib, img, **kw)
            assert r == code, (what, r)
            assert code == 0 or (f.sectors == 0 and f.next == 0), what
            print(f"ok   {what}: {r}")

        img, data, total = make()
        expect(2, img, "another name", name=b"TLOG2   BIN")
        expect(1, bytearray(1 << 20), "blank disk")
        expect(-1, img, "read error in the directory", fail_at=data)
        expect(3, make(chain=[3, 4], size=4 * 512)[0], "chain shorter than the size")
        expect(3, make(chain=[3, 2])[0], "chain into the root directory")
        expect(3, make(chain=list(range(3, 3 + 2 * 70, 2)))[0], "70 fragments")
        for bad in (0, 1, 602, 0x0FFFFFF0):
            img, data, _ = make()
            set_fat(img, 3, bad)
            expect(3, img, f"FAT entry {bad:#x} inside the chain")
        img, _, _ = make()
        set_fat(img, 2, 2)                                        # root directory chain loops
        img2 = img[:]
        data = 32 + 2 * 5
        img2[data * 512:(data + 1) * 512] = (b"OTHER   TXT\x20" + bytes(20)) * 16
        expect(3, img2, "looping root directory")

        # chains that would make a writing caller damage something
        img, _, _ = make(chain=[3, 4], size=4 * 512)
        set_fat(img, 4, 3)
        expect(3, img, "file chain loops")
        expect(3, make(chain=[3, 4, 601], root_extra=20)[0], "chain into the root directory's second cluster")
        img, _, _ = make()
        set_fat(img, 2, 0)
        expect(3, img, "root directory chain without an end")
        img, _, _ = make()
        set_fat(img, 6, 0)
        expect(3, img, "last cluster of the file is free")
        img, _, _ = make()
        set_fat(img, 4, 9, copies=(1,))
        expect(3, img, "FAT copies disagree")
        img, _, _ = make(part=63, chain=[3, 4, 500, 501])
        struct.pack_into("<I", img, 446 + 12, 100)
        expect(1, img, "volume larger than its partition")

        img, data, _ = make()
        at = img.index(NAME + b"\x20")
        img[at + 11] = 0x21
        r, f, _ = find(lib, img)
        assert r == READONLY and sectors_of(lib, f) == [data + i for i in range(1, 5)], r
        print("ok   read-only file: 4, with its sectors")

        outer, data, _ = make()
        inner, idata, _ = make(spc=8, chain=[9, 3, 4])
        nested = []

        def rd(_ctx, lba, count, buf):
            r2, f2, _ = find(lib, inner)
            nested.append(r2 == 0 and f2.sectors == 24)
            ctypes.memmove(buf, bytes(outer[lba * 512:(lba + 1) * 512]), 512)
            return 0

        f = File()
        work = ctypes.create_string_buffer(WORK_SIZE)
        assert lib.fat32_find(RD(rd), 7, NAME, ctypes.byref(f), work) == 0
        assert nested and all(nested)
        assert sectors_of(lib, f) == [data + i for i in range(1, 5)]
        print("ok   no shared state: another disk searched in the middle of every read")

        if shutil.which("mformat") and shutil.which("mcopy"):
            disk, payload = os.path.join(tmp, "disk.img"), os.path.join(tmp, "TLOG1.BIN")
            with open(disk, "wb") as fh:
                fh.truncate(64 << 20)
            pattern = b"".join(struct.pack("<I", i) for i in range(1 << 18))
            with open(payload, "wb") as fh:
                fh.write(pattern)
            subprocess.run(["mformat", "-F", "-i", disk, "::"], check=True)
            subprocess.run(["mcopy", "-i", disk, payload, "::TLOG1.BIN"], check=True)
            with open(disk, "rb") as fh:
                img = fh.read()
            r, f, _ = find(lib, img)
            assert r == 0, r
            got = b"".join(img[s * 512:(s + 1) * 512] for s in sectors_of(lib, f))
            assert got == pattern
            print("ok   mformat image: the mapped sectors hold the file's bytes")
            if shutil.which("fsck.fat"):
                other = os.path.join(tmp, "OTHER.BIN")
                with open(other, "wb") as fh:
                    fh.write(b"neighbour" * 5000)
                subprocess.run(["mcopy", "-i", disk, other, "::OTHER.BIN"], check=True)
                with open(disk, "rb") as fh:
                    img = bytearray(fh.read())
                before = bytes(img)
                r, f, _ = find(lib, img)
                assert r == 0, r
                new = bytes(b ^ 0x5A for b in pattern)
                secs = sectors_of(lib, f)
                for i, sec in enumerate(secs):
                    img[sec * 512:(sec + 1) * 512] = new[i * 512:(i + 1) * 512]
                mine = set(secs)
                assert all(img[i:i + 512] == before[i:i + 512] for i in range(0, len(img), 512) if i // 512 not in mine)
                with open(disk, "wb") as fh:
                    fh.write(img)
                subprocess.run(["fsck.fat", "-n", disk], check=True, stdout=subprocess.DEVNULL)
                for name, want in (("TLOG1.BIN", new), ("OTHER.BIN", b"neighbour" * 5000)):
                    out = os.path.join(tmp, "out")
                    subprocess.run(["mcopy", "-n", "-o", "-i", disk, "::" + name, out], check=True)
                    with open(out, "rb") as fh:
                        assert fh.read() == want, name
                print("ok   mformat image after writing the file: fsck.fat clean, mtools reads it, other file intact")
            else:
                print("skip fsck.fat not installed")
        else:
            print("skip mtools not installed")

        rng = random.Random(1)
        found, runs = 0, 40000
        for _ in range(runs):
            part = rng.choice((0, 0, 8))
            img, data, total = make(spc=rng.choice((1, 2)), chain=[3, 4, 9, 10, 5], part=part)
            for _ in range(rng.randint(1, 4)):
                kind = rng.randrange(5)
                value = rng.choice((0, 1, 2, 3, 4, 5, 9, 10, 0x0F, 0x80, 0xFF, rng.randrange(256)))
                if kind == 0:    # boot sector
                    img[part * 512 + rng.randrange(11, 48)] = value
                elif kind == 1:  # one FAT copy
                    img[(part + 32) * 512 + rng.randrange(64)] = value
                elif kind == 2:  # both copies alike, so the chain itself is what is wrong
                    at = rng.choice((8, 12, 16, 20, 36, 40))
                    img[(part + 32) * 512 + at] = img[(part + 37) * 512 + at] = value
                elif kind == 3:  # the file's directory entry
                    img[data * 512 + 96 + rng.randrange(32)] = value
                else:            # anywhere, partition table included
                    img[rng.choice((446 + rng.randrange(16), rng.randrange(len(img))))] = value
            r, f, _ = find(lib, img)
            assert r in (IOERR, OK, NOVOL, NOFILE, UNUSABLE, READONLY), r
            if r in (OK, READONLY):
                found += 1
                check_safe(img, f, part)
            else:
                assert f.sectors == 0 and f.next == 0
        print(f"ok   {runs} damaged images ({found} still found), every reported file safe to write")
    return 0


if __name__ == "__main__":
    sys.exit(main())
