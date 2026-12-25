"""Compare checkpoint-delta with explicit literal and reference streams."""
import hashlib
import struct
import subprocess
import sys

FULL = b"Q4PDv001"
DELTA = b"Q4PDd001"


def frame(tag, rows, stride, refs, *, edit=False, model=1):
    """Two attention layers separated by a recurrent layer and a final HC/PLE tail."""
    header = bytearray(256)
    header[:8] = FULL
    struct.pack_into("<Q4I", header, 8, tag, rows, 3, 0xffffffff, 0)
    struct.pack_into("<II", header, 32, 9, 7)
    struct.pack_into("<QQ", header, 40, 4 * rows * stride + 320 + 640, 2)
    header[64:96] = bytes([model]) * 32
    struct.pack_into("<12Q", header, 160, 3, 1, stride, 16, 64, 256, 251, 256,
                     int(stride == 64), 1, 0, 0)
    raw, encoded = bytearray(header), bytearray(DELTA + header[8:])
    for plane in range(4):
        if plane == 2:
            state = bytes([tag]) * 320
            raw += state
            encoded += state
        for i in range(rows // 256):
            page = bytearray([plane * 10 + i]) * (256 * stride)
            if edit and plane == 1 and i == 0:
                page[-1] ^= 1
            raw += page
            ref = refs[plane][i]
            encoded.append(ref)
            if not ref:
                encoded += page
        tail = bytes([plane]) * ((rows % 256) * stride)
        raw += tail
        encoded += tail
    residual = bytes([tag]) * 640
    raw += residual
    digest = hashlib.sha256(raw).digest()
    return bytes(raw + digest), bytes(encoded + residual + digest)


def run(exe, mode, data, ok=True):
    p = subprocess.run([exe, mode], input=data, capture_output=True, timeout=20)
    assert p.returncode == (0 if ok else 1), (mode, p.returncode, p.stderr)
    assert bool(p.stderr) == (not ok), (mode, p.stderr)
    return p.stdout


def check(exe, stride):
    def build(tag, n, refs, **kw):
        return frame(tag, n, stride, refs, **kw)

    samples = [
        build(1, 255, [()] * 4),
        build(2, 256, [(0,)] * 4),
        build(3, 259, [(1,)] * 4),
        build(4, 259, [(1,)] * 4),
        build(5, 512, [(1, 0), (0, 0), (1, 0), (1, 0)], edit=True),
        build(6, 512, [(1, 1), (2, 1), (1, 1), (1, 1)]),
        build(7, 256, [(1,)] * 4),
        build(8, 528, [(1, 2)] * 4),
        build(9, 256, [(0,)] * 4, model=2),
        build(10, 256, [(2,)] * 4),
        build(11, 512, [(1, 0)] * 4),
    ]
    raw, packed = (b"".join(parts) for parts in zip(*samples))
    assert run(exe, "pack", raw) == packed
    assert run(exe, "unpack", packed) == raw
    print(f"stride {stride}: {len(samples)} checkpoints, {len(raw)} -> {len(packed)} bytes")

    partial, cold, extended = (s[1] for s in samples[:3])
    assert not run(exe, "unpack", extended, False)  # no dictionary
    assert run(exe, "unpack", partial + extended, False) == samples[0][0]
    assert run(exe, "unpack", samples[8][1] + extended, False) == samples[8][0]
    wrong, different = build(12, 256, [(0,)] * 4, edit=True)
    assert run(exe, "unpack", different + extended, False) == wrong
    for mode, item in (("pack", samples[1][0]), ("unpack", cold)):
        for n in (1, 255, 256, 257, len(item) - 32, len(item) - 1):
            assert run(exe, mode, item + item[:n], False) == (
                cold if mode == "pack" else samples[1][0])
        for offset in (0, 16, 40, 48, 160, 168, 176, 184, 192, 200, 256, 260, -1):
            bad = bytearray(item)
            bad[offset] ^= 128
            assert not run(exe, mode, bad, False)
    for offset, value in ((16, 0), (16, 65537), (40, 2**64 - 1),
                          (48, 2**63 + 2), (160, 65), (176, 2**63 + stride),
                          (184, 2**63 + 16), (192, 2**63 + 64)):
        bad = bytearray(samples[1][0][:-32])
        struct.pack_into("<I" if offset == 16 else "<Q", bad, offset, value)
        assert not run(exe, "pack", bad + hashlib.sha256(bad).digest(), False)
    print("PASS: exact matches, bank fallback, short bases, corruption and truncation")


def capacity(exe):
    # Header only: the last valid row count should require a body. One
    # more row must be rejected by the geometry check before any read.
    for stride, limit in ((1024, 3321), (2048, 1660)):
        for mode, magic in (("pack", FULL), ("unpack", DELTA)):
            for rows in (limit, limit + 1):
                header = bytearray(256)
                header[:8] = magic
                struct.pack_into("<I", header, 16, rows)
                size = 66191360 + 20 * stride * rows
                struct.pack_into("<QQ", header, 40, size, (1 << 30) - 1)
                struct.pack_into("<6Q", header, 160, 40, 30, stride, 8192, 98304, 2097152)
                p = subprocess.run([exe, mode], input=header, capture_output=True, timeout=5)
                assert p.returncode == 1 and not p.stdout
                reason = b"exceeds 128 MiB" if rows > limit else b"truncated frame"
                assert reason in p.stderr, (mode, stride, rows, p.stderr)
    print("PASS: both sides of the FP16 and FP32 payload limits")


if __name__ == "__main__":
    capacity(sys.argv[1])
    for width in (64, 128):
        check(sys.argv[1], width)
    assert not run(sys.argv[1], "invalid", b"", False)
    for mode in ("pack", "unpack"):
        assert not run(sys.argv[1], mode, b"")
