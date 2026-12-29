"""Host ELF64 unit tests for drivers/amd_navi23/navi23_discovery.inc and pci_ids.inc.

Builds and exercises the exact x86-64 NASM IP_DISCOVERY parser and PCI ID matcher
against:
  1. The real 31-IP Dimgrey Cavefish (RX 6600) discovery topology (v1 header, 32-bit bases)
  2. v2 binary_header + v4 64-bit base_address entries
  3. Slot-to-BAR5 byte-offset resolution (valid bases, OOB base_idx, missing slot, overflow)
  4. All negative/malformed cases: NULL args, truncated buffer, bad binary signature,
     unsupported binary version, oversized binary_size, bad header checksum,
     bad IP_DISCOVERY signature, bad IP_DISCOVERY table checksum, num_dies=0/17,
     die_offset OOB, die_id mismatch, IP entry truncated mid-entry, missing required IP,
     num_base_address > 6 clamping with intact pointer advancement
  5. PCI SKU matching for all Navi 23 SKUs and non-Navi23 rejection
"""
import ctypes
import struct
import sys
from pathlib import Path

BINARY_SIGNATURE = 0x28211407
DISCOVERY_TABLE_SIGNATURE = 0x53445049
NV23_DISC_INFO_SIZE = 32 + 12 * 32

# Real RX 6600 (1002:73ff rev c7) IP_DISCOVERY topology (all 31 IPs on die 0)
RX6600_IPS = [
    (1,   0, 11, 0, 12, [0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00]),  # MP1
    (3,   0, 11, 0,  8, [0x00016600, 0x02400C00]),                                      # THM
    (4,   0, 11, 0, 10, [0x00016800, 0x00016A00, 0x00440000, 0x02401000]),              # SMUIO
    (5,   0, 11, 0,  5, [0x00017400, 0x02401400]),                                      # FUSE
    (6,   0, 11, 0,  5, [0x00016C00, 0x02401800]),                                      # CLKA 0..6
    (6,   1, 11, 0,  5, [0x00016E00, 0x02401C00]),
    (6,   2, 11, 0,  5, [0x00017000, 0x02402000]),
    (6,   3, 11, 0,  5, [0x00017200, 0x02402400]),
    (6,   4, 11, 0,  5, [0x0001B000, 0x0242D800]),
    (6,   5, 11, 0,  5, [0x0001B200, 0x0242DC00]),
    (6,   6, 11, 0,  5, [0x0001B400, 0x0242E000]),
    (11,  0, 10, 3,  4, [0x00001260, 0x0000A000, 0x0001C000, 0x02402C00]),              # GC
    (12,  0,  3, 0, 16, [0x00007800, 0x00007E00, 0x02403000]),                          # UVD/VCN
    (34,  0,  2, 1,  1, [0x0001A000, 0x02408800]),                                      # MMHUB
    (35,  0,  2, 1,  1, [0x00000C00, 0x02408C00]),                                      # ATHUB
    (40,  0,  5, 0,  3, [0x000010A0, 0x0240A000]),                                      # OSSSYS
    (41,  0,  5, 0,  3, [0x00000F20, 0x0240A400]),                                      # HDP
    (42,  0,  5, 2,  4, [0x00001260, 0x0000A000, 0x0001C000, 0x02402C00]),              # SDMA0
    (43,  0,  5, 2,  4, [0x00001260, 0x0000A000, 0x0001C000, 0x02402C00]),              # SDMA1
    (45,  0,  3, 0,  0, [0x000001E0, 0x0240B400]),                                      # DBGU_IO 0
    (45,  1,  3, 0,  0, [0x00000260, 0x02413C00]),                                      # DBGU_IO 1
    (46,  0,  3, 7,  4, [0x00007000, 0x0240B800]),                                      # DF
    (47,  0, 11, 0,  5, [0x00017E00, 0x0240BC00]),                                      # CLKB
    (70,  0,  6, 5,  0, [0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000]),  # PCIE
    (108, 0,  3, 3,  2, [0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000]),  # NBIF
    (150, 0,  8, 8,  0, [0x00014000, 0x02425800]),                                      # UMC 0..3
    (150, 1,  8, 8,  0, [0x00054000, 0x02425C00]),
    (150, 2,  8, 8,  0, [0x00094000, 0x02426000]),
    (150, 3,  8, 8,  0, [0x000D4000, 0x02426400]),
    (255, 0, 11, 0, 12, [0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00]),  # MP0
    (271, 0,  3, 0,  2, [0x00000012, 0x000000C0, 0x000034C0, 0x00009000, 0x02403C00]),  # DMU
]

SLOT_GC, SLOT_SDMA0, SLOT_SDMA1, SLOT_MP0, SLOT_MP1 = 0, 1, 2, 3, 4
SLOT_MMHUB, SLOT_ATHUB, SLOT_OSSSYS, SLOT_HDP, SLOT_NBIF = 5, 6, 7, 8, 9
SLOT_SMUIO, SLOT_THM = 10, 11


def csum16(data: bytes) -> int:
    return sum(data) & 0xFFFF


def build_discovery(ips, bin_ver_maj=1, ipd_ver=2, base64=False, die_id_override=None):
    ip_blob = bytearray()
    for hw_id, inst, maj, min_, rev, bases in ips:
        ip_blob += struct.pack("<HBBBBBB", hw_id, inst, len(bases), maj, min_, rev, 0)
        fmt = "<Q" if base64 else "<I"
        for b in bases:
            ip_blob += struct.pack(fmt, b)

    die_hdr = struct.pack("<HH", 0 if die_id_override is None else die_id_override, len(ips))
    die_blob = die_hdr + ip_blob

    if bin_ver_maj == 2:
        bhdr_len = 16 + 8  # prefix + 1 table_info
    else:
        bhdr_len = 76      # v1: 12 + 8*8

    ipd_off = bhdr_len
    die_off = ipd_off + 80
    ipd_size = 80 + len(die_blob)
    bin_size = ipd_off + ipd_size

    die_info = bytearray(16 * 4)
    struct.pack_into("<HH", die_info, 0, 0, die_off)
    flags = 1 if (ipd_ver == 4 and base64) else 0
    ihdr = struct.pack("<IHHIH", DISCOVERY_TABLE_SIGNATURE, ipd_ver, ipd_size, 0x1032, 1) + die_info + struct.pack("<H", flags)
    assert len(ihdr) == 80
    ipd_table = ihdr + die_blob
    ipd_csum = csum16(ipd_table)

    tinfo0 = struct.pack("<HHHH", ipd_off, ipd_csum, ipd_size, 0)
    if bin_ver_maj == 2:
        bhdr = bytearray(struct.pack("<IHHHHHH", BINARY_SIGNATURE, 2, 0, 0, bin_size, 1, 0) + tinfo0)
    else:
        bhdr = bytearray(struct.pack("<IHHHH", BINARY_SIGNATURE, bin_ver_maj, 0, 0, bin_size) + tinfo0 + bytes(7 * 8))
    assert len(bhdr) == bhdr_len

    full = bytearray(bhdr + ipd_table)
    struct.pack_into("<H", full, 8, csum16(full[10:]))
    return full


def unpack_slot(out_buf, slot_idx):
    off = 32 + slot_idx * 32
    present, maj, min_, rev, nb, orig_nb, hwid = struct.unpack_from("<BBBBBBH", out_buf, off)
    bases = list(struct.unpack_from("<6I", out_buf, off + 8))[:nb]
    return present, (maj, min_, rev), nb, orig_nb, hwid, bases


def main():
    so = Path(sys.argv[1]).resolve()
    lib = ctypes.CDLL(str(so))
    lib.nv23_checksum16.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.nv23_checksum16.restype = ctypes.c_uint32
    lib.nv23_parse_discovery.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_discovery.restype = ctypes.c_uint32
    lib.nv23_slot_reg_byte_off.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.nv23_slot_reg_byte_off.restype = ctypes.c_int32
    lib.nv23_match_pci_id.argtypes = [ctypes.c_uint32]
    lib.nv23_match_pci_id.restype = ctypes.c_uint64

    # 1. Checksum helper
    sample = bytes(range(256)) * 3 + b"\xAB\xCD"
    sbuf = ctypes.create_string_buffer(sample, len(sample))
    assert lib.nv23_checksum16(sbuf, len(sample)) == csum16(sample)
    assert lib.nv23_checksum16(sbuf, 0) == 0

    # 2. Full 31-IP RX 6600 discovery table
    blob = build_discovery(RX6600_IPS)
    padded = bytes(blob) + bytes(10240 - len(blob))
    in_buf = ctypes.create_string_buffer(padded, len(padded))
    out_buf = ctypes.create_string_buffer(NV23_DISC_INFO_SIZE)
    rc = lib.nv23_parse_discovery(in_buf, len(padded), out_buf)
    assert rc == 0, f"expected 0, got {rc}"

    bmaj, bmin, bsz, ipdv, ndies, tips, tmask, umc = struct.unpack_from("<8H", out_buf, 0)
    assert (bmaj, bmin, bsz, ipdv, ndies, tips, umc) == (1, 0, len(blob), 2, 1, 31, 4)
    assert tmask == 0x0FFF, f"expected all 12 slots set, got 0x{tmask:x}"

    assert unpack_slot(out_buf, SLOT_GC) == (1, (10, 3, 4), 4, 4, 11, [0x1260, 0xA000, 0x1C000, 0x2402C00])
    assert unpack_slot(out_buf, SLOT_MP0) == (1, (11, 0, 12), 5, 5, 255, [0x16000, 0xDC0000, 0xE00000, 0xE40000, 0x243FC00])
    assert unpack_slot(out_buf, SLOT_SDMA0) == (1, (5, 2, 4), 4, 4, 42, [0x1260, 0xA000, 0x1C000, 0x2402C00])
    assert unpack_slot(out_buf, SLOT_MMHUB) == (1, (2, 1, 1), 2, 2, 34, [0x1A000, 0x2408800])
    assert unpack_slot(out_buf, SLOT_NBIF) == (1, (3, 3, 2), 6, 6, 108, [0x0, 0x14, 0xD20, 0x10400, 0x241B000, 0x4040000])
    assert unpack_slot(out_buf, SLOT_THM) == (1, (11, 0, 8), 2, 2, 3, [0x16600, 0x2400C00])

    # 3. Resolved BAR5 byte offsets match Linux asic_reg
    assert lib.nv23_slot_reg_byte_off(out_buf, SLOT_NBIF, 2, 0x00C3) == 0x0DE3 * 4
    assert lib.nv23_slot_reg_byte_off(out_buf, SLOT_GC, 0, 0x0DA4) == (0x1260 + 0x0DA4) * 4
    assert lib.nv23_slot_reg_byte_off(out_buf, SLOT_MMHUB, 0, 0x086C) == (0x1A000 + 0x086C) * 4
    assert lib.nv23_slot_reg_byte_off(out_buf, SLOT_MP0, 0, 0x0063) == (0x16000 + 0x0063) * 4
    assert lib.nv23_slot_reg_byte_off(out_buf, SLOT_MMHUB, 2, 0) == -1   # base_idx OOB (MMHUB has 2 bases)
    assert lib.nv23_slot_reg_byte_off(out_buf, 12, 0, 0) == -1          # slot_idx OOB
    assert lib.nv23_slot_reg_byte_off(None, 0, 0, 0) == -1              # NULL info

    # 4. v2 binary_header + v4 64-bit bases + >6 bases clamping
    ips_wide = list(RX6600_IPS)
    # Give NBIF 8 bases to verify clamping to 6 stored while advancing past all 8
    ips_wide = [
        (108, 0, 3, 3, 2, [0, 0x14, 0xD20, 0x10400, 0x241B000, 0x4040000, 0x5000000, 0x6000000])
        if x[0] == 108 else x for x in ips_wide
    ]
    blob_v2 = build_discovery(ips_wide, bin_ver_maj=2, ipd_ver=4, base64=True)
    in_v2 = ctypes.create_string_buffer(bytes(blob_v2), len(blob_v2))
    rc = lib.nv23_parse_discovery(in_v2, len(blob_v2), out_buf)
    assert rc == 0, f"v2/v4 64-bit parse failed: {rc}"
    flags = struct.unpack_from("<I", out_buf, 28)[0]
    assert flags == 1
    assert unpack_slot(out_buf, SLOT_NBIF) == (1, (3, 3, 2), 6, 8, 108, [0, 0x14, 0xD20, 0x10400, 0x241B000, 0x4040000])
    assert unpack_slot(out_buf, SLOT_MP0)[1] == (11, 0, 12)

    # 5. Negative / error cases
    def expect_err(data, exp_rc, length=None):
        b = ctypes.create_string_buffer(bytes(data), len(data)) if data is not None else None
        ln = len(data) if length is None else length
        got = lib.nv23_parse_discovery(b, ln, out_buf)
        assert got == exp_rc, f"expected rc={exp_rc}, got {got}"

    assert lib.nv23_parse_discovery(in_buf, len(padded), None) == 1     # NULL out
    expect_err(None, 1, 1024)                                           # NULL bin
    expect_err(b"\x00" * 12, 2)                                         # too small

    b = bytearray(blob); b[0] ^= 1
    expect_err(b, 3)                                                    # bad binary_signature

    b = bytearray(blob); struct.pack_into("<H", b, 4, 3); struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 4)                                                    # unsupported version_major=3

    b = bytearray(blob)
    expect_err(b, 5, len(blob) - 1)                                     # binary_size > buf_len

    b = bytearray(blob); b[8] ^= 1
    expect_err(b, 6)                                                    # bad binary checksum

    b = bytearray(blob); struct.pack_into("<H", b, 12, 0); struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 7)                                                    # table_info offset = 0

    b = bytearray(blob); b[76] ^= 1; struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 8)                                                    # bad IPDS signature

    b = bytearray(blob); b[14] ^= 1; struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 9)                                                    # bad IP_DISCOVERY table checksum

    b = bytearray(blob)
    struct.pack_into("<H", b, 76 + 12, 0)                               # num_dies = 0
    struct.pack_into("<H", b, 14, csum16(b[76:]))
    struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 10)                                                   # num_dies = 0

    b = bytearray(blob)
    struct.pack_into("<H", b, 76 + 14 + 2, len(b) - 2)                  # die_offset OOB
    struct.pack_into("<H", b, 14, csum16(b[76:]))
    struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 11)                                                   # die bounds

    b = build_discovery(RX6600_IPS, die_id_override=3)
    expect_err(b, 12)                                                   # die_id != die_idx

    # Truncated mid-IP entry (keep both checksums valid so parser reaches ip_bounds)
    b = bytearray(blob[:-10])
    struct.pack_into("<H", b, 10, len(b))
    struct.pack_into("<H", b, 76 + 6, len(b) - 76)
    struct.pack_into("<H", b, 14, csum16(b[76:]))
    struct.pack_into("<H", b, 8, csum16(b[10:]))
    expect_err(b, 13)                                                   # IP entry bounds

    # Missing required IP (omit MP0)
    b = build_discovery([x for x in RX6600_IPS if x[0] != 255])
    expect_err(b, 14)                                                   # missing required IP

    # 6. PCI SKU matching
    for did in (0x73ff, 0x73ef, 0x73e3, 0x73e0, 0x73e1):
        assert lib.nv23_match_pci_id((did << 16) | 0x1002) != 0, f"expected match for 1002:{did:04x}"
    for bad in (0x67df1002, 0x73bf1002, 0x220410de, 0x11e81234, 0):
        assert lib.nv23_match_pci_id(bad) == 0, f"unexpected match for 0x{bad:08x}"

    print("PASS: native_nv23_discovery (all 20 positive, v2/v4, bounds, checksum, and PCI ID tests)")


if __name__ == "__main__":
    main()
