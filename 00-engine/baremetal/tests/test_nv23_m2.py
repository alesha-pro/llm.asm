"""Host ELF64 unit tests for Navi 23 M2 pure-NASM modules:
  - navi23_ucode.inc (SOS v1.3, TA v2.0, RLC v2.4, MEC v1.0, SDMA v1.0)
  - navi23_psp.inc   (1024 B psp_gfx_cmd_resp & 64 B psp_gfx_rb_frame layouts)
  - navi23_gpuvm.inc (GFX10 4-level GPUVM 4K/2M maps, conflicts, capacity, walk, GART)

Runs in CI with zero proprietary firmware blobs, and automatically runs an
additional real-firmware validation pass whenever /lib/firmware/amdgpu/
dimgrey_cavefish_*.bin[.zst] is present on the host.
"""
import ctypes
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

PTE_VALID = 1 << 0
PTE_SYSTEM = 1 << 1
PTE_SNOOPED = 1 << 2
PTE_EXEC = 1 << 4
PTE_READ = 1 << 5
PTE_WRITE = 1 << 6
PDE_PTE = 1 << 54
PTE_VRAM_RWX = PTE_VALID | PTE_READ | PTE_WRITE | PTE_EXEC
PTE_SYS_RWX = PTE_VALID | PTE_SYSTEM | PTE_SNOOPED | PTE_READ | PTE_WRITE | PTE_EXEC | (3 << 48)
PDE_SYS = PTE_VALID | PTE_SYSTEM | PTE_SNOOPED


def load_real_fw(name):
    base = Path(f"/lib/firmware/amdgpu/dimgrey_cavefish_{name}.bin")
    if base.exists():
        return base.read_bytes()
    zst = Path(f"/lib/firmware/amdgpu/dimgrey_cavefish_{name}.bin.zst")
    if zst.exists() and shutil.which("zstd"):
        return subprocess.check_output(["zstd", "-dc", os.path.realpath(str(zst))])
    return None


def main():
    so = Path(sys.argv[1]).resolve()
    lib = ctypes.CDLL(str(so))

    lib.nv23_parse_sos_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_sos_fw.restype = ctypes.c_uint32
    lib.nv23_parse_ta_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_ta_fw.restype = ctypes.c_uint32
    lib.nv23_parse_rlc_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32]
    lib.nv23_parse_rlc_fw.restype = ctypes.c_int32
    lib.nv23_parse_mec_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_mec_fw.restype = ctypes.c_int32
    lib.nv23_parse_sdma_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_sdma_fw.restype = ctypes.c_int32
    lib.nv23_parse_smc_fw.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.nv23_parse_smc_fw.restype = ctypes.c_int32

    lib.nv23_psp_build_load_toc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.nv23_psp_build_setup_tmr.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32]
    lib.nv23_psp_build_load_asd.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.nv23_psp_build_load_ip_fw.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
    lib.nv23_psp_build_autoload_rlc.argtypes = [ctypes.c_void_p]
    lib.nv23_psp_build_destroy_tmr.argtypes = [ctypes.c_void_p]
    lib.nv23_psp_build_rb_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32]

    lib.nv23_vm_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64]
    lib.nv23_vm_init.restype = ctypes.c_uint32
    lib.nv23_vm_map.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64]
    lib.nv23_vm_map.restype = ctypes.c_uint32
    lib.nv23_vm_walk.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nv23_vm_walk.restype = ctypes.c_uint32
    lib.nv23_gart_map.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.nv23_gart_map.restype = ctypes.c_uint32

    # --- 1. PSP command & ring frame builders (exact psp_gfx_if.h byte offsets) ---
    cmd = ctypes.create_string_buffer(1024)
    lib.nv23_psp_build_load_toc(cmd, 0x00000001_00100000, 1536)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x20)
    assert struct.unpack_from("<III", cmd, 28) == (0x00100000, 1, 1536)
    assert bytes(cmd[40:]) == bytes(1024 - 40)

    lib.nv23_psp_build_setup_tmr(cmd, 0x00000080_02000000, 0x00000000_02000000, 0x00600000)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x05)
    assert struct.unpack_from("<IIIIII", cmd, 28) == (0x02000000, 0x80, 0x00600000, 2, 0x02000000, 0)

    lib.nv23_psp_build_load_asd(cmd, 0x00000002_00100000, 209152)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x04)
    assert struct.unpack_from("<III", cmd, 28) == (0x00100000, 2, 209152)

    lib.nv23_psp_build_load_ip_fw(cmd, 0x00000000_00100000, 267904, 4)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x06)
    assert struct.unpack_from("<IIII", cmd, 28) == (0x00100000, 0, 267904, 4)

    lib.nv23_psp_build_autoload_rlc(cmd)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x21)
    assert bytes(cmd[12:]) == bytes(1024 - 12)

    lib.nv23_psp_build_destroy_tmr(cmd)
    assert struct.unpack_from("<III", cmd, 0) == (1024, 1, 0x07)
    assert bytes(cmd[12:]) == bytes(1024 - 12)

    frame = ctypes.create_string_buffer(64)
    lib.nv23_psp_build_rb_frame(frame, 0x00000001_00001000, 0x00000002_00002000, 7)
    assert struct.unpack_from("<IIIIII", frame, 0) == (0x00001000, 1, 1024, 0x00002000, 2, 7)
    assert bytes(frame[24:]) == bytes(40)

    # --- 2. GFX10 4-level GPUVM builder, walker, conflict/capacity rejection, GART ---
    arena = ctypes.create_string_buffer(16 * 4096)
    arena_gpu = 0x00000000_40000000
    ctx = ctypes.create_string_buffer(48)
    assert lib.nv23_vm_init(ctx, arena, arena_gpu, 16, PDE_SYS) == 1
    assert lib.nv23_vm_init(ctx, arena, arena_gpu + 1, 16, PDE_SYS) == 0  # misaligned
    assert lib.nv23_vm_init(ctx, arena, arena_gpu, 0, PDE_SYS) == 0      # 0 pages

    # Map 2 MiB VRAM leaf + 4 KiB sysmem leaf + high canonical 47-bit VA
    assert lib.nv23_vm_map(ctx, 0x00000001_00000000, 0x00400000, 21, PTE_VRAM_RWX) == 1
    assert lib.nv23_vm_map(ctx, 0x00000010_00000000, 0x88001000, 12, PTE_SYS_RWX) == 1
    assert lib.nv23_vm_map(ctx, 0x0000FF80_00200000, 0x01000000, 21, PTE_VRAM_RWX) == 1

    # Walk checks (including in-page offsets)
    out_pa = ctypes.c_uint64()
    out_fl = ctypes.c_uint64()
    out_sh = ctypes.c_uint32()

    assert lib.nv23_vm_walk(ctx, 0x00000001_00155AA0, ctypes.byref(out_pa), ctypes.byref(out_fl), ctypes.byref(out_sh)) == 1
    assert (out_pa.value, out_sh.value) == (0x00555AA0, 21)
    assert out_fl.value == (PTE_VRAM_RWX | PDE_PTE)

    assert lib.nv23_vm_walk(ctx, 0x00000010_00000ABC, ctypes.byref(out_pa), ctypes.byref(out_fl), ctypes.byref(out_sh)) == 1
    assert (out_pa.value, out_sh.value) == (0x88001ABC, 12)
    assert out_fl.value == PTE_SYS_RWX

    assert lib.nv23_vm_walk(ctx, 0x0000FF80_003FFFF0, ctypes.byref(out_pa), ctypes.byref(out_fl), ctypes.byref(out_sh)) == 1
    assert (out_pa.value, out_sh.value) == (0x011FFFF0, 21)

    # Unmapped VA -> 0
    assert lib.nv23_vm_walk(ctx, 0x00000020_00000000, ctypes.byref(out_pa), ctypes.byref(out_fl), ctypes.byref(out_sh)) == 0

    # Conflicts & invalid arguments rejected without mutating used_pages
    used_before = struct.unpack_from("<I", ctx, 20)[0]
    assert lib.nv23_vm_map(ctx, 0x00000001_00000000, 0x00600000, 21, PTE_VRAM_RWX) == 0  # duplicate 2M
    assert lib.nv23_vm_map(ctx, 0x00000001_00001000, 0x00601000, 12, PTE_VRAM_RWX) == 0  # 4K inside 2M leaf
    assert lib.nv23_vm_map(ctx, 0x00000010_00000000, 0x00800000, 21, PTE_VRAM_RWX) == 0  # 2M over existing PTB
    assert lib.nv23_vm_map(ctx, 0x00000010_00000000, 0x88002000, 12, PTE_SYS_RWX) == 0   # duplicate 4K
    assert lib.nv23_vm_map(ctx, 0x00010000_00000000, 0x00400000, 21, PTE_VRAM_RWX) == 0  # >= 48-bit VA
    assert lib.nv23_vm_map(ctx, 0x00000002_00001000, 0x00400000, 21, PTE_VRAM_RWX) == 0  # misaligned 2M VA
    assert struct.unpack_from("<I", ctx, 20)[0] == used_before

    # Capacity exhaustion leaves tables untouched (atomic dry-run)
    small_arena = ctypes.create_string_buffer(3 * 4096)
    small_ctx = ctypes.create_string_buffer(48)
    assert lib.nv23_vm_init(small_ctx, small_arena, 0x50000000, 3, PDE_SYS) == 1
    # 4K map needs PDB1+PDB0+PTB = 3 more pages (total 4 > max 3) -> must reject and keep used_pages=1
    assert lib.nv23_vm_map(small_ctx, 0x00000001_00000000, 0x1000, 12, PTE_SYS_RWX) == 0
    assert struct.unpack_from("<I", small_ctx, 20)[0] == 1
    # 2M map needs PDB1+PDB0 = 2 more pages (total 3 == max 3) -> succeeds!
    assert lib.nv23_vm_map(small_ctx, 0x00000001_00000000, 0x00200000, 21, PTE_VRAM_RWX) == 1
    assert struct.unpack_from("<I", small_ctx, 20)[0] == 3

    # Context0 flat GART map
    gart = ctypes.create_string_buffer(512 * 8)
    assert lib.nv23_gart_map(gart, 512, 0x00100000, 0x77020000, PTE_SYS_RWX) == 1
    assert struct.unpack_from("<Q", gart, 256 * 8)[0] == (0x77020000 | PTE_SYS_RWX)
    assert lib.nv23_gart_map(gart, 512, 0x00200000, 0x77020000, PTE_SYS_RWX) == 0  # OOB
    assert lib.nv23_gart_map(gart, 512, 0x00000001, 0x77020000, PTE_SYS_RWX) == 0  # misaligned

    # --- 3. Synthetic firmware container parser tests (negative + positive) ---
    sos_out = ctypes.create_string_buffer(80)
    assert lib.nv23_parse_sos_fw(None, 0, sos_out) != 0
    bad_sos = ctypes.create_string_buffer(256)
    struct.pack_into("<HH", bad_sos, 8, 1, 3)
    struct.pack_into("<I", bad_sos, 24, 256)
    struct.pack_into("<II", bad_sos, 36, 512, 512)  # exceeds 256 B file -> reject
    assert lib.nv23_parse_sos_fw(bad_sos, 256, sos_out) != 0

    ta_out = ctypes.create_string_buffer(16)
    bad_ta = ctypes.create_string_buffer(64)
    struct.pack_into("<HH", bad_ta, 8, 2, 0)
    struct.pack_into("<I", bad_ta, 24, 64)
    struct.pack_into("<I", bad_ta, 32, 1)
    struct.pack_into("<IIII", bad_ta, 36, 4, 1, 0, 16)  # type 4 (HDCP), no ASD -> err 6
    assert lib.nv23_parse_ta_fw(bad_ta, 64, ta_out) == 6
    # TA OOB descriptor offset/size -> reject
    bad_ta2 = ctypes.create_string_buffer(64)
    struct.pack_into("<HH", bad_ta2, 8, 2, 0)
    struct.pack_into("<I", bad_ta2, 24, 64)
    struct.pack_into("<I", bad_ta2, 32, 1)
    struct.pack_into("<IIII", bad_ta2, 36, 1, 1, 48, 32)  # 64 + 48 + 32 > 64 -> err 5
    assert lib.nv23_parse_ta_fw(bad_ta2, 64, ta_out) != 0
    # SOS bad header version -> err 2, truncated descriptor -> rejected
    bad_sos2 = ctypes.create_string_buffer(256)
    struct.pack_into("<HH", bad_sos2, 8, 2, 0)
    assert lib.nv23_parse_sos_fw(bad_sos2, 256, sos_out) != 0
    bad_sos3 = ctypes.create_string_buffer(256)
    struct.pack_into("<HH", bad_sos3, 8, 1, 3)
    struct.pack_into("<III", bad_sos3, 32, 1, 200, 100)  # SOS OOB
    assert lib.nv23_parse_sos_fw(bad_sos3, 256, sos_out) != 0

    # Synthetic RLC v2.4 positive + OOB checks (runs in CI without blobs)
    rlc_items = ctypes.create_string_buffer(16 * 16)
    ok_rlc = ctypes.create_string_buffer(1536)
    struct.pack_into("<IIHHHHIII", ok_rlc, 0, 1536, 244, 2, 4, 0, 0, 0x56, 256, 256)
    struct.pack_into("<II", ok_rlc, 116, 128, 512)   # RLC_V21_CNTL_SIZE/OFF
    assert lib.nv23_parse_rlc_fw(ok_rlc, 1536, rlc_items, 16) == 2
    assert struct.unpack_from("<IIII", rlc_items, 0) == (256, 256, 0x56, 8)  # RLC_G
    bad_rlc = ctypes.create_string_buffer(512)
    struct.pack_into("<IIHHHHIII", bad_rlc, 0, 512, 244, 2, 4, 0, 0, 0x56, 256, 400)  # OOB main
    assert lib.nv23_parse_rlc_fw(bad_rlc, 512, rlc_items, 16) == -1
    assert lib.nv23_parse_rlc_fw(ok_rlc, 1536, rlc_items, 0) == -1
    bad_rlc2 = ctypes.create_string_buffer(1536)
    struct.pack_into("<IIHHHHIII", bad_rlc2, 0, 1536, 244, 2, 4, 0, 0, 0x56, 256, 256)
    struct.pack_into("<II", bad_rlc2, 116, 256, 1400)  # CNTL OOB
    assert lib.nv23_parse_rlc_fw(bad_rlc2, 1536, rlc_items, 16) == -1

    # Synthetic MEC v1.0 positive (subtracts jt_size*4) + negative checks
    mec_items = ctypes.create_string_buffer(2 * 16)
    ok_mec = ctypes.create_string_buffer(1280)
    struct.pack_into("<IIHHHHIII", ok_mec, 0, 1280, 44, 1, 0, 0, 0, 0x86, 1024, 256)
    struct.pack_into("<II", ok_mec, 36, 224, 32)  # jt_off=224 dw, jt_sz=32 dw (128 B)
    assert lib.nv23_parse_mec_fw(ok_mec, 1280, mec_items) == 2
    assert struct.unpack_from("<IIII", mec_items, 0) == (256, 896, 0x86, 4)  # 1024 - 128
    assert struct.unpack_from("<IIII", mec_items, 16) == (256 + 224 * 4, 128, 0x86, 5)
    # jt_size * 4 >= ucode_size_bytes must be rejected
    bad_mec_jt = ctypes.create_string_buffer(1280)
    struct.pack_into("<IIHHHHIII", bad_mec_jt, 0, 1280, 44, 1, 0, 0, 0, 0x86, 1024, 256)
    struct.pack_into("<II", bad_mec_jt, 36, 0, 256)  # 256 * 4 == 1024 -> reject
    assert lib.nv23_parse_mec_fw(bad_mec_jt, 1280, mec_items) == -1
    # OOB jump table must be rejected
    bad_mec_oob = ctypes.create_string_buffer(1280)
    struct.pack_into("<IIHHHHIII", bad_mec_oob, 0, 1280, 44, 1, 0, 0, 0, 0x86, 1024, 256)
    struct.pack_into("<II", bad_mec_oob, 36, 250, 32)  # 256 + 1000 + 128 > 1280
    assert lib.nv23_parse_mec_fw(bad_mec_oob, 1280, mec_items) == -1

    # Synthetic SDMA v1.0 positive (keeps full ucode_size_bytes) + negative checks
    sdma_items = ctypes.create_string_buffer(2 * 16)
    ok_sdma = ctypes.create_string_buffer(1280)
    struct.pack_into("<IIHHHHIII", ok_sdma, 0, 1280, 48, 1, 0, 0, 0, 0x50, 1024, 256)
    struct.pack_into("<II", ok_sdma, 40, 224, 32)  # SDMA_V10_JT_OFFSET=40, JT_SIZE=44
    assert lib.nv23_parse_sdma_fw(ok_sdma, 1280, sdma_items) == 2
    assert struct.unpack_from("<IIII", sdma_items, 0) == (256, 1024, 0x50, 9)
    assert struct.unpack_from("<IIII", sdma_items, 16) == (256 + 224 * 4, 128, 0x50, 31)
    bad_sdma = ctypes.create_string_buffer(512)
    struct.pack_into("<IIHHHHIII", bad_sdma, 0, 512, 48, 1, 0, 0, 0, 0x50, 512, 256)  # OOB main
    assert lib.nv23_parse_sdma_fw(bad_sdma, 512, sdma_items) == -1
    bad_sdma_jt = ctypes.create_string_buffer(1280)
    struct.pack_into("<IIHHHHIII", bad_sdma_jt, 0, 1280, 48, 1, 0, 0, 0, 0x50, 1024, 256)
    struct.pack_into("<II", bad_sdma_jt, 40, 250, 32)  # OOB JT
    assert lib.nv23_parse_sdma_fw(bad_sdma_jt, 1280, sdma_items) == -1

    # --- 4. Real RX 6600 firmware verification when present on host ---
    real_checked = 0
    sos_raw = load_real_fw("sos")
    if sos_raw:
        b = ctypes.create_string_buffer(sos_raw, len(sos_raw))
        assert lib.nv23_parse_sos_fw(b, len(sos_raw), sos_out) == 0
        kdb_off, kdb_sz, _ = struct.unpack_from("<III", sos_out, 0)
        spl_off, spl_sz, _ = struct.unpack_from("<III", sos_out, 16)
        sys_off, sys_sz, _ = struct.unpack_from("<III", sos_out, 32)
        sos_off, sos_sz, _ = struct.unpack_from("<III", sos_out, 48)
        toc_off, toc_sz, _ = struct.unpack_from("<III", sos_out, 64)
        assert (sys_off, sys_sz) == (256, 120720)
        assert (sos_off, sos_sz) == (256 + 120720, 82768)
        assert (toc_off, toc_sz) == (256 + 203488, 1536)
        assert (kdb_off, kdb_sz) == (256 + 205024, 4208)
        assert (spl_off, spl_sz) == (256 + 209232, 928)
        real_checked += 1

    ta_raw = load_real_fw("ta")
    if ta_raw:
        b = ctypes.create_string_buffer(ta_raw, len(ta_raw))
        assert lib.nv23_parse_ta_fw(b, len(ta_raw), ta_out) == 0
        off, sz, ver, tp = struct.unpack_from("<IIII", ta_out, 0)
        assert (off, sz, ver, tp) == (256, 209152, 0x21000119, 1)
        real_checked += 1

    rlc_raw = load_real_fw("rlc")
    if rlc_raw:
        b = ctypes.create_string_buffer(rlc_raw, len(rlc_raw))
        items = ctypes.create_string_buffer(16 * 16)
        cnt = lib.nv23_parse_rlc_fw(b, len(rlc_raw), items, 16)
        assert cnt == 9, f"expected 9 RLC sub-blobs on Dimgrey Cavefish, got {cnt}"
        types = [struct.unpack_from("<I", items, i * 16 + 12)[0] for i in range(cnt)]
        assert types == [8, 22, 20, 21, 26, 48, 27, 28, 29], f"unexpected RLC types {types}"
        real_checked += 1

    mec_raw = load_real_fw("mec")
    if mec_raw:
        b = ctypes.create_string_buffer(mec_raw, len(mec_raw))
        items = ctypes.create_string_buffer(2 * 16)
        cnt = lib.nv23_parse_mec_fw(b, len(mec_raw), items)
        assert cnt == 2
        assert struct.unpack_from("<IIII", items, 0) == (256, 267008, 0x86, 4)
        assert struct.unpack_from("<IIII", items, 16) == (256 + 66752 * 4, 224 * 4, 0x86, 5)
        real_checked += 1

    sdma_raw = load_real_fw("sdma")
    if sdma_raw:
        b = ctypes.create_string_buffer(sdma_raw, len(sdma_raw))
        items = ctypes.create_string_buffer(2 * 16)
        cnt = lib.nv23_parse_sdma_fw(b, len(sdma_raw), items)
        assert cnt == 2
        assert struct.unpack_from("<IIII", items, 0) == (256, 33792, 0x50, 9)
        assert struct.unpack_from("<IIII", items, 16) == (256 + 8192 * 4, 128 * 4, 0x50, 31)
        real_checked += 1

    # Synthetic SMC v2.0 positive + negative parser checks
    smc_item = ctypes.create_string_buffer(16)
    bad_smc = ctypes.create_string_buffer(64)
    struct.pack_into("<HH", bad_smc, 8, 2, 0)
    struct.pack_into("<II", bad_smc, 20, 128, 256)  # OOB -> reject
    assert lib.nv23_parse_smc_fw(bad_smc, 64, smc_item) == 0
    ok_smc = ctypes.create_string_buffer(512)
    struct.pack_into("<HH", ok_smc, 8, 2, 0)
    struct.pack_into("<III", ok_smc, 16, 0x003b3200, 256, 256)
    assert lib.nv23_parse_smc_fw(ok_smc, 512, smc_item) == 1
    assert struct.unpack_from("<IIII", smc_item, 0) == (256, 256, 0x003b3200, 18)

    smc_raw = load_real_fw("smc")
    if smc_raw:
        b = ctypes.create_string_buffer(smc_raw, len(smc_raw))
        assert lib.nv23_parse_smc_fw(b, len(smc_raw), smc_item) == 1
        assert struct.unpack_from("<IIII", smc_item, 0) == (256, 242176, 0x003b3200, 18)
        real_checked += 1

    print(f"PASS: native_nv23_m2 (PSP builders, GFX10 4-level GPUVM/GART, ucode parsers; real RX6600 blobs={real_checked}/6)")


if __name__ == "__main__":
    main()
