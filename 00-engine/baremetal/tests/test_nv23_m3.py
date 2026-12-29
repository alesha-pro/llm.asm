"""Native host unit tests for AMD Navi 23 M3 pure-NASM modules.

Usage: test_nv23_m3.py build/libnv23_m3_test.so

Exercises every SysV x86-64 function in:
  - drivers/amd_navi23/navi23_sdma.inc (SDMA v5.2 COPY_LINEAR, FENCE64, wrap, WPTR)
  - drivers/amd_navi23/navi23_mec.inc  (GFX10.3 MQD, ACQUIRE_MEM, SET_SH_REG +
    DISPATCH_DIRECT Wave32, INDIRECT_BUFFER, RELEASE_MEM64, wrap, WPTR)
"""
import ctypes
import struct
import sys

SDMA_PKT_COPY_LINEAR_HDR = 0x00000001
SDMA_PKT_FENCE_UC_HDR = 0x00030005

PM4_PKT3 = lambda op, cnt: 0xC0000000 | ((cnt & 0x3FFF) << 16) | ((op & 0xFF) << 8)
PM4_PKT3_COMPUTE = lambda op, cnt: 0xC0000002 | ((cnt & 0x3FFF) << 16) | ((op & 0xFF) << 8)
PM4_OP_DISPATCH_DIRECT = 0x15
PM4_OP_INDIRECT_BUFFER = 0x3F
PM4_OP_RELEASE_MEM = 0x49
PM4_OP_ACQUIRE_MEM = 0x58
PM4_OP_SET_SH_REG = 0x76
PM4_GCR_CNTL_FULL_FLUSH = (1 << 15) | (1 << 14) | (1 << 9) | (1 << 8) | (1 << 7) | (1 << 5) | (1 << 4) | (1 << 0)
PM4_RELMEM_DW1_CS_FLUSH = (3 << 25) | (1 << 22) | (1 << 21) | (1 << 13) | (1 << 12) | (5 << 8) | 0x14
PM4_RELMEM_DW2_DATA64 = 2 << 29
COMPUTE_INITIATOR_WAVE32 = 0x00008005


class RingDesc(ctypes.Structure):
    _fields_ = [
        ("ring_cpu", ctypes.c_uint64),
        ("ring_gpu", ctypes.c_uint64),
        ("rptr_gpu", ctypes.c_uint64),
        ("wptr_cpu", ctypes.c_uint64),
        ("wptr_gpu", ctypes.c_uint64),
        ("ring_dw_mask", ctypes.c_uint32),
        ("doorbell_idx", ctypes.c_uint32),
        ("wptr_dw", ctypes.c_uint64),
    ]


class MqdParams(ctypes.Structure):
    _fields_ = [
        ("mqd_gpu", ctypes.c_uint64),
        ("pq_gpu", ctypes.c_uint64),
        ("eop_gpu", ctypes.c_uint64),
        ("rptr_gpu", ctypes.c_uint64),
        ("wptr_gpu", ctypes.c_uint64),
        ("pq_size", ctypes.c_uint32),
        ("eop_size", ctypes.c_uint32),
        ("doorbell_idx", ctypes.c_uint32),
        ("vmid", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class DispatchParams(ctypes.Structure):
    _fields_ = [
        ("code_va", ctypes.c_uint64),
        ("kernarg_va", ctypes.c_uint64),
        ("rsrc1", ctypes.c_uint32),
        ("rsrc2", ctypes.c_uint32),
        ("rsrc3", ctypes.c_uint32),
        ("initiator", ctypes.c_uint32),
        ("dim_x", ctypes.c_uint32),
        ("dim_y", ctypes.c_uint32),
        ("dim_z", ctypes.c_uint32),
        ("num_thread_x", ctypes.c_uint32),
        ("num_thread_y", ctypes.c_uint32),
        ("num_thread_z", ctypes.c_uint32),
        ("gc_base0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.nv23_sdma_emit_nop.argtypes = [ctypes.POINTER(RingDesc), ctypes.c_uint32]
    lib.nv23_sdma_emit_copy_linear.argtypes = [
        ctypes.POINTER(RingDesc), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32
    ]
    lib.nv23_sdma_emit_copy_linear.restype = ctypes.c_int32
    lib.nv23_sdma_emit_fence64.argtypes = [
        ctypes.POINTER(RingDesc), ctypes.c_uint64, ctypes.c_uint64
    ]
    lib.nv23_sdma_emit_fence64.restype = ctypes.c_int32
    lib.nv23_sdma_commit_wptr.argtypes = [ctypes.POINTER(RingDesc)]
    lib.nv23_sdma_commit_wptr.restype = ctypes.c_uint64

    lib.nv23_mqd_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(MqdParams)]
    lib.nv23_mqd_init.restype = ctypes.c_int32
    lib.nv23_pm4_emit_acquire_mem.argtypes = [ctypes.c_void_p]
    lib.nv23_pm4_emit_acquire_mem.restype = ctypes.c_int32
    lib.nv23_pm4_fill_dispatch.argtypes = [ctypes.c_void_p, ctypes.POINTER(DispatchParams)]
    lib.nv23_pm4_fill_dispatch.restype = ctypes.c_int32
    lib.nv23_pm4_emit_release_mem64.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.nv23_pm4_emit_release_mem64.restype = ctypes.c_int32
    lib.nv23_mec_ring_emit_ib.argtypes = [
        ctypes.POINTER(RingDesc), ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32
    ]
    lib.nv23_mec_ring_emit_ib.restype = ctypes.c_int32
    lib.nv23_mec_ring_emit_release_mem64.argtypes = [
        ctypes.POINTER(RingDesc), ctypes.c_uint64, ctypes.c_uint64
    ]
    lib.nv23_mec_ring_emit_release_mem64.restype = ctypes.c_int32
    lib.nv23_mec_commit_wptr.argtypes = [ctypes.POINTER(RingDesc)]
    lib.nv23_mec_commit_wptr.restype = ctypes.c_uint64
    return lib


def test_sdma(lib):
    ring_buf = (ctypes.c_uint32 * 16)(*([0xAAAAAAAA] * 16))
    wptr_slot = ctypes.c_uint64(0)
    rd = RingDesc(
        ring_cpu=ctypes.addressof(ring_buf),
        ring_gpu=0x5000,
        rptr_gpu=0x6000,
        wptr_cpu=ctypes.addressof(wptr_slot),
        wptr_gpu=0x6040,
        ring_dw_mask=15,
        doorbell_idx=0x200,
        wptr_dw=12,  # start near end of 16-dw ring to force wraparound!
    )

    # Validation checks
    assert lib.nv23_sdma_emit_copy_linear(ctypes.byref(rd), 0x1000, 0x2000, 0) == -1
    assert lib.nv23_sdma_emit_copy_linear(ctypes.byref(rd), 0x1000, 0x2000, 0x400000) == -1
    assert lib.nv23_sdma_emit_fence64(ctypes.byref(rd), 0x6082, 0x1234) == -1
    assert rd.wptr_dw == 12

    # Emit COPY_LINEAR across wrap boundary (dwords 12..15, 0..2)
    src = 0x00000080_03000000
    dst = 0x00000000_00008000
    assert lib.nv23_sdma_emit_copy_linear(ctypes.byref(rd), src, dst, 4096) == 0
    assert rd.wptr_dw == 19
    got = [ring_buf[(12 + i) & 15] for i in range(7)]
    assert got == [
        SDMA_PKT_COPY_LINEAR_HDR,
        4095,
        0,
        src & 0xFFFFFFFF,
        src >> 32,
        dst & 0xFFFFFFFF,
        dst >> 32,
    ], f"unexpected SDMA copy packet: {[hex(x) for x in got]}"

    # Emit 64-bit fence (8 dwords)
    fva = 0x00000001_00006080
    seq = 0x00005344_4D410001
    assert lib.nv23_sdma_emit_fence64(ctypes.byref(rd), fva, seq) == 0
    assert rd.wptr_dw == 27
    fgot = [ring_buf[(19 + i) & 15] for i in range(8)]
    assert fgot == [
        SDMA_PKT_FENCE_UC_HDR, fva & 0xFFFFFFFF, fva >> 32, seq & 0xFFFFFFFF,
        SDMA_PKT_FENCE_UC_HDR, (fva + 4) & 0xFFFFFFFF, (fva + 4) >> 32, seq >> 32,
    ]

    # Emit 2 NOPs and commit WPTR (must be in BYTES = wptr_dw * 4!)
    lib.nv23_sdma_emit_nop(ctypes.byref(rd), 2)
    assert rd.wptr_dw == 29
    assert ring_buf[27 & 15] == 0 and ring_buf[28 & 15] == 0
    wbytes = lib.nv23_sdma_commit_wptr(ctypes.byref(rd))
    assert wbytes == 29 * 4 and wptr_slot.value == 29 * 4


def test_mqd(lib):
    mqd = (ctypes.c_uint8 * 2048)(*([0xFF] * 2048))
    p = MqdParams(
        mqd_gpu=0x00000001_00009000,
        pq_gpu=0x00000002_0000A000,
        eop_gpu=0x00000003_0000B000,
        rptr_gpu=0x00000004_0000C000,
        wptr_gpu=0x00000005_0000C040,
        pq_size=4096,
        eop_size=4096,
        doorbell_idx=0x006,
        vmid=0,
        flags=1,
    )
    assert lib.nv23_mqd_init(mqd, ctypes.byref(p)) == 0
    dw = struct.unpack("<512I", bytes(mqd))
    assert dw[0] == 0xC0310800
    assert dw[11] == 1
    assert dw[23] == 0xFFFFFFFF and dw[24] == 0xFFFFFFFF
    assert dw[26] == 0xFFFFFFFF and dw[27] == 0xFFFFFFFF
    assert dw[32] == 3
    assert dw[128] == 0x00009000 and dw[129] == 0x00000001
    assert dw[130] == 1  # cp_hqd_active
    assert dw[131] == 0  # vmid
    assert dw[132] == (0x53 << 8)
    assert dw[136] == ((p.pq_gpu >> 8) & 0xFFFFFFFF)
    assert dw[137] == ((p.pq_gpu >> 40) & 0xFFFFFFFF)
    assert dw[139] == 0x0000C000 and dw[140] == 0x0004
    assert dw[141] == 0x0000C040 and dw[142] == 0x0005
    assert dw[143] == ((0x006 << 2) | (1 << 30))
    # PQ_CONTROL: QUEUE_SIZE=9 (log2(1024)-1) | RPTR_BLK=9<<8 | UNORD | PRIV | KMD
    assert dw[145] == (9 | (9 << 8) | (1 << 28) | (1 << 30) | (1 << 31))
    assert dw[162] == 0  # cp_mqd_control vmid=0
    assert dw[165] == ((p.eop_gpu >> 8) & 0xFFFFFFFF)
    assert dw[166] == ((p.eop_gpu >> 40) & 0xFFFFFFFF)
    assert dw[167] == 9  # EOP_SIZE = log2(1024)-1
    assert dw[182] == 0 and dw[183] == 0

    # Invalid MQD parameters must fail cleanly
    for field, bad_val in [("pq_gpu", 0xA080), ("eop_gpu", 0xB010), ("pq_size", 3000), ("vmid", 16)]:
        bad = MqdParams.from_buffer_copy(p)
        setattr(bad, field, bad_val)
        assert lib.nv23_mqd_init(mqd, ctypes.byref(bad)) == -1, f"expected reject for {field}={bad_val}"


def test_pm4_and_mec_ring(lib):
    ib = (ctypes.c_uint32 * 64)()

    # ACQUIRE_MEM (8 dw)
    n_acq = lib.nv23_pm4_emit_acquire_mem(ib)
    assert n_acq == 8
    assert list(ib[:8]) == [
        PM4_PKT3(PM4_OP_ACQUIRE_MEM, 6),
        0, 0xFFFFFFFF, 0x00FFFFFF, 0, 0, 0x0A, PM4_GCR_CNTL_FULL_FLUSH,
    ]

    # DISPATCH (36 dw) with default gc_base0 = 0x1260
    dp = DispatchParams(
        code_va=0x00000001_00180000,
        kernarg_va=0x00000002_0000E000,
        rsrc1=0xE0AC0000,
        rsrc2=0x00000084,
        rsrc3=0,
        initiator=COMPUTE_INITIATOR_WAVE32,
        dim_x=4, dim_y=1, dim_z=1,
        num_thread_x=256, num_thread_y=1, num_thread_z=1,
        gc_base0=0,
    )
    n_disp = lib.nv23_pm4_fill_dispatch(ctypes.byref(ib, n_acq * 4), ctypes.byref(dp))
    assert n_disp == 36
    d = list(ib[8:8 + 36])
    # PGM_LO/HI: sh_reg = (0x1260 + 0x1bac) - 0x2c00 = 0x020c
    assert d[0:4] == [
        PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2), 0x020C,
        (dp.code_va >> 8) & 0xFFFFFFFF, dp.code_va >> 40,
    ]
    # RSRC1/2: sh_reg = 0x0212
    assert d[4:8] == [PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2), 0x0212, 0xE0AC0000, 0x00000084]
    # RSRC3: sh_reg = 0x0228
    assert d[8:11] == [PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 1), 0x0228, 0]
    # RESOURCE_LIMITS..SE3: sh_reg = 0x0215
    assert d[11:19] == [
        PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 6), 0x0215,
        0, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0xFFFFFFFF,
    ]
    # START_X..NUM_THREAD_Z: sh_reg = 0x0204
    assert d[19:27] == [PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 6), 0x0204, 0, 0, 0, 256, 1, 1]
    # USER_DATA_0..1: sh_reg = 0x0240
    assert d[27:31] == [
        PM4_PKT3_COMPUTE(PM4_OP_SET_SH_REG, 2), 0x0240,
        dp.kernarg_va & 0xFFFFFFFF, dp.kernarg_va >> 32,
    ]
    # DISPATCH_DIRECT
    assert d[31:36] == [PM4_PKT3_COMPUTE(PM4_OP_DISPATCH_DIRECT, 3), 4, 1, 1, COMPUTE_INITIATOR_WAVE32]

    # Custom gc_base0 shifts SH register indices cleanly
    dp2 = DispatchParams.from_buffer_copy(dp)
    dp2.gc_base0 = 0x1360
    assert lib.nv23_pm4_fill_dispatch(ib, ctypes.byref(dp2)) == 36
    assert ib[1] == 0x030C

    # Validation rejects misaligned code_va or zero dimensions
    for field, bad_val in [("code_va", 0x180080), ("dim_x", 0), ("num_thread_x", 0)]:
        bad = DispatchParams.from_buffer_copy(dp)
        setattr(bad, field, bad_val)
        assert lib.nv23_pm4_fill_dispatch(ib, ctypes.byref(bad)) == -1

    # Standalone RELEASE_MEM64
    fva = 0x00000001_0000C080
    seq = 0x00004D45_43000002
    assert lib.nv23_pm4_emit_release_mem64(ib, fva + 4, seq) == -1  # must be 8B aligned
    assert lib.nv23_pm4_emit_release_mem64(ib, fva, seq) == 8
    assert list(ib[:8]) == [
        PM4_PKT3(PM4_OP_RELEASE_MEM, 6),
        PM4_RELMEM_DW1_CS_FLUSH,
        PM4_RELMEM_DW2_DATA64,
        fva & 0xFFFFFFFF, fva >> 32,
        seq & 0xFFFFFFFF, seq >> 32,
        0,
    ]

    # MEC ring wraparound IB + RELEASE_MEM64 + WPTR commit (in DWORDS!)
    pq = (ctypes.c_uint32 * 16)(*([0] * 16))
    wptr_slot = ctypes.c_uint64(0)
    mr = RingDesc(
        ring_cpu=ctypes.addressof(pq),
        ring_gpu=0xA000,
        rptr_gpu=0xC000,
        wptr_cpu=ctypes.addressof(wptr_slot),
        wptr_gpu=0xC040,
        ring_dw_mask=15,
        doorbell_idx=0x006,
        wptr_dw=14,
    )
    assert lib.nv23_mec_ring_emit_ib(ctypes.byref(mr), 0xD002, 44, 0) == -1
    assert lib.nv23_mec_ring_emit_ib(ctypes.byref(mr), 0xD000, 0, 0) == -1
    assert lib.nv23_mec_ring_emit_ib(ctypes.byref(mr), 0xD000, 44, 16) == -1
    assert lib.nv23_mec_ring_emit_ib(ctypes.byref(mr), 0x00000001_0000D000, 44, 1) == 0
    assert mr.wptr_dw == 18
    assert [pq[(14 + i) & 15] for i in range(4)] == [
        PM4_PKT3(PM4_OP_INDIRECT_BUFFER, 2),
        0x0000D000, 0x00000001, 44 | (1 << 23) | (1 << 24),
    ]
    assert lib.nv23_mec_ring_emit_release_mem64(ctypes.byref(mr), fva, seq) == 0
    assert mr.wptr_dw == 26
    assert [pq[(18 + i) & 15] for i in range(8)] == list(ib[:8])
    wdw = lib.nv23_mec_commit_wptr(ctypes.byref(mr))
    assert wdw == 26 and wptr_slot.value == 26


def main():
    if len(sys.argv) < 2:
        print("usage: test_nv23_m3.py LIB", file=sys.stderr)
        sys.exit(2)
    lib = load_lib(sys.argv[1])
    for name, fn in [
        ("sdma_v5_2_ring_packets", test_sdma),
        ("gfx10_3_compute_mqd", test_mqd),
        ("gfx10_3_pm4_and_mec_ring", test_pm4_and_mec_ring),
    ]:
        fn(lib)
        print(f"PASS {name}")
    print("PASS: all Navi 23 M3 native unit tests passed")


if __name__ == "__main__":
    main()
