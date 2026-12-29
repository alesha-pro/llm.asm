// ============================================================================
// channel.S - Compact pure AArch64 NVRM bring-up for GB10 (Linux arm64)
//
// Derived from the repository's
// 00-engine/kernels/sm86/dense/nvrm.asm, nvrm_consts.inc, and
// 00-engine/PORTING_SM120.md. Repository license: MITNC-1.0 (see LICENSE).
//
// Scope:
//   - Unprivileged own-process NVRM + UVM initialization.
//   - SYS memory only, 4 KiB pages, low (<1 TiB) reserved user/GPU VAs.
//   - One compute GPFIFO channel (0xC56F) with CEC0 compute class and C661
//     BAR1 usermode doorbell (+0x90).
//   - No copy engine, no work submission, no perf boost/cache-flush/settings.
//   - Driver assumption: Linux arm64 580.178.04 uses the R580 368-byte
//     NV_CHANNEL_ALLOC_PARAMS layout and the upstream ioctl/class IDs.
//   - Static PCI card-info assumption: 72-byte entries with vendor_id
//     (u16) at +12 and device_id (u16) at +14. Only vendor 10de/device
//     2e12 (GB10) cards are eligible; stage 8 fails if none match.
//   - All calls fail closed; bounded loops only.
//
// Exports:
//   gb_open() -> x0 = CPU/GPU-same-VA 4 MiB coherent SYS staging base, or 0;
//                w1 = 0 on success, nonzero failing stage on error.
//   gb_fifo (u64), gb_put (u64), gb_doorbell (u64), gb_token (u32).
// ============================================================================

.equ SYS_close,                57
.equ SYS_ioctl,                29
.equ SYS_mmap,                 222
.equ SYS_munmap,               215
.equ SYS_openat,               56

.equ AT_FDCWD,                 -100
.equ O_RDWR_CLOEXEC,           0x80002
.equ PROT_RW,                  3
.equ MAP_SHARED,               1
.equ MAP_PRIVATE,              2
.equ MAP_FIXED,                0x10
.equ MAP_ANONYMOUS,            0x20
.equ MAP_NORESERVE,            0x4000
.equ MAP_PRIV_ANON_NORESERVE,  0x4022

.equ IOCTL_NV_CARD_INFO,           0xd20046c8
.equ IOCTL_NV_REGISTER_FD,         0xc00446c9
.equ IOCTL_NV_RM_CONTROL,          0xc020462a
.equ IOCTL_NV_RM_ALLOC,            0xc020462b
.equ IOCTL_NV_RM_MAP_MEMORY,       0xc038464e
.equ IOCTL_NV_RM_MAP_MEMORY_DMA,   0xc0404657

.equ IOCTL_UVM_INITIALIZE,             0x30000001
.equ IOCTL_UVM_MM_INITIALIZE,          0x0000004b
.equ IOCTL_UVM_REGISTER_GPU,           0x00000025
.equ IOCTL_UVM_REGISTER_GPU_VASPACE,   0x00000019
.equ IOCTL_UVM_REGISTER_CHANNEL,       0x0000001b
.equ IOCTL_UVM_CREATE_EXTERNAL_RANGE,  0x00000049
.equ IOCTL_UVM_MAP_EXTERNAL_ALLOCATION,0x00000021

.equ NV01_ROOT_CLIENT,          0x00000041
.equ NV01_DEVICE_0,             0x00000080
.equ NV20_SUBDEVICE_0,          0x00002080
.equ NV01_MEMORY_VIRTUAL,       0x00000070
.equ NV01_MEMORY_SYSTEM,        0x0000003e
.equ FERMI_VASPACE_A,           0x000090f1
.equ FERMI_CONTEXT_SHARE_A,     0x00009067
.equ KEPLER_CHANNEL_GROUP_A,    0x0000a06c
.equ HOPPER_USERMODE_A,         0x0000c661
.equ AMPERE_CHANNEL_GPFIFO_A,   0x0000c56f
.equ BLACKWELL_COMPUTE_B,       0x0000cec0

.equ NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,          0x00000205
.equ NV2080_CTRL_CMD_GPU_GET_GID_INFO,            0x2080014a
.equ NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,             0xa06c0101
.equ NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,0xc36f0108

.equ CARDINFO_SIZE,        72
.equ CARDINFO_VALID,       0
.equ CARDINFO_PCI_DOMAIN,  4
.equ CARDINFO_PCI_BUS,     8
.equ CARDINFO_VENDOR_ID,   12
.equ CARDINFO_DEVICE_ID,   14
.equ CARDINFO_GPU_ID,      16
.equ CARDINFO_MINOR,       56
.equ CARDINFO_BUF_SIZE,    4608

.equ NVOS21_SIZE,     32
.equ NVOS21_HROOT,    0
.equ NVOS21_HPARENT,  4
.equ NVOS21_HNEW,     8
.equ NVOS21_HCLASS,   12
.equ NVOS21_PPARMS,   16
.equ NVOS21_PARMSSIZE,24
.equ NVOS21_STATUS,   28

.equ NVOS54_SIZE,     32
.equ NVOS54_HCLIENT,  0
.equ NVOS54_HOBJECT,  4
.equ NVOS54_CMD,      8
.equ NVOS54_FLAGS,    12
.equ NVOS54_PARAMS,   16
.equ NVOS54_PARAMSSIZE,24
.equ NVOS54_STATUS,   28

.equ NVOS33FD_SIZE,   56
.equ NVOS33_HCLIENT,  0
.equ NVOS33_HDEVICE,  4
.equ NVOS33_HMEMORY,  8
.equ NVOS33_OFFSET,   16
.equ NVOS33_LENGTH,   24
.equ NVOS33_STATUS,   40
.equ NVOS33_FLAGS,    44
.equ NVOS33_FD,       48

.equ NVOS46_SIZE,     64
.equ NVOS46_HCLIENT,  0
.equ NVOS46_HDEVICE,  4
.equ NVOS46_HDMA,     8
.equ NVOS46_HMEMORY,  12
.equ NVOS46_OFFSET,   16
.equ NVOS46_LENGTH,   24
.equ NVOS46_FLAGS,    32
.equ NVOS46_DMAOFFSET,48
.equ NVOS46_STATUS,   56
.equ NVOS46_FLAGS_MAP,0x00008110

.ifdef GB_RESIDENT
// Read-only OS-descriptor mapping constants for R580.178.04. Numeric ABI
// definitions only (no driver source): NVOS02 layout from nvos.h;
// NV_ESC_RM_ALLOC_MEMORY 0x27 from nv_escape.h, encoded as _IOWR('F',0x27,56).
.equ IOCTL_NV_RM_ALLOC_MEMORY,        0xc0384627
.equ NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, 0x00000071
.equ NVOS02_SIZE,        56
.equ NVOS02_HROOT,       0
.equ NVOS02_HPARENT,     4
.equ NVOS02_HNEW,        8
.equ NVOS02_HCLASS,      12
.equ NVOS02_FLAGS,       16
.equ NVOS02_PMEMORY,     24
.equ NVOS02_LIMIT,       32
.equ NVOS02_STATUS,      40
.equ NVOS02_FD,          48
// NVOS02 flags 0x40641010: MAPPING_NO_MAP 1<<30, DEVICE_READ_ONLY 1<<22,
// USER_READ_ONLY 1<<21, GPU_CACHEABLE_YES 1<<18, CACHED 1<<12,
// NONCONTIGUOUS 1<<4.
.equ NVOS02_FLAGS_RO,    0x40641010
// Handle written to NVOS02 hNew and reused as hMemory.
.equ OS_DESCRIPTOR_HANDLE, 0x06000001
// NVOS46_FLAGS_MAP (0x8110: 4KB page 1<<8, snoop 1<<4, offset fixed 1<<15)
// plus read-only access bit 0.
.equ NVOS46_FLAGS_MAP_RO, 0x00008111
// UVM external allocation memory type 3 (read-only).
.equ UVM_MAPEXT_MTYPE_RO, 3
.equ GB_MAP_CHUNK,       0x04000000
.endif

.equ NV0080_SIZE,         56
.equ NV0080_DEVICE_ID,    0
.equ NV0080_HCLIENT_SHARE,4
.equ NV0080_VA_MODE,      48
.equ NV2080_SIZE,         4

.equ NVMEMVIRT_SIZE,      24
.equ NVMEMVIRT_OFFSET,    0
.equ NVMEMVIRT_LIMIT,     8
.equ NVMEMVIRT_HVASPACE,  16

.equ NVVASPACE_SIZE,      56
.equ NVVASPACE_INDEX,     0
.equ NVVASPACE_FLAGS,     4
.equ NVVASPACE_VASIZE,    8
.equ NVVASPACE_VABASE,    40

.equ NVMEMALLOC_SIZE,     128
.equ NVMEMALLOC_OWNER,    0
.equ NVMEMALLOC_TYPE,     4
.equ NVMEMALLOC_FLAGS,    8
.equ NVMEMALLOC_ATTR,     24
.equ NVMEMALLOC_ATTR2,    28
.equ NVMEMALLOC_FORMAT,   32
.equ NVMEMALLOC_MEMSIZE,  64
.equ NVMEMALLOC_ALIGN,    72
.equ NVMEMALLOC_OFFSET,   80
.equ NVMEMALLOC_LIMIT,    88

.equ NVCHGRP_SIZE,        20
.equ NVCHGRP_ENGINETYPE,  12
.equ NVCTXSHARE_SIZE,     12
.equ NVCTXSHARE_HVASPACE, 0
.equ NVCTXSHARE_FLAGS,    4

.equ NVCHAN_R595_SIZE,        368
.equ NVCHAN_HOBJ_ERR,         0
.equ NVCHAN_HOBJ_BUF,         4
.equ NVCHAN_GPFIFO_OFF,       8
.equ NVCHAN_GPFIFO_ENT,       16
.equ NVCHAN_HCTXSHARE,        24
.equ NVCHAN_R595_HUSERD_MEM,  32
.equ NVCHAN_R595_USERD_OFF,   64

.equ CTRL_IDINFO_SIZE,    32
.equ CTRL_IDINFO_GPUID,   0
.equ CTRL_IDINFO_DEVINST, 8
.equ CTRL_GID_SIZE,       268
.equ CTRL_GID_INDEX,      0
.equ CTRL_GID_FLAGS,      4
.equ CTRL_GID_LENGTH,     8
.equ CTRL_GID_DATA,       12
.equ CTRL_SCHED_ACTUAL_SIZE,3
.equ CTRL_TOKEN_SIZE,     4

.equ UVM_INIT_SIZE,       16
.equ UVM_INIT_FLAGS,      0
.equ UVM_INIT_STATUS,     8
.equ UVM_MM_INIT_SIZE,    8
.equ UVM_MM_INIT_FD,      0
.equ UVM_MM_INIT_STATUS,  4
.equ UVM_REGGPU_SIZE,     40
.equ UVM_REGGPU_UUID,     0
.equ UVM_REGGPU_RMFD,     24
.equ UVM_REGGPU_STATUS,   36
.equ UVM_REGVA_SIZE,      32
.equ UVM_REGVA_UUID,      0
.equ UVM_REGVA_RMFD,      16
.equ UVM_REGVA_HCLIENT,   20
.equ UVM_REGVA_HVASPACE,  24
.equ UVM_REGVA_STATUS,    28
.equ UVM_REGCH_SIZE,      56
.equ UVM_REGCH_UUID,      0
.equ UVM_REGCH_RMFD,      16
.equ UVM_REGCH_HCLIENT,   20
.equ UVM_REGCH_HCHAN,     24
.equ UVM_REGCH_BASE,      32
.equ UVM_REGCH_LENGTH,    40
.equ UVM_REGCH_STATUS,    48
.equ UVM_EXTRANGE_SIZE,   24
.equ UVM_EXTRANGE_BASE,   0
.equ UVM_EXTRANGE_LENGTH, 8
.equ UVM_EXTRANGE_STATUS, 16
.equ UVM_MAPEXT_SIZE,     9264
.equ UVM_MAPEXT_BASE,     0
.equ UVM_MAPEXT_LENGTH,   8
.equ UVM_MAPEXT_ATTRS,    24
.equ UVM_MAPEXT_ATTR_MTYPE,40
.ifdef GB_RESIDENT
.equ UVM_MAPEXT_ATTR_CACHING,UVM_MAPEXT_ATTRS + 20
.equ UVM_CACHING_FORCECACHED,2
.endif
.equ UVM_MAPEXT_ATTR_CNT, 9240
.equ UVM_MAPEXT_RMFD,     9248
.equ UVM_MAPEXT_HCLIENT,  9252
.equ UVM_MAPEXT_HMEMORY,  9256
.equ UVM_MAPEXT_STATUS,   9260

.equ VASPACE_FLAGS_UVM,    0x48
.equ CTXSHARE_FLAGS_ASYNC, 1
.equ ENGINE_TYPE_GRAPHICS, 1
.equ NVOS32_TYPE_NOTIFIER, 13
.equ NVOS32_FL_SYSMEM,     0x0000c101
.equ NVOS32_ATTR_SYSMEM_4K,0x1a000000
.equ NVOS32_ATTR_COHERENT, 0x20000000
.equ NVOS32_ATTR2_SYSMEM_4K,0x00000009

.equ GPFIFO_NUM_ENTRIES,  0x10000
.equ GPFIFO_COMP_USERD,   0x080000
.equ GPFIFO_BUF_SIZE,     0x100000
.equ USERD_GPPUT,         140
.equ USERMODE_DOORBELL_OFF,0x90

.macro LEA reg, sym
    adrp \reg, \sym
    add  \reg, \reg, :lo12:\sym
.endm

.macro GB_CHECK_NEG reg, code
    cmp \reg, #0
    b.ge .Lgb_ok_\@
    mov x0, #0
    mov w1, #\code
    b .Lgb_done
.Lgb_ok_\@:
.endm

.macro GB_CHECK_OKW reg, code
    cbz \reg, .Lgb_ok_\@
    mov x0, #0
    mov w1, #\code
    b .Lgb_done
.Lgb_ok_\@:
.endm

.macro GB_REQUIRE_NZ reg, code
    cbnz \reg, .Lgb_ok_\@
    mov x0, #0
    mov w1, #\code
    b .Lgb_done
.Lgb_ok_\@:
.endm

.macro GB_CHECK_STATUS ptrreg, off, code
    ldr w9, [\ptrreg, #\off]
    cbz w9, .Lgb_ok_\@
    mov x0, #0
    mov w1, #\code
    b .Lgb_done
.Lgb_ok_\@:
.endm

.section .rodata
str_dev_ctl: .asciz "/dev/nvidiactl"
str_dev_uvm: .asciz "/dev/nvidia-uvm"
str_dev_pfx: .ascii "/dev/nvidia"

.bss
.balign 8
.globl gb_fifo
.type gb_fifo, %object
.size gb_fifo, 8
gb_fifo:            .space 8
.globl gb_put
.type gb_put, %object
.size gb_put, 8
gb_put:             .space 8
.globl gb_doorbell
.type gb_doorbell, %object
.size gb_doorbell, 8
gb_doorbell:        .space 8
.globl gb_token
.type gb_token, %object
.size gb_token, 4
gb_token:           .space 4

.balign 8
gb_fd_ctl:          .space 4
gb_fd_uvm:          .space 4
gb_fd_uvm2:         .space 4
gb_fd_dev:          .space 4
gb_hroot:           .space 4
gb_hdevice:         .space 4
gb_hsubdev:         .space 4
gb_hvirtmem:        .space 4
gb_hvaspace:        .space 4
gb_hchgrp:          .space 4
gb_hctxshare:       .space 4
gb_husermode:       .space 4
gb_hcomp:           .space 4
gb_hchannel:        .space 4
gb_hgpfifo:         .space 4
gb_hnotifier:       .space 4
gb_hstaging:        .space 4
gb_gpu_id:          .space 4
gb_dev_inst:        .space 4
gb_open_done:       .space 4
gb_token_val:       .space 4
.balign 8
gb_gpfifo_va:       .space 8
gb_staging_va:      .space 8
gb_mmio_doorbell:   .space 8
gb_low_next:        .space 8
gb_uuid:            .space 16
gb_dev_path:        .space 32
.balign 16
gb_chan:            .space 368
gb_tmp:             .space 512
.balign 16
gb_card_info:       .space 4608
.balign 16
gb_mapext:          .space 9264

.text
.balign 4

// zero_mem(x0=ptr, x1=bytes)
zero_mem:
    cbz x1, .Lzm_done
    lsr x2, x1, #4
    cbz x2, .Lzm_tail
.Lzm_16:
    stp xzr, xzr, [x0], #16
    subs x2, x2, #1
    b.ne .Lzm_16
.Lzm_tail:
    and x1, x1, #15
    cbz x1, .Lzm_done
.Lzm_byte:
    strb wzr, [x0], #1
    subs x1, x1, #1
    b.ne .Lzm_byte
.Lzm_done:
    ret

// open_rw(x0=path) -> x0=fd or negative errno
open_rw:
    mov x1, x0
    movn x0, #99
    movz x2, #0x8, lsl #16
    orr x2, x2, #2
    mov x3, xzr
    mov x8, #SYS_openat
    svc #0
    ret

// do_ioctl(x0=fd, x1=request, x2=arg) -> x0=result
do_ioctl:
    mov x8, #SYS_ioctl
    svc #0
    ret

// close_fd(x0=fd)
close_fd:
    mov x8, #SYS_close
    svc #0
    ret

// rm_alloc(x0=hParent, w1=hClass, x2=pParams, w3=paramsSize, w4=hRoot)
// -> w0=hNew, 0 on failure
rm_alloc:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    add x9, sp, #16
    str w4, [x9, #NVOS21_HROOT]
    str w0, [x9, #NVOS21_HPARENT]
    str wzr, [x9, #NVOS21_HNEW]
    str w1, [x9, #NVOS21_HCLASS]
    str x2, [x9, #NVOS21_PPARMS]
    str w3, [x9, #NVOS21_PARMSSIZE]
    str wzr, [x9, #NVOS21_STATUS]
    LEA x3, gb_fd_ctl
    ldr w0, [x3]
    ldr w1, =IOCTL_NV_RM_ALLOC
    add x2, sp, #16
    bl do_ioctl
    cmp x0, #0
    b.lt .Lrmalloc_fail
    add x9, sp, #16
    ldr w1, [x9, #NVOS21_STATUS]
    cbnz w1, .Lrmalloc_fail
    ldr w0, [x9, #NVOS21_HNEW]
    b .Lrmalloc_done
.Lrmalloc_fail:
    mov w0, #0
.Lrmalloc_done:
    ldp x29, x30, [sp], #48
    ret

// rm_control(x0=hObject, w1=cmd, x2=pParams, w3=paramsSize)
// -> w0=status (0 success, nonzero failure)
rm_control:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    add x9, sp, #16
    LEA x10, gb_hroot
    ldr w10, [x10]
    str w10, [x9, #NVOS54_HCLIENT]
    str w0, [x9, #NVOS54_HOBJECT]
    str w1, [x9, #NVOS54_CMD]
    str wzr, [x9, #NVOS54_FLAGS]
    str x2, [x9, #NVOS54_PARAMS]
    str w3, [x9, #NVOS54_PARAMSSIZE]
    str wzr, [x9, #NVOS54_STATUS]
    LEA x3, gb_fd_ctl
    ldr w0, [x3]
    ldr w1, =IOCTL_NV_RM_CONTROL
    add x2, sp, #16
    bl do_ioctl
    cmp x0, #0
    b.lt .Lrmctl_fail
    add x9, sp, #16
    ldr w0, [x9, #NVOS54_STATUS]
    b .Lrmctl_done
.Lrmctl_fail:
    mov w0, #-1
.Lrmctl_done:
    ldp x29, x30, [sp], #48
    ret

// open_gpu_dev_fd() -> x0=fd or -1; opens /dev/nvidia<minor> + REGISTER_FD
open_gpu_dev_fd:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    LEA x0, gb_dev_path
    bl open_rw
    cmp x0, #0
    b.lt .Logdf_fail
    mov x19, x0
    LEA x0, gb_fd_ctl
    ldr w20, [x0]
    str w20, [sp, #32]
    mov x0, x19
    ldr w1, =IOCTL_NV_REGISTER_FD
    add x2, sp, #32
    bl do_ioctl
    cmp x0, #0
    b.lt .Logdf_close_fail
    mov x0, x19
    b .Logdf_done
.Logdf_close_fail:
    mov x0, x19
    bl close_fd
.Logdf_fail:
    mov x0, #-1
.Logdf_done:
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// map_rm_to_cpu(x0=hMemory, x1=size, x2=target_va, w3=map_flags, w4=is_sysmem)
// -> x0=cpu address, or -1 on failure. target_va != 0 must be pre-reserved.
map_rm_to_cpu:
    stp x29, x30, [sp, #-128]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    mov x20, x0
    mov x21, x1
    mov x22, x2
    mov w23, w3
    cbz w4, .Lmap_devfd
    LEA x0, str_dev_ctl
    bl open_rw
    b .Lmap_gotfd
.Lmap_devfd:
    bl open_gpu_dev_fd
.Lmap_gotfd:
    cmp x0, #0
    b.lt .Lmap_fail_early
    mov x19, x0
    add x0, sp, #64
    mov x1, #NVOS33FD_SIZE
    bl zero_mem
    add x9, sp, #64
    LEA x10, gb_hroot
    ldr w11, [x10]
    str w11, [x9, #NVOS33_HCLIENT]
    LEA x10, gb_hdevice
    ldr w11, [x10]
    str w11, [x9, #NVOS33_HDEVICE]
    str w20, [x9, #NVOS33_HMEMORY]
    str xzr, [x9, #NVOS33_OFFSET]
    str x21, [x9, #NVOS33_LENGTH]
    str w23, [x9, #NVOS33_FLAGS]
    str w19, [x9, #NVOS33_FD]
    LEA x10, gb_fd_ctl
    ldr w0, [x10]
    ldr w1, =IOCTL_NV_RM_MAP_MEMORY
    add x2, sp, #64
    bl do_ioctl
    cmp x0, #0
    b.lt .Lmap_close_fail
    add x9, sp, #64
    ldr w9, [x9, #NVOS33_STATUS]
    cbnz w9, .Lmap_close_fail
    mov x0, x22
    mov x1, x21
    mov x2, #PROT_RW
    mov x3, #MAP_SHARED
    cbz x22, .Lmap_no_fixed
    orr x3, x3, #MAP_FIXED
.Lmap_no_fixed:
    mov x4, x19
    mov x5, xzr
    mov x8, #SYS_mmap
    svc #0
    mov x23, x0
    mov x0, x19
    bl close_fd
    cmp x23, #0
    b.lt .Lmap_fail_early
    cbz x22, .Lmap_success
    cmp x23, x22
    b.ne .Lmap_fail_early
.Lmap_success:
    mov x0, x23
    b .Lmap_done
.Lmap_close_fail:
    mov x0, x19
    bl close_fd
.Lmap_fail_early:
    mov x0, #-1
.Lmap_done:
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #128
    ret

// next_low_gpu(x0=size) -> x0=4 KiB-aligned low GPU VA (no CPU reservation)
next_low_gpu:
    add x2, x0, #0xfff
    lsr x2, x2, #12
    lsl x2, x2, #12
    LEA x3, gb_low_next
    ldr x4, [x3]
    add x5, x4, x2
    movz x6, #0x100, lsl #32
    cmp x5, x6
    b.hi .Lnextgpu_fail
    str x5, [x3]
    mov x0, x4
    ret
.Lnextgpu_fail:
    mov x0, #0
    ret

// reserve_next_low(x0=size) -> x0=low CPU/GPU-same VA reserved, or 0
reserve_next_low:
    stp x29, x30, [sp, #-48]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    add x19, x0, #0xfff
    lsr x19, x19, #12
    lsl x19, x19, #12
    LEA x20, gb_low_next
    ldr x21, [x20]
    mov x22, #64
.Lres_loop:
    add x2, x21, x19
    movz x3, #0x100, lsl #32
    cmp x2, x3
    b.hi .Lres_fail
    mov x0, x21
    mov x1, x19
    mov x2, #0
    mov x3, #MAP_PRIV_ANON_NORESERVE
    mov x4, #-1
    mov x5, #0
    mov x8, #SYS_mmap
    svc #0
    cmp x0, #0
    b.lt .Lres_fail
    cmp x0, x21
    b.eq .Lres_success
    mov x1, x19
    mov x8, #SYS_munmap
    svc #0
    movz x3, #0x100, lsl #16
    cmp x19, x3
    csel x3, x19, x3, hi
    add x21, x21, x3
    subs x22, x22, #1
    b.ne .Lres_loop
.Lres_fail:
    mov x0, #0
    b .Lres_done
.Lres_success:
    add x3, x21, x19
    str x3, [x20]
    mov x0, x21
.Lres_done:
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #48
    ret

// alloc_sys(x0=size, w1=want_cpu) -> x0=VA (CPU ptr if want_cpu) or 0,
//                                      w1=hMemory (0 on failure)
// want_cpu modes: 0 GPU-only, 1 CPU/GPU coherent. Under GB_RESIDENT, 2 is
// GPU-only force-cached and 3 is the read-only OS-descriptor path; modes
// 0 and 2 skip CPU reservation and CPU mapping.
alloc_sys:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    add x19, x0, #0xfff
    lsr x19, x19, #12
    lsl x19, x19, #12
    mov w20, w1
.ifdef GB_RESIDENT
    tbz w20, #0, .Lsys_no_cpu_res
.else
    cbz w20, .Lsys_no_cpu_res
.endif
    mov x0, x19
    bl reserve_next_low
    b .Lsys_got_va
.Lsys_no_cpu_res:
    mov x0, x19
    bl next_low_gpu
.Lsys_got_va:
    cmp x0, #0
    b.eq .Lsys_fail
    mov x21, x0
    LEA x0, gb_tmp
    mov x1, #NVMEMALLOC_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_hroot
    ldr w4, [x3]
    str w4, [x2, #NVMEMALLOC_OWNER]
    mov w4, #NVOS32_TYPE_NOTIFIER
    str w4, [x2, #NVMEMALLOC_TYPE]
    mov w4, #NVOS32_FL_SYSMEM
    str w4, [x2, #NVMEMALLOC_FLAGS]
    ldr w4, =(NVOS32_ATTR_SYSMEM_4K | NVOS32_ATTR_COHERENT)
    str w4, [x2, #NVMEMALLOC_ATTR]
    mov w4, #NVOS32_ATTR2_SYSMEM_4K
    str w4, [x2, #NVMEMALLOC_ATTR2]
    mov w4, #6
    str w4, [x2, #NVMEMALLOC_FORMAT]
    str x19, [x2, #NVMEMALLOC_MEMSIZE]
    mov x4, #0x1000
    str x4, [x2, #NVMEMALLOC_ALIGN]
    sub x4, x19, #1
    str x4, [x2, #NVMEMALLOC_LIMIT]
    LEA x3, gb_hdevice
    ldr w0, [x3]
    mov w1, #NV01_MEMORY_SYSTEM
    LEA x2, gb_tmp
    mov w3, #NVMEMALLOC_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    cbz w0, .Lsys_fail
    mov w22, w0
.ifdef GB_RESIDENT
    tbz w20, #0, .Lsys_skip_cpu
.else
    cbz w20, .Lsys_skip_cpu
.endif
    mov w0, w22
    mov x1, x19
    mov x2, x21
    mov w3, #0
    mov w4, #1
    bl map_rm_to_cpu
    cmp x0, x21
    b.ne .Lsys_fail
.Lsys_skip_cpu:
    LEA x0, gb_tmp
    mov x1, #UVM_EXTRANGE_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    str x21, [x2, #UVM_EXTRANGE_BASE]
    str x19, [x2, #UVM_EXTRANGE_LENGTH]
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_CREATE_EXTERNAL_RANGE
    LEA x2, gb_tmp
    bl do_ioctl
    cmp x0, #0
    b.lt .Lsys_fail
    LEA x2, gb_tmp
    ldr w3, [x2, #UVM_EXTRANGE_STATUS]
    cbnz w3, .Lsys_fail
    LEA x0, gb_tmp
    mov x1, #NVOS46_SIZE
    bl zero_mem
    LEA x9, gb_tmp
    LEA x10, gb_hroot
    ldr w11, [x10]
    str w11, [x9, #NVOS46_HCLIENT]
    LEA x10, gb_hdevice
    ldr w11, [x10]
    str w11, [x9, #NVOS46_HDEVICE]
    LEA x10, gb_hvirtmem
    ldr w11, [x10]
    str w11, [x9, #NVOS46_HDMA]
    str w22, [x9, #NVOS46_HMEMORY]
    str x19, [x9, #NVOS46_LENGTH]
    mov w11, #NVOS46_FLAGS_MAP
.ifdef GB_RESIDENT
    cmp w20, #3
    b.ne .Lsys_nv46_flags
    ldr w11, =NVOS46_FLAGS_MAP_RO
.Lsys_nv46_flags:
.endif
    str w11, [x9, #NVOS46_FLAGS]
    str x21, [x9, #NVOS46_DMAOFFSET]
    LEA x3, gb_fd_ctl
    ldr w0, [x3]
    ldr w1, =IOCTL_NV_RM_MAP_MEMORY_DMA
    LEA x2, gb_tmp
    bl do_ioctl
    cmp x0, #0
    b.lt .Lsys_fail
    LEA x2, gb_tmp
    ldr w3, [x2, #NVOS46_STATUS]
    cbnz w3, .Lsys_fail
.ifdef GB_RESIDENT
    cmp w20, #3
    b.ne .Lsys_nv46_dma_ok
    ldr x3, [x2, #NVOS46_DMAOFFSET]
    cmp x3, x21
    b.eq .Lsys_nv46_dma_ok
    b .Lsys_fail
.Lsys_nv46_dma_ok:
.endif
    LEA x0, gb_mapext
    mov x1, #UVM_MAPEXT_SIZE
    bl zero_mem
    LEA x2, gb_mapext
    str x21, [x2, #UVM_MAPEXT_BASE]
    str x19, [x2, #UVM_MAPEXT_LENGTH]
.ifdef GB_RESIDENT
    // GPU-only mode 2 intermediate uses force-cached UVM; modes 0/1/3
    // keep default caching.
    cmp w20, #2
    b.ne .Lsys_attr_done
    mov w11, #UVM_CACHING_FORCECACHED
    str w11, [x2, #UVM_MAPEXT_ATTR_CACHING]
.Lsys_attr_done:
.endif
    LEA x10, gb_uuid
    ldr x11, [x10]
    ldr x12, [x10, #8]
    str x11, [x2, #UVM_MAPEXT_ATTRS]
    str x12, [x2, #UVM_MAPEXT_ATTRS + 8]
    mov w11, #1
.ifdef GB_RESIDENT
    cmp w20, #3
    b.ne .Lsys_mtype_ok
    mov w11, #UVM_MAPEXT_MTYPE_RO
.Lsys_mtype_ok:
.endif
    str w11, [x2, #UVM_MAPEXT_ATTR_MTYPE]
    mov x11, #1
    str x11, [x2, #UVM_MAPEXT_ATTR_CNT]
    LEA x10, gb_fd_ctl
    ldr w11, [x10]
    str w11, [x2, #UVM_MAPEXT_RMFD]
    LEA x10, gb_hroot
    ldr w11, [x10]
    str w11, [x2, #UVM_MAPEXT_HCLIENT]
    str w22, [x2, #UVM_MAPEXT_HMEMORY]
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    LEA x2, gb_mapext
    bl do_ioctl
    cmp x0, #0
    b.lt .Lsys_fail
    LEA x2, gb_mapext
    ldr w3, [x2, #UVM_MAPEXT_STATUS]
    cbnz w3, .Lsys_fail
    mov x0, x21
    mov w1, w22
    b .Lsys_done
.Lsys_fail:
    mov x0, #0
    mov w1, #0
.Lsys_done:
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret

.ifdef GB_RESIDENT
// .Lmap_chunk(x0=CPU page base, x1=length<=GB_MAP_CHUNK, x2=reserved GPU VA,
//             w3=unique OS descriptor handle)
// Registers one read-only OS descriptor chunk, then shares the GPU-only UVM
// mapping path.
.Lmap_chunk:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x20, x0
    mov x19, x1
    mov x21, x2
    mov w22, w3
    LEA x0, gb_tmp
    mov x1, #NVOS02_SIZE
    bl zero_mem
    LEA x9, gb_tmp
    LEA x10, gb_hroot
    ldr w11, [x10]
    str w11, [x9, #NVOS02_HROOT]
    LEA x10, gb_hdevice
    ldr w11, [x10]
    str w11, [x9, #NVOS02_HPARENT]
    str w22, [x9, #NVOS02_HNEW]
    mov w11, #NV01_MEMORY_SYSTEM_OS_DESCRIPTOR
    str w11, [x9, #NVOS02_HCLASS]
    ldr w11, =NVOS02_FLAGS_RO
    str w11, [x9, #NVOS02_FLAGS]
    str x20, [x9, #NVOS02_PMEMORY]
    sub x11, x19, #1
    str x11, [x9, #NVOS02_LIMIT]
    str wzr, [x9, #NVOS02_STATUS]
    mov w11, #-1
    str w11, [x9, #NVOS02_FD]
    LEA x3, gb_fd_dev
    ldr w0, [x3]
    ldr w1, =IOCTL_NV_RM_ALLOC_MEMORY
    LEA x2, gb_tmp
    bl do_ioctl
    cmp x0, #0
    b.lt .Lsys_fail
    LEA x2, gb_tmp
    ldr w3, [x2, #NVOS02_STATUS]
    cbnz w3, .Lsys_fail
    mov w20, #3
    b .Lsys_skip_cpu

// ============================================================================
// gb_map_readonly(x0=CPU page-aligned read-only VMA base, x1=size)
//   -> x0=GPU read-only VA or 0 on failure.
// Registers the caller's existing pages in GB_MAP_CHUNK OS descriptors (no
// CPU mmap, no copy, no write), then maps each chunk through UVM.
// ============================================================================
    .globl gb_map_readonly
    .type gb_map_readonly, %function
gb_map_readonly:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    mov x20, x0
    mov x19, x1
    cbz x20, .Lsys_fail
    cbz x19, .Lsys_fail
    tst x20, #0xfff
    b.ne .Lsys_fail
    tst x19, #0xfff
    b.ne .Lsys_fail
    movz x2, #4, lsl #32
    cmp x19, x2
    b.hi .Lsys_fail
    adds x2, x20, x19
    b.cs .Lsys_fail

    mov x0, x19
    bl next_low_gpu
    cbz x0, .Lsys_fail
    mov x21, x0
    mov x22, x21
    ldr w3, =OS_DESCRIPTOR_HANDLE
    str w3, [sp, #48]
.Lromap_loop:
    ldr x1, =GB_MAP_CHUNK
    cmp x19, x1
    csel x1, x19, x1, lo
    str x1, [sp, #56]
    mov x0, x20
    mov x2, x22
    ldr w3, [sp, #48]
    bl .Lmap_chunk
    ldr x3, [sp, #56]
    cmp x0, x22
    b.ne .Lsys_fail
    add x20, x20, x3
    add x22, x22, x3
    subs x19, x19, x3
    b.eq .Lromap_done
    ldr w3, [sp, #48]
    add w3, w3, #1
    str w3, [sp, #48]
    b .Lromap_loop
.Lromap_done:
    mov x0, x21
    b .Lsys_done
.size gb_map_readonly, .-gb_map_readonly
.endif

// ============================================================================
// gb_open() -> x0=4 MiB coherent SYS staging base (CPU==GPU VA), w1=stage code
// ============================================================================
.globl gb_open
.type gb_open, %function
gb_open:
    stp x29, x30, [sp, #-64]!
    mov x29, sp
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]

    LEA x1, gb_open_done
    ldr w2, [x1]
    cbz w2, .Lgb_fresh
    LEA x1, gb_staging_va
    ldr x0, [x1]
    mov w1, #0
    b .Lgb_done
.Lgb_fresh:
    LEA x1, gb_low_next
    movz x2, #0x10, lsl #32
    str x2, [x1]

    // Stage 1-3: control and two UVM descriptors.
    LEA x0, str_dev_ctl
    bl open_rw
    GB_CHECK_NEG x0, 1
    LEA x1, gb_fd_ctl
    str w0, [x1]
    LEA x0, str_dev_uvm
    bl open_rw
    GB_CHECK_NEG x0, 2
    LEA x1, gb_fd_uvm
    str w0, [x1]
    LEA x0, str_dev_uvm
    bl open_rw
    GB_CHECK_NEG x0, 3
    LEA x1, gb_fd_uvm2
    str w0, [x1]

    // Stage 4: root client.
    mov x0, xzr
    mov w1, #NV01_ROOT_CLIENT
    mov x2, xzr
    mov w3, #0
    mov w4, #0
    bl rm_alloc
    GB_REQUIRE_NZ w0, 4
    LEA x1, gb_hroot
    str w0, [x1]

    // Stage 5: UVM_INITIALIZE.
    LEA x0, gb_tmp
    mov x1, #UVM_INIT_SIZE
    bl zero_mem
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_INITIALIZE
    LEA x2, gb_tmp
    bl do_ioctl
    GB_CHECK_NEG x0, 5
    LEA x2, gb_tmp
    GB_CHECK_STATUS x2, UVM_INIT_STATUS, 5

    // Stage 6: UVM_MM_INITIALIZE.
    LEA x2, gb_tmp
    LEA x3, gb_fd_uvm
    ldr w4, [x3]
    str w4, [x2, #UVM_MM_INIT_FD]
    str wzr, [x2, #UVM_MM_INIT_STATUS]
    LEA x3, gb_fd_uvm2
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_MM_INITIALIZE
    LEA x2, gb_tmp
    bl do_ioctl
    GB_CHECK_NEG x0, 6
    LEA x2, gb_tmp
    GB_CHECK_STATUS x2, UVM_MM_INIT_STATUS, 6

    // Stage 7-8: card info; select lowest PCI domain/bus card matching 10de:2e12.
    LEA x0, gb_card_info
    mov x1, #CARDINFO_BUF_SIZE
    bl zero_mem
    LEA x3, gb_fd_ctl
    ldr w0, [x3]
    ldr w1, =IOCTL_NV_CARD_INFO
    LEA x2, gb_card_info
    bl do_ioctl
    GB_CHECK_NEG x0, 7
    LEA x5, gb_card_info
    mov w6, #64
    mov x7, xzr
    mov x10, #-1
.Lcard_loop:
    ldrb w8, [x5, #CARDINFO_VALID]
    cbz w8, .Lcard_next
    ldrh w8, [x5, #CARDINFO_VENDOR_ID]
    movz w11, #0x10de
    cmp w8, w11
    b.ne .Lcard_next
    ldrh w8, [x5, #CARDINFO_DEVICE_ID]
    movz w11, #0x2e12
    cmp w8, w11
    b.ne .Lcard_next
    ldr w8, [x5, #CARDINFO_PCI_DOMAIN]
    lsl x8, x8, #24
    ldr w9, [x5, #CARDINFO_PCI_BUS]
    rev w9, w9
    lsr w9, w9, #8
    orr x8, x8, x9
    cmp x8, x10
    b.hs .Lcard_next
    mov x7, x5
    mov x10, x8
.Lcard_next:
    add x5, x5, #CARDINFO_SIZE
    subs w6, w6, #1
    b.ne .Lcard_loop
    cbnz x7, .Lcard_found
    mov x0, #0
    mov w1, #8
    b .Lgb_done
.Lcard_found:
    LEA x1, gb_gpu_id
    ldr w2, [x7, #CARDINFO_GPU_ID]
    str w2, [x1]
    ldr w2, [x7, #CARDINFO_MINOR]
    cmp w2, #100
    b.lo .Lcard_minor_ok
    mov x0, #0
    mov w1, #8
    b .Lgb_done
.Lcard_minor_ok:
    LEA x3, gb_dev_path
    LEA x4, str_dev_pfx
    mov w5, #11
.Lcopy_pfx:
    ldrb w6, [x4], #1
    strb w6, [x3], #1
    subs w5, w5, #1
    b.ne .Lcopy_pfx
    cmp w2, #10
    b.lo .Lminor_one
    mov w5, #10
    udiv w6, w2, w5
    mul w7, w6, w5
    sub w2, w2, w7
    add w6, w6, #0x30
    strb w6, [x3], #1
.Lminor_one:
    add w2, w2, #0x30
    strb w2, [x3], #1
    strb wzr, [x3]

    // Stage 9: open /dev/nvidia<minor> and register with control fd.
    bl open_gpu_dev_fd
    GB_CHECK_NEG x0, 9
    LEA x1, gb_fd_dev
    str w0, [x1]

    // Stage 10: GPU_GET_ID_INFO_V2 -> deviceInstance.
    LEA x0, gb_tmp
    mov x1, #CTRL_IDINFO_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_gpu_id
    ldr w4, [x3]
    str w4, [x2, #CTRL_IDINFO_GPUID]
    LEA x3, gb_hroot
    ldr w0, [x3]
    ldr w1, =NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    LEA x2, gb_tmp
    mov w3, #CTRL_IDINFO_SIZE
    bl rm_control
    GB_CHECK_OKW w0, 10
    LEA x2, gb_tmp
    ldr w4, [x2, #CTRL_IDINFO_DEVINST]
    LEA x3, gb_dev_inst
    str w4, [x3]

    // Stage 11: device object.
    LEA x0, gb_tmp
    mov x1, #NV0080_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_dev_inst
    ldr w4, [x3]
    str w4, [x2, #NV0080_DEVICE_ID]
    LEA x3, gb_hroot
    ldr w4, [x3]
    str w4, [x2, #NV0080_HCLIENT_SHARE]
    LEA x3, gb_hroot
    ldr w0, [x3]
    mov w1, #NV01_DEVICE_0
    LEA x2, gb_tmp
    mov w3, #NV0080_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 11
    LEA x1, gb_hdevice
    str w0, [x1]

    // Stage 12: subdevice object.
    LEA x0, gb_tmp
    mov x1, #NV2080_SIZE
    bl zero_mem
    LEA x3, gb_hdevice
    ldr w0, [x3]
    mov w1, #NV20_SUBDEVICE_0
    LEA x2, gb_tmp
    mov w3, #NV2080_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 12
    LEA x1, gb_hsubdev
    str w0, [x1]

    // Stage 13: virtual memory object.
    LEA x0, gb_tmp
    mov x1, #NVMEMVIRT_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    ldr x4, =0x0001ffffffffffff
    str x4, [x2, #NVMEMVIRT_LIMIT]
    LEA x3, gb_hdevice
    ldr w0, [x3]
    mov w1, #NV01_MEMORY_VIRTUAL
    LEA x2, gb_tmp
    mov w3, #NVMEMVIRT_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 13
    LEA x1, gb_hvirtmem
    str w0, [x1]

    // Stage 14-15: C661 BAR1 usermode object and doorbell mapping.
    LEA x0, gb_tmp
    mov x1, #8
    bl zero_mem
    LEA x2, gb_tmp
    mov w4, #1
    str w4, [x2]
    LEA x3, gb_hsubdev
    ldr w0, [x3]
    ldr w1, =HOPPER_USERMODE_A
    LEA x2, gb_tmp
    mov w3, #2
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 14
    LEA x1, gb_husermode
    str w0, [x1]
    LEA x1, gb_husermode
    ldr w0, [x1]
    mov x1, #0x10000
    mov x2, xzr
    mov w3, #0
    mov w4, #0
    bl map_rm_to_cpu
    GB_CHECK_NEG x0, 15
    add x2, x0, #USERMODE_DOORBELL_OFF
    LEA x1, gb_mmio_doorbell
    str x2, [x1]

    // Stage 16: UVM virtual address space.
    LEA x0, gb_tmp
    mov x1, #NVVASPACE_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    mov w4, #VASPACE_FLAGS_UVM
    str w4, [x2, #NVVASPACE_FLAGS]
    ldr x4, =0x0001fffffb000000
    str x4, [x2, #NVVASPACE_VASIZE]
    mov x4, #0x1000
    str x4, [x2, #NVVASPACE_VABASE]
    LEA x3, gb_hdevice
    ldr w0, [x3]
    ldr w1, =FERMI_VASPACE_A
    LEA x2, gb_tmp
    mov w3, #NVVASPACE_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 16
    LEA x1, gb_hvaspace
    str w0, [x1]

    // Stage 17: binary GPU UUID.
    LEA x0, gb_tmp
    mov x1, #CTRL_GID_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    mov w4, #2
    str w4, [x2, #CTRL_GID_FLAGS]
    mov w4, #16
    str w4, [x2, #CTRL_GID_LENGTH]
    LEA x3, gb_hsubdev
    ldr w0, [x3]
    ldr w1, =NV2080_CTRL_CMD_GPU_GET_GID_INFO
    LEA x2, gb_tmp
    mov w3, #CTRL_GID_SIZE
    bl rm_control
    GB_CHECK_OKW w0, 17
    LEA x2, gb_tmp
    ldr w4, [x2, #CTRL_GID_DATA]
    ldr w5, [x2, #CTRL_GID_DATA + 4]
    ldr w6, [x2, #CTRL_GID_DATA + 8]
    ldr w7, [x2, #CTRL_GID_DATA + 12]
    LEA x3, gb_uuid
    str w4, [x3]
    str w5, [x3, #4]
    str w6, [x3, #8]
    str w7, [x3, #12]

    // Stage 18: UVM_REGISTER_GPU.
    LEA x0, gb_tmp
    mov x1, #UVM_REGGPU_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_uuid
    ldr x4, [x3]
    ldr x5, [x3, #8]
    str x4, [x2]
    str x5, [x2, #8]
    mov w4, #-1
    str w4, [x2, #UVM_REGGPU_RMFD]
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_REGISTER_GPU
    LEA x2, gb_tmp
    bl do_ioctl
    GB_CHECK_NEG x0, 18
    LEA x2, gb_tmp
    GB_CHECK_STATUS x2, UVM_REGGPU_STATUS, 18

    // Stage 19: UVM_REGISTER_GPU_VASPACE.
    LEA x0, gb_tmp
    mov x1, #UVM_REGVA_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_uuid
    ldr x4, [x3]
    ldr x5, [x3, #8]
    str x4, [x2]
    str x5, [x2, #8]
    LEA x3, gb_fd_ctl
    ldr w4, [x3]
    str w4, [x2, #UVM_REGVA_RMFD]
    LEA x3, gb_hroot
    ldr w4, [x3]
    str w4, [x2, #UVM_REGVA_HCLIENT]
    LEA x3, gb_hvaspace
    ldr w4, [x3]
    str w4, [x2, #UVM_REGVA_HVASPACE]
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_REGISTER_GPU_VASPACE
    LEA x2, gb_tmp
    bl do_ioctl
    GB_CHECK_NEG x0, 19
    LEA x2, gb_tmp
    GB_CHECK_STATUS x2, UVM_REGVA_STATUS, 19

    // Stage 20: graphics channel group.
    LEA x0, gb_tmp
    mov x1, #NVCHGRP_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    mov w4, #ENGINE_TYPE_GRAPHICS
    str w4, [x2, #NVCHGRP_ENGINETYPE]
    LEA x3, gb_hdevice
    ldr w0, [x3]
    ldr w1, =KEPLER_CHANNEL_GROUP_A
    LEA x2, gb_tmp
    mov w3, #NVCHGRP_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 20
    LEA x1, gb_hchgrp
    str w0, [x1]

    // Stage 21: async context share.
    LEA x0, gb_tmp
    mov x1, #NVCTXSHARE_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_hvaspace
    ldr w4, [x3]
    str w4, [x2, #NVCTXSHARE_HVASPACE]
    mov w4, #CTXSHARE_FLAGS_ASYNC
    str w4, [x2, #NVCTXSHARE_FLAGS]
    LEA x3, gb_hchgrp
    ldr w0, [x3]
    ldr w1, =FERMI_CONTEXT_SHARE_A
    LEA x2, gb_tmp
    mov w3, #NVCTXSHARE_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 21
    LEA x1, gb_hctxshare
    str w0, [x1]

    // Stage 22: 1 MiB coherent SYS GPFIFO+USERD, CPU/GPU same VA.
    mov x0, #GPFIFO_BUF_SIZE
    mov w1, #1
    bl alloc_sys
    mov x19, x1
    GB_REQUIRE_NZ x0, 22
    GB_REQUIRE_NZ w1, 22
    LEA x1, gb_gpfifo_va
    str x0, [x1]
    LEA x1, gb_hgpfifo
    str w19, [x1]
    LEA x1, gb_gpfifo_va
    ldr x0, [x1]
    mov x1, #GPFIFO_BUF_SIZE
    bl zero_mem

    // Stage 23: 4 MiB SYS error notifier.
    mov x0, #0x400000
    mov w1, #0
    bl alloc_sys
    mov x19, x1
    GB_REQUIRE_NZ x0, 23
    GB_REQUIRE_NZ w1, 23
    LEA x1, gb_hnotifier
    str w19, [x1]

    // Stage 24: one compute GPFIFO channel, R580 368-byte params.
    LEA x0, gb_chan
    mov x1, #NVCHAN_R595_SIZE
    bl zero_mem
    LEA x2, gb_chan
    LEA x3, gb_hnotifier
    ldr w4, [x3]
    str w4, [x2, #NVCHAN_HOBJ_ERR]
    LEA x3, gb_hgpfifo
    ldr w4, [x3]
    str w4, [x2, #NVCHAN_HOBJ_BUF]
    LEA x3, gb_gpfifo_va
    ldr x5, [x3]
    str x5, [x2, #NVCHAN_GPFIFO_OFF]
    ldr w4, =GPFIFO_NUM_ENTRIES
    str w4, [x2, #NVCHAN_GPFIFO_ENT]
    LEA x3, gb_hctxshare
    ldr w4, [x3]
    str w4, [x2, #NVCHAN_HCTXSHARE]
    LEA x3, gb_hgpfifo
    ldr w4, [x3]
    str w4, [x2, #NVCHAN_R595_HUSERD_MEM]
    ldr x5, =GPFIFO_COMP_USERD
    str x5, [x2, #NVCHAN_R595_USERD_OFF]
    LEA x3, gb_hchgrp
    ldr w0, [x3]
    ldr w1, =AMPERE_CHANNEL_GPFIFO_A
    LEA x2, gb_chan
    mov w3, #NVCHAN_R595_SIZE
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 24
    LEA x1, gb_hchannel
    str w0, [x1]

    // Stage 25: compute class CEC0.
    LEA x3, gb_hchannel
    ldr w0, [x3]
    ldr w1, =BLACKWELL_COMPUTE_B
    mov x2, xzr
    mov w3, #0
    LEA x4, gb_hroot
    ldr w4, [x4]
    bl rm_alloc
    GB_REQUIRE_NZ w0, 25
    LEA x1, gb_hcomp
    str w0, [x1]

    // Stage 26: work submit token.
    LEA x2, gb_tmp
    mov w4, #-1
    str w4, [x2]
    LEA x3, gb_hchannel
    ldr w0, [x3]
    ldr w1, =NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN
    LEA x2, gb_tmp
    mov w3, #CTRL_TOKEN_SIZE
    bl rm_control
    GB_CHECK_OKW w0, 26
    LEA x2, gb_tmp
    ldr w4, [x2]
    LEA x3, gb_token_val
    str w4, [x3]

    // Stage 27: UVM_REGISTER_CHANNEL with 64 MiB low VA range.
    ldr x0, =0x4000000
    bl next_low_gpu
    GB_REQUIRE_NZ x0, 27
    mov x19, x0
    LEA x0, gb_tmp
    mov x1, #UVM_REGCH_SIZE
    bl zero_mem
    LEA x2, gb_tmp
    LEA x3, gb_uuid
    ldr x4, [x3]
    ldr x5, [x3, #8]
    str x4, [x2]
    str x5, [x2, #8]
    LEA x3, gb_fd_ctl
    ldr w4, [x3]
    str w4, [x2, #UVM_REGCH_RMFD]
    LEA x3, gb_hroot
    ldr w4, [x3]
    str w4, [x2, #UVM_REGCH_HCLIENT]
    LEA x3, gb_hchannel
    ldr w4, [x3]
    str w4, [x2, #UVM_REGCH_HCHAN]
    str x19, [x2, #UVM_REGCH_BASE]
    ldr x4, =0x4000000
    str x4, [x2, #UVM_REGCH_LENGTH]
    LEA x3, gb_fd_uvm
    ldr w0, [x3]
    ldr w1, =IOCTL_UVM_REGISTER_CHANNEL
    LEA x2, gb_tmp
    bl do_ioctl
    GB_CHECK_NEG x0, 27
    LEA x2, gb_tmp
    GB_CHECK_STATUS x2, UVM_REGCH_STATUS, 27

    // Stage 28: schedule channel group.
    LEA x2, gb_tmp
    mov w4, #1
    str w4, [x2]
    LEA x3, gb_hchgrp
    ldr w0, [x3]
    ldr w1, =NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    LEA x2, gb_tmp
    mov w3, #CTRL_SCHED_ACTUAL_SIZE
    bl rm_control
    GB_CHECK_OKW w0, 28

    // Stage 29: 4 MiB coherent SYS staging area, CPU/GPU same VA.
    mov x0, #0x400000
    mov w1, #1
    bl alloc_sys
    mov x19, x1
    GB_REQUIRE_NZ x0, 29
    GB_REQUIRE_NZ w1, 29
    LEA x1, gb_staging_va
    str x0, [x1]
    LEA x1, gb_hstaging
    str w19, [x1]
    LEA x1, gb_staging_va
    ldr x0, [x1]
    mov x1, #0x400000
    bl zero_mem

    // Publish launcher symbols only after complete success.
    LEA x1, gb_gpfifo_va
    ldr x2, [x1]
    LEA x3, gb_fifo
    str x2, [x3]
    movz x4, #0x8, lsl #16
    add x2, x2, x4
    add x2, x2, #0x8c
    LEA x3, gb_put
    str x2, [x3]
    LEA x1, gb_mmio_doorbell
    ldr x2, [x1]
    LEA x3, gb_doorbell
    str x2, [x3]
    LEA x1, gb_token_val
    ldr w2, [x1]
    LEA x3, gb_token
    str w2, [x3]
    LEA x1, gb_open_done
    mov w2, #1
    str w2, [x1]
    LEA x1, gb_staging_va
    ldr x0, [x1]
    mov w1, #0
.Lgb_done:
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #64
    ret
.size gb_open, .-gb_open

// ============================================================================
// gb_alloc(x0=size) -> x0 CPU/GPU-same coherent SYS VA, or 0 on failure.
// Caller must have initialized the GPU via gb_scratch() first.
// ============================================================================
.globl gb_alloc
.type gb_alloc, %function
gb_alloc:
    mov w1, #1
    b alloc_sys
.size gb_alloc, .-gb_alloc

.ifdef GB_RESIDENT
// 48 KiB GPU-only force-cached intermediate; CPU never touches the payload.
.globl gb_alloc_intermediate
.hidden gb_alloc_intermediate
.type gb_alloc_intermediate, %function
gb_alloc_intermediate:
    mov w1, #2
    b alloc_sys
.size gb_alloc_intermediate, .-gb_alloc_intermediate
.endif

.section .note.GNU-stack,"",%progbits
