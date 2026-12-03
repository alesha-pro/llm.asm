; ============================================================================
; kernels_nvlink_sm70.asm - Hand-Assembled Volta SM70 NVLink 2.0 Kernels
;   Zero nvcc | Zero ptxas | Zero libcuda | Zero NCCL
;
; Exports (included by kernels_sm70.asm):
;   1. k_nvlink_copy_f32            - 128-bit peer HBM2 copy (PP=2 decode)
;   2. k_nvlink_copy_batch_f32      - 64-CTA 128-bit peer copy (PP=2 prefill)
;   3. k_nvlink_barrier_only        - 1-warp pure-GPU NVLink barrier (PP=2 & TP=2)
;   4. k_nvlink_allreduce_sync_add  - 1-CTA fused barrier + residual AllReduce (TP=2 decode)
;   5. k_nvlink_allreduce_batch_add - 64-CTA vectorized batch AllReduce (TP=2 prefill)
; ============================================================================

global k_nvlink_copy_f32
global k_nvlink_copy_batch_f32
global k_nvlink_barrier_only
global k_nvlink_allreduce_sync_add
global k_nvlink_allreduce_batch_add

; ----------------------------------------------------------------------------
; 1. k_nvlink_copy_f32(dst_va, src_va, n_f32)
;    grid = ((n_f32+1023)/1024, 1, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 dst_va, c0[0x168] u64 src_va, c0[0x170] u32 n_f32 (mult of 4)
; ----------------------------------------------------------------------------
align 256
k_nvlink_copy_f32:
    S_CCTL_IVALL        CTRL_ALU(6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(4)

    S_IMAD_I            R7, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R7, R7, 2, CTRL_ALU(6)          ; idx = (cta*256 + tid)*4
    S_ISETP_U32_R       CMP_GE, P0, R7, R6, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; Thread 0 mirrors pos=[c0[0x178]+4] from sysmem -> VRAM [c0[0x180]+4] for PP=2 GPU 1
    S_ISETP_U32_I       CMP_NE, P1, R7, 0, CTRL_YLD(13)
    S_BRA               .nvc_no_vpos, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LOP3_R            R20, R18, R19, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R20, 0, CTRL_YLD(13)
    S_BRA               .nvc_no_vpos, PRED_P1, CTRL_ALU(5)
    S_LDG_E             R20, R16, 4, CTRL_WR(2, 4)
    S_STG_E             R18, 4, R20, CTRL_RD_WAIT(5, 4, 2)
    S_NOP               CTRL_WAIT(32, 1)
.nvc_no_vpos:

    S_IMAD_WIDE_U32_I   R8,  R7, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R7, 4, R2, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R12, R8, 0, CTRL_WR(0, 4)
    S_STG_E_128         R10, 0, R12, CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 2. k_nvlink_copy_batch_f32(dst_va, src_va, state_va, dim)
;    grid = (64, 1, 1), block = 256, regs = 24, shmem = 0x400
;    c0[0x160] u64 dst_va, c0[0x168] u64 src_va, c0[0x170] u64 state_va, c0[0x178] u32 dim
; ----------------------------------------------------------------------------
align 256
k_nvlink_copy_batch_f32:
    S_CCTL_IVALL        CTRL_ALU(6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x178, CTRL_ALU(6)          ; dim

    S_LDG_E             R9, R6, 16, CTRL_WR(2, 4)       ; batch_B
    S_LOP3_R            R10, R0, R1, LOP3_OR, CTRL_WAIT(3, 6)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_YLD(13)
    S_BRA               .cb_no_mir, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)         ; vram_state_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(6)
    S_LDG_E_128         R12, R6, 16, CTRL_WR(3, 4)
    S_STG_E_128         R10, 16, R12, CTRL_WAIT(8, 6)
.cb_no_mir:
    S_IMAD_I            R10, R1, 256, R0, CTRL_ALU(6)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)        ; i = (cta*256 + tid)*4
    S_IMAD_R            R9, R9, R8, RZ, CTRL_WAIT(4, 6) ; total = B * dim

.cb_lp:
    S_ISETP_U32_R       CMP_GE, P0, R10, R9, CTRL_YLD(13)
    S_BRA               .cb_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R12, R10, 4, R4, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R14, R10, 4, R2, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R16, R12, 0, CTRL_WR(0, 4)
    S_STG_E_128         R14, 0, R16, CTRL_RD_WAIT(5, 1, 2)
    S_IADD3_I           R10, R10, 65536, RZ, CTRL_ALU(6)
    S_BRA               .cb_lp, PRED_PT, CTRL_ALU(5)

.cb_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 3. k_nvlink_barrier_only(sync_self_va, sync_peer_va, step_ctr_va)
;    grid = (1, 1, 1), block = 32, regs = 24, shmem = 0x400
;    c0[0x160] u64 sync_self_va (peer-mapped HBM2 u32)
;    c0[0x168] u64 sync_peer_va (peer-mapped HBM2 u32)
;    c0[0x170] u64 step_ctr_va  (local u32 monotonic step counter)
; ----------------------------------------------------------------------------
align 256
k_nvlink_barrier_only:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R2, 0x160, CTRL_ALU(1)
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(6)

    S_LDG_E             R8, R6, 0, CTRL_WR(0, 4)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R8, CTRL_RD(1, 2)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(2, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R2, R8, CTRL_ALU(6)
.bo_spin:
    S_LDG_E_STRONG_SYS  R9, R4, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R9, R8, CTRL_WAIT_YLD(1, 13)
    S_BRA               .bo_spin, PRED_P1, CTRL_ALU(5)
    S_CCTL_IVALL        CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 4. k_nvlink_allreduce_sync_add
;    grid = (1, 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 x_va
;    c0[0x168] u64 self_part_va
;    c0[0x170] u64 peer_part_va
;    c0[0x178] u64 sync_self_va
;    c0[0x180] u64 sync_peer_va
;    c0[0x188] u64 step_ctr_va
;    c0[0x190] u32 dim (multiple of 4)
; ----------------------------------------------------------------------------
align 256
k_nvlink_allreduce_sync_add:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ars_go, PRED_P0, CTRL_ALU(5)

    S_MOV_C0            R2,  0x178, CTRL_ALU(1)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R6,  0x188, CTRL_ALU(1)
    S_MOV_C0            R7,  0x18c, CTRL_ALU(6)

    S_LDG_E             R8, R6, 0, CTRL_WR(0, 4)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R8, CTRL_RD(1, 2)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(2, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R2, R8, CTRL_ALU(6)
.ars_spin:
    S_LDG_E_STRONG_SYS  R9, R4, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R9, R8, CTRL_WAIT_YLD(1, 13)
    S_BRA               .ars_spin, PRED_P1, CTRL_ALU(5)
    S_CCTL_IVALL        CTRL_ALU(6)

.ars_go:
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(4)
    S_SHL_I             R9,  R0, 2, CTRL_ALU(6)

.ars_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .ars_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R24, R14, 0, CTRL_WR(2, 4)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 1024, RZ, CTRL_ALU(6)
    S_BRA               .ars_lp, PRED_PT, CTRL_ALU(5)

.ars_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 5. k_nvlink_allreduce_batch_add
;    grid = (64, 1, 1), block = 256, regs = 32, shmem = 0x400
;    c0[0x160] u64 px_va, c0[0x168] u64 self_part_va, c0[0x170] u64 peer_part_va,
;    c0[0x178] u64 state_va, c0[0x180] u32 dim
; ----------------------------------------------------------------------------
align 256
k_nvlink_allreduce_batch_add:
    S_CCTL_IVALL        CTRL_ALU(6)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(6)         ; dim

    S_LDG_E             R28, R28, 16, CTRL_WR(3, 4)     ; batch_B
    S_IMAD_I            R9, R1, 256, R0, CTRL_WAIT(3, 6)
    S_SHL_I             R9, R9, 2, CTRL_ALU(6)          ; i = (cta*256 + tid)*4
    S_IMAD_R            R8, R28, R8, RZ, CTRL_WAIT(8, 6); total = B * dim

.arb_lp:
    S_ISETP_U32_R       CMP_GE, P0, R9, R8, CTRL_YLD(13)
    S_BRA               .arb_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R10, R9, 4, R2, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R12, R9, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R9, 4, R6, CTRL_ALU(6)

    S_LDG_E_128         R16, R10, 0, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R12, 0, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_SYS R24, R14, 0, CTRL_WR(2, 4)

    S_FADD_R            R20, R20, R24, CTRL_WAIT(6, 1)
    S_FADD_R            R21, R21, R25, CTRL_ALU(1)
    S_FADD_R            R22, R22, R26, CTRL_ALU(1)
    S_FADD_R            R23, R23, R27, CTRL_ALU(6)

    S_FADD_R            R16, R16, R20, CTRL_WAIT(1, 1)
    S_FADD_R            R17, R17, R21, CTRL_ALU(1)
    S_FADD_R            R18, R18, R22, CTRL_ALU(1)
    S_FADD_R            R19, R19, R23, CTRL_ALU(6)

    S_STG_E_128         R10, 0, R16, CTRL_RD(5, 2)
    S_IADD3_I           R9, R9, 65536, RZ, CTRL_ALU(6)
    S_BRA               .arb_lp, PRED_PT, CTRL_ALU(5)

.arb_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256

; ----------------------------------------------------------------------------
; 6. k_nvlink_allreduce_rmsnorm_q8_1 (1-CTA Fused NVLink AllReduce + RMSNorm + Q8_1)
;    grid = (1, 1, 1), block = 1024, regs = 40, shmem = 0x4400 (supports dim <= 4096)
;    c0[0x160] u64 x_va
;    c0[0x168] u64 self_part_va
;    c0[0x170] u64 peer_part_va
;    c0[0x178] u64 sync_self_va
;    c0[0x180] u64 sync_peer_va
;    c0[0x188] u64 step_ctr_va
;    c0[0x190] u64 norm_w_va
;    c0[0x198] u64 xq_va
;    c0[0x1a0] u64 xds_va
;    c0[0x1a8] u32 dim (multiple of 256, <= 4096)
;    c0[0x1ac] f32 rms_eps
;    c0[0x1b0] f32 inv_dim
; ----------------------------------------------------------------------------
global k_nvlink_allreduce_rmsnorm_q8_1
align 256
k_nvlink_allreduce_rmsnorm_q8_1:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..1023
    S_S2R               R1, SR_LANEID, CTRL_WR(1, 4)        ; lane = 0..31
    S_ISETP_U32_I       CMP_EQ, P5, R1, 0, CTRL_WAIT_YLD(2, 13) ; lane == 0
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_WAIT_YLD(1, 13) ; tid != 0
    S_BRA               .arn_bar, PRED_P0, CTRL_ALU(5)

    ; Thread 0 only: release/acquire pure-GPU NVLink 2.0 barrier!
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)
    S_MOV_C0            R5,  0x184, CTRL_ALU(1)
    S_MOV_C0            R6,  0x188, CTRL_ALU(1)
    S_MOV_C0            R7,  0x18c, CTRL_ALU(6)

    S_LDG_E             R8, R6, 0, CTRL_WR(0, 4)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_WAIT(1, 6)
    S_STG_E             R6, 0, R8, CTRL_RD(1, 2)
    S_MEMBAR_ALL_SYS    CTRL_WAIT(2, 6)
    S_ERRBAR            CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R2, R8, CTRL_ALU(6)
.arn_spin:
    S_LDG_E_STRONG_SYS  R9, R4, CTRL_WR(0, 4)
    S_ISETP_U32_R       CMP_LT, P1, R9, R8, CTRL_WAIT_YLD(1, 13)
    S_BRA               .arn_spin, PRED_P1, CTRL_ALU(5)
    S_CCTL_IVALL        CTRL_ALU(6)

.arn_bar:
    S_WARPSYNC_ALL      CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Step 2: 1-pass 128-bit vectorized AllReduce (4 floats/thread, dim <= 4096)
    ; 0 loop iterations, 4x fewer HBM2 & NVLink transactions, STS.128 into SMEM[0x100..]!
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)             ; self_part_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; peer_part_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1a8, CTRL_ALU(1)             ; dim (<= 4096, mult of 128)
    S_MOV_C0            R9,  0x1ac, CTRL_ALU(1)             ; rms_eps
    S_MOV_C0            R10, 0x1b0, CTRL_ALU(1)             ; inv_dim
    S_MOV_I             R18, F32_ZERO, CTRL_ALU(1)          ; ss = 0
    S_SHL_I             R19, R0, 2, CTRL_ALU(6)             ; off4 = tid * 4

    S_ISETP_U32_R       CMP_GE, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .arn_ar_done, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R20, R19, 4, R2, CTRL_ALU(1)        ; &x[off4]
    S_IMAD_WIDE_U32_I   R22, R19, 4, R4, CTRL_ALU(1)        ; &self_part[off4]
    S_IMAD_WIDE_U32_I   R24, R19, 4, R6, CTRL_ALU(6)        ; &peer_part[off4]
    S_LDG_E_128         R12, R20, 0, CTRL_WR(0, 1)          ; x[0..3] -> R12..R15
    S_LDG_E_128         R28, R22, 0, CTRL_WR(1, 1)          ; self[0..3] -> R28..R31
    S_LDG_E_128_STRONG_SYS R32, R24, 0, CTRL_WR(2, 4)       ; peer[0..3] -> R32..R35
    S_SHL_I             R26, R19, 2, CTRL_ALU(1)            ; smem_off = off4 * 4

    S_FADD_R            R28, R28, R32, CTRL_WAIT(6, 1)
    S_FADD_R            R29, R29, R33, CTRL_ALU(1)
    S_FADD_R            R30, R30, R34, CTRL_ALU(1)
    S_FADD_R            R31, R31, R35, CTRL_ALU(6)

    S_FADD_R            R12, R12, R28, CTRL_WAIT(1, 1)
    S_FADD_R            R13, R13, R29, CTRL_ALU(1)
    S_FADD_R            R14, R14, R30, CTRL_ALU(1)
    S_FADD_R            R15, R15, R31, CTRL_ALU(6)

    S_STG_E_128         R20, 0, R12, CTRL_RD(5, 1)
    S_STS_128           R26, 0x100, R12, CTRL_ALU(1)
    S_FFMA_R            R18, R12, R12, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R13, R13, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R14, R14, R18, CTRL_ALU(6)
    S_FFMA_R            R18, R15, R15, R18, CTRL_ALU(6)

.arn_ar_done:
    ; Step 3: 32-warp RMSNorm reduction (all 32 warps; warps >= dim/128 contribute 0.0f)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_SHF_R_U32_I       R23, R0, 5, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_STS               R23, 0, R18, CTRL_ALU(6), PRED_P5
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .arn_skip_t0, PRED_P1, CTRL_ALU(5)
    S_SHL_I             R23, R1, 2, CTRL_ALU(6)
    S_LDS               R18, R23, 0, CTRL_WR(0, 4)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R22, R18, _d, CTRL_WR(0, 4)
        S_FADD_R        R18, R18, R22, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FFMA_R            R18, R18, R10, R9, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R18, R18, CTRL_WR(1, 4)
    S_STS               RZ, 0, R18, CTRL_WAIT(2, 6), PRED_P5
.arn_skip_t0:
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R18, RZ, 0, CTRL_WR(0, 4)           ; rrms
    S_MOV_C0            R6,  0x190, CTRL_ALU(1)             ; norm_w_va
    S_MOV_C0            R7,  0x194, CTRL_ALU(1)
    S_MOV_C0            R26, 0x198, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R27, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x1a0, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R29, 0x1a4, CTRL_ALU(1)
    S_LOP3_I            R20, R1, 3, LOP3_AND, CTRL_ALU(6)   ; lane & 3
    S_ISETP_U32_I       CMP_EQ, P3, R20, 0, CTRL_YLD(13)    ; (lane & 3) == 0 -> packed STG.E!
    S_MOV_R             R19, R0, CTRL_WAIT(1, 6)            ; off = tid (and rrms ready!)

    ; Step 4: Normalize from SMEM[0x100+off*4] + Q8_1 quantize with packed 4-byte STG.E!
.arn_q_lp:
    S_ISETP_U32_R       CMP_GE, P1, R19, R8, CTRL_YLD(13)
    S_BRA               .arn_done, PRED_P1, CTRL_ALU(5)

    S_SHL_I             R20, R19, 2, CTRL_WAIT(32, 1)       ; wait prev STG rd_bar 5
    S_IMAD_WIDE_U32_I   R22, R19, 4, R6, CTRL_ALU(6)        ; &norm_w[off]
    S_LDS               R14, R20, 0x100, CTRL_WR(0, 1)      ; x_new (SMEM!)
    S_LDG_E             R15, R22, 0, CTRL_WR(1, 1)          ; norm_w[off]
    Q8_PAIR_OFFSET      R16, R17, R19
    S_IMAD_WIDE_U32_I   R32, R16, 1, R26, CTRL_ALU(1)       ; &xq[pair_off] (4B aligned on P3!)
    S_SHF_R_U32_I       R24, R19, 5, CTRL_ALU(6)            ; blk = off >> 5
    S_IMAD_WIDE_U32_I   R34, R24, 8, R28, CTRL_ALU(4)       ; &xds[blk]

    S_FMUL_R            R14, R14, R18, CTRL_WAIT(1, 6)
    S_FMUL_R            R14, R14, R15, CTRL_WAIT(2, 6)      ; v = x_new * rrms * norm_w

    S_FMAX_ABS_R        R16, RZ, R14, CTRL_ALU(1)
    S_MOV_R             R17, R14, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R24, R16, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R25, R17, _d, CTRL_WR(1, 4)
        S_FMAX_R        R16, R16, R24, CTRL_WAIT(1, 1)
        S_FADD_R        R17, R17, R25, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_I            R12, R16, F32_INV_127, CTRL_ALU(6)
    S_F2F_F16_F32       R11, R12, CTRL_WR(0, 1)
    S_F2F_F16_F32       R13, R17, CTRL_WR(1, 4)
    S_F16_TO_F32_H0     R12, R11, CTRL_WAIT(1, 1)
    S_F16_TO_F32_H0     R13, R13, CTRL_WAIT(2, 9)
    S_FMUL_I            R13, R13, F32_EIGHTH, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R25, R16, CTRL_WR(2, 1)
    S_FSETP_R           CMP_GT, P2, R16, RZ, CTRL_ALU(4)
    S_STG_E_64          R34, 0, R12, CTRL_RD(5, 1), PRED_P5
    S_FMUL_I            R25, R25, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R25, R25, RZ, P2, CTRL_ALU(6)

    S_FMUL_R            R14, R14, R25, CTRL_ALU(6)
    S_F2I_S32_RN        R14, R14, CTRL_WR(0, 4)
    S_IMIN_S32_I        R14, R14, 127, CTRL_WAIT(1, 6)
    S_IMAX_S32_I        R14, R14, -127, CTRL_ALU(6)
    ; Pack 4 consecutive s8 bytes from lanes (4k,4k+1,4k+2,4k+3) into one 32-bit STG.E!
    S_SHFL_BFLY         R20, R14, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R21, R14, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R22, R14, 3, CTRL_WR(2, 4)
    S_PRMT_I            R14, R14, 0x0040, R20, CTRL_WAIT(1, 1)
    S_PRMT_I            R21, R21, 0x0040, R22, CTRL_WAIT(6, 6)
    S_PRMT_I            R14, R14, 0x5410, R21, CTRL_ALU(6)
    S_STG_E             R32, 0, R14, CTRL_RD(5, 2), PRED_P3
    S_IADD3_I           R19, R19, 1024, RZ, CTRL_ALU(6)
    S_BRA               .arn_q_lp, PRED_PT, CTRL_ALU(5)

.arn_done:
    S_NOP               CTRL_WAIT(32, 2)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
