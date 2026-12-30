; GB10 resident 8-token tiled Q4_K / Q5_K projection kernels.
; IDs 15 (k_gb_q4k_tile) and 19 (k_gb_q5k_tile): one warp per row, 128
; threads, 8 f32 token positions at X0+t*0x80000 / Y0+t*0x80000.  Each
; 256-value block loads and unpacks the quant weight once and accumulates
; all eight token positions in registers R48..R55.
;
; Register plan (R0..R61, no vector destination above R59):
;   R0 lane, R1 row, R2 MAGIC_B0, R3 block counter, R4 MAGIC_B1,
;   R5 MAGIC_B0H (Q4) or temp (Q5), R6:R7 header ptr, R8:R9 X ptr,
;   R10:R11 qs ptr, R12..R15 header load then dot temps,
;   R16..R23 X buffer A (lo/hi), R24..R27 low weights, R28..R31 high
;   weights, R32..R35 scales sA/sB/sC/sD, R36..R39 + R56..R59 X buffer B
;   (lo/hi), R40 MAGIC_B1H (Q4) or temp (Q5), R41 qs word, R42:R43 qh ptr
;   (Q5), R44 qh word / scale temp, R45 d, R46 dmin, R47 constant 1,
;   R48..R55 token accumulators, R60/R61 unpack and dot temps.
;
; Scoreboard barriers: 0 weight loads, 1 every LDG read, 2/3 X buffer A
; lo/hi, 4/5 X buffer B lo/hi.  Every LDG names read barrier 1 and the
; end-of-block pointer update waits on it before rewriting any pointer.
%ifndef GB_WIDE_INC
%define GB_WIDE_INC
%ifdef GB_RESIDENT

; Exact per-token dot product over one unpacked block.  The operation
; tree and rounding order match EMIT_Q4K_COMPUTE_BLK / WIDE_Q5F_DOT:
;   low  dot = (w0*x0 + w2*x2) + (w1*x1 + w3*x3)
;   low  sum = (x0+x1) + (x2+x3)
;   high dot = (w4*x4 + w6*x6) + (w5*x5 + w7*x7)
;   high sum = (x4+x5) + (x6+x7)
;   dot = sA*low_dot + sC*high_dot; mn = sB*low_sum + sD*high_sum
;   acc = d*dot + acc; acc = -dmin*mn + acc
; Args: %1 accumulator, %2 lo X base, %3 hi X base, %4 lo wait mask,
;       %5 hi wait mask.  Stalls satisfy SM120 fixed-latency spacing.
%macro GB_TILE_DOT 5
    S_FMUL_R            R12, R24, (%2), CTRL_WAIT(%4, 1)
    S_FMUL_R            R13, R25, ((%2)+1), CTRL_ALU(1)
    S_FMUL_R            R60, R28, (%3), CTRL_WAIT(%5, 1)
    S_FMUL_R            R61, R29, ((%3)+1), CTRL_ALU(1)
    S_FFMA_R            R12, R26, ((%2)+2), R12, CTRL_ALU(1)
    S_FFMA_R            R13, R27, ((%2)+3), R13, CTRL_ALU(1)
    S_FADD_R            R14, (%2), ((%2)+1), CTRL_ALU(1)
    S_FADD_R            R15, ((%2)+2), ((%2)+3), CTRL_ALU(1)
    S_FFMA_R            R60, R30, ((%3)+2), R60, CTRL_ALU(1)
    S_FADD_R            R12, R12, R13, CTRL_ALU(1)
    S_FFMA_R            R61, R31, ((%3)+3), R61, CTRL_ALU(1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(1)
    S_FADD_R            R13, (%3), ((%3)+1), CTRL_ALU(1)
    S_FMUL_R            R12, R32, R12, CTRL_ALU(1)
    S_FADD_R            R15, ((%3)+2), ((%3)+3), CTRL_ALU(1)
    S_FADD_R            R60, R60, R61, CTRL_ALU(1)
    S_FMUL_R            R14, R33, R14, CTRL_ALU(2)
    S_FADD_R            R13, R13, R15, CTRL_ALU(1)
    S_FFMA_R            R12, R34, R60, R12, CTRL_ALU(3)
    S_FFMA_R            R14, R35, R13, R14, CTRL_ALU(1)
    S_FFMA_R            %1, R45, R12, %1, CTRL_ALU(4)
    S_FFMA_NEGA_R       %1, R46, R14, %1, CTRL_ALU(1)
%endmacro

; X loads for token %1 into buffer A (bars 2/3) or B (bars 4/5).
%macro GB_TILE_LOAD_A 1
    S_LDG_E_128_L2EL    R16, R8, ((%1)*0x80000), CTRL_WR_RD_WAIT(2, 1, 0, 1)
    S_LDG_E_128_L2EL    R20, R8, ((%1)*0x80000 + 128), CTRL_WR_RD_WAIT(3, 1, 0, 1)
%endmacro
%macro GB_TILE_LOAD_B 1
    S_LDG_E_128_L2EL    R36, R8, ((%1)*0x80000), CTRL_WR_RD_WAIT(4, 1, 0, 1)
    S_LDG_E_128_L2EL    R56, R8, ((%1)*0x80000 + 128), CTRL_WR_RD_WAIT(5, 1, 0, 1)
%endmacro

; Q4_K block unpack: R12..R15 header (d/dmin + 12 scale bytes) and R41 qs
; word become R24..R31 weights, R32..R35 scales/min, R45 d, R46 dmin.
; P4=(lane>=16), P5=((lane&8)!=0); SEL reproduces the original predicated
; scale-byte overrides and right shifts without stateful predicates.
%macro GB_TILE_Q4_UNPACK 0
    S_SHF_R_U32_I       R44, R13, 2, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R38, R14, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, R15, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R41, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R41, 0x000f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_I            R44, R44, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R38, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_3I           R25, R41, 0x0f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R60, 0x000f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R60, 0x0f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R44, R15, 0x0f0f0f0f, R44, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R39, R39, 0x0f0f0f0f, R38, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R28, R41, 0x00f0, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R29, R41, 0xf000, R40, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R30, R60, 0x00f0, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SEL_R             R44, R44, R13, PRED_P4, CTRL_ALU(1)
    S_SEL_R             R39, R39, R14, PRED_P4, CTRL_ALU(1)
    S_LOP3_3I           R31, R60, 0xf000, R40, LOP3_AB_OR_C, CTRL_ALU(1)
    S_F16_TO_F32_H0     R45, R12, CTRL_ALU(1)
    S_F16_TO_F32_H1     R46, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R38, R44, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R39, 16, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_SEL_R             R44, R38, R44, PRED_P5, CTRL_ALU(1)
    S_SEL_R             R39, R61, R39, PRED_P5, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R28, R28, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R29, R29, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
    S_LOP3_3I           R32, R44, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R39, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R44, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R39, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_B0H, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_B1H, CTRL_ALU(1)
%endmacro

; Q5_K block unpack: R44 qh word gets its P4/P5 conditional shifts via
; SEL, then 5-bit low/high nibble weights are formed with the qh bit
; masks and scale extraction is identical to Q4_K.
%macro GB_TILE_Q5_UNPACK 0
    S_SHF_R_U32_I       R60, R44, 4, CTRL_WAIT(1, 1)
    S_SHF_R_U32_I       R5, R13, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R40, R14, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R38, R15, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, R41, 4, CTRL_ALU(1)
    S_SEL_R             R44, R60, R44, PRED_P4, CTRL_ALU(1)
    S_LOP3_I            R5, R5, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R40, R40, 0x30303030, LOP3_AND, CTRL_ALU(1)
    S_F16_TO_F32_H0     R45, R12, CTRL_ALU(1)
    S_F16_TO_F32_H1     R46, R12, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R44, 2, CTRL_ALU(1)
    S_LOP3_3I           R5, R15, 0x0f0f0f0f, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R38, R38, 0x0f0f0f0f, R40, LOP3_AB_OR_C, CTRL_ALU(3)
    S_SEL_R             R44, R60, R44, PRED_P5, CTRL_ALU(1)
    S_SEL_R             R5, R5, R13, PRED_P4, CTRL_ALU(1)
    S_SEL_R             R38, R38, R14, PRED_P4, CTRL_ALU(3)
    S_LOP3_I            R24, R44, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, R44, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R40, R5, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, R38, 16, CTRL_ALU(2)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SEL_R             R5, R40, R5, PRED_P5, CTRL_ALU(1)
    S_SEL_R             R38, R39, R38, PRED_P5, CTRL_ALU(2)
    S_LOP3_3I           R41, R41, 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R44, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R32, R5, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R33, R38, 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R34, R5, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_SHF_R_U32_I       R60, R41, 16, CTRL_ALU(1)
    S_SHF_R_U32_I       R61, R44, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R41, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R41, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R28, R44, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R60, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R60, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R29, R44, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R30, R61, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R31, R61, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R35, R38, 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R32, R32, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R33, R33, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R34, R34, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R35, R35, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R28, R28, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R29, R29, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R30, R30, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R31, R31, F32_NEG_MAGIC_B1, CTRL_ALU(1)
%endmacro

; Kernel %1, quant type %2 (4 or 5).
%macro GB_TILE_KERNEL 2
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    GB_BF16_PREFIX_TILE

    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_bytes
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; W lo
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)          ; W hi
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; X0 lo
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)          ; X0 hi

    S_SHF_R_U32_I       R5, R0, 5, CTRL_ALU(6)          ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R5, CTRL_ALU(6)      ; row

    S_LOP3_I            R5, R3, 255, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R5, 0, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(6)          ; n_blocks
    S_ISETP_U32_I       CMP_EQ, P1, R3, 0, CTRL_YLD(13)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(2)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(2)

    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)     ; W row base
%if %2 == 4
    S_SHL_I             R5, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6)     ; qs ptr
%else
    S_SHL_I             R5, R0, 2, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 48, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R6, CTRL_ALU(6)     ; qs ptr
    S_LOP3_I            R5, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R5, R5, 2, CTRL_ALU(6)
    S_IADD3_I           R5, R5, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R5, 1, R6, CTRL_ALU(6)     ; qh ptr
%endif
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R12, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R5, 1, R8, CTRL_ALU(6)      ; X0 lane base

    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
%if %2 == 4
    S_MOV_I             R5, F32_MAGIC_B0H, CTRL_ALU(1)
    S_MOV_I             R40, F32_MAGIC_B1H, CTRL_ALU(1)
%endif
    S_MOV_I             R47, 1, CTRL_ALU(1)
    %assign ti 0
    %rep 8
        S_MOV_I         (R48+ti), F32_ZERO, CTRL_ALU(1)
        %assign ti ti+1
    %endrep

%%block:
%if %2 == 4
    S_LDG_E_128         R12, R6, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E             R41, R10, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
%else
    S_LDG_E_128         R12, R6, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E             R41, R10, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
    S_LDG_E             R44, R42, 0, CTRL_WR_RD_WAIT(0, 1, 0, 1)
%endif
    GB_TILE_LOAD_A      0
%if %2 == 4
    GB_TILE_Q4_UNPACK
%else
    GB_TILE_Q5_UNPACK
%endif

    %assign ti 0
    %rep 8
        %if ti < 7
            %assign tn (ti + 1)
            %if (tn % 2) = 0
                GB_TILE_LOAD_A tn
            %else
                GB_TILE_LOAD_B tn
            %endif
        %endif
        %if (ti % 2) = 0
            GB_TILE_DOT (R48+ti), R16, R20, 4, 8
        %else
            GB_TILE_DOT (R48+ti), R36, R56, 16, 32
        %endif
        %assign ti ti+1
    %endrep

%if %2 == 4
    S_IMAD_WIDE_U32_I   R6, R47, Q4K_BLOCK_BYTES, R6, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R10, R47, Q4K_BLOCK_BYTES, R10, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R6, R47, Q5K_BLOCK_BYTES, R6, CTRL_WAIT(2, 6)
    S_IMAD_WIDE_U32_I   R10, R47, Q5K_BLOCK_BYTES, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R42, R47, Q5K_BLOCK_BYTES, R42, CTRL_ALU(6)
%endif
    S_IMAD_WIDE_U32_I   R8, R47, 1024, R8, CTRL_ALU(6)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               %%block, PRED_P1, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)          ; Y0 lo
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)          ; Y0 hi
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)      ; Y row

    %assign ti 0
    %rep 8
        %assign dist 16
        %rep 5
            S_SHFL_BFLY     R60, (R48+ti), dist, CTRL_WR(1, 4)
            S_FADD_R        (R48+ti), (R48+ti), R60, CTRL_WAIT(2, 6)
            %assign dist (dist >> 1)
        %endrep
        S_STG_E             R6, (ti*0x80000), (R48+ti), CTRL_ALU(6), PRED_P0
        %assign ti ti+1
    %endrep
    FINISH
%endmacro

GB_TILE_KERNEL k_gb_q4k_tile, 4
GB_TILE_KERNEL k_gb_q5k_tile, 5

%endif
%endif
