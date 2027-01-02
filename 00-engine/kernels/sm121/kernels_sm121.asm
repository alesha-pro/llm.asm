; SM120 Qwen4 backbone kernel pack: 15 default / 32 resident kernels in the
; shared GB10 ABI.
; Wrapper is assembled from the qwen35-moe directory so the upstream
; kernels.asm and its includes resolve unchanged.
%ifdef GB_RESIDENT
%define k_gemv_q8_1w k_gb_original_q8
; Four-row coalesced store relay shared by GB10 kernels. After a warp
; reduction/butterfly, lane 0 of each warp stages its row result in
; SMEM[4*(row&3)]; only warp 0 lane 0 survives to issue one aligned
; STG.E.128 from an already-calculated row address. Assumes no residual or
; add-residual flags are active, rows are a multiple of 4, 128 threads per
; CTA (4 warps), and Y is 16-byte aligned. Destroys R12, R16-R19, P0.
%macro GB_GATHER4 3
    S_ISETP_U32_I       CMP_EQ, P0, %2, 0, CTRL_YLD(13)
    S_LOP3_I            R12, %1, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R12, R12, 2, CTRL_ALU(6)
    S_STS               R12, 0, %3, CTRL_RD(3, 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LOP3_R            R12, R12, %2, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, ALU
    S_LDS_128           R16, RZ, 0, CTRL_WR(0, 1)
    S_NOP               CTRL_WAIT(1, 6)
%endmacro

; Appended F32 router CTAs for the shared expert gate/up launch: 384 CTAs
; per token (up to 3072 CTAs). Each token's shared-expert CTAs 0..127 run
; the original Q8_0 gate+up path, four rows per CTA; each F32 router CTA
; 128..383 computes one row of the raw F32 256x2048 router matrix (row =
; local CTA - 128), 128 threads, K=2048 hard-coded, same arithmetic order
; as k_gemv_f32_4w. Adjacent CTAs reference the same weights, but each
; issues its own load. W from c0+0x190 (args+48), X from c0+0x168
; (args+8), Y from c0+0x198 (args+56). Uses only R0..R61; R2/R4/R6 are
; even pointer pairs and the 128-bit load destinations are 4-aligned.
%macro GB_ROUTER_TAIL 0
    ; c0+0x184 tile token count: 8 interleaves token = CTAID_X & 7 and
    ; local = CTAID_X >> 3; every scalar flag keeps token 0, local = CTAID_X.
    S_MOV_C0            R54, 0x184, CTRL_WAIT(3, 1)     ; tile flag; wait S2R bars 0+1
    S_ISETP_U32_I       CMP_EQ, P2, R54, 8, CTRL_ALU(7)
    S_MOV_I             R54, 0, CTRL_ALU(6)             ; scalar token, 13-cycle guard
    S_LOP3_I            R54, R1, 7, LOP3_AND, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R1, R1, 3, CTRL_ALU(6), PRED_P2
    S_ISETP_U32_I       CMP_LT, P0, R1, 128, CTRL_YLD(13)
    S_BRA               %%normal, PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R42, R0, 5, CTRL_ALU(6)         ; warp
    S_SHL_I             R43, R0, 4, CTRL_ALU(6)         ; tid * 16
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IADD3_I           R1, R1, -128, RZ, CTRL_ALU(6)   ; row

    S_MOV_C0            R2, 0x190, CTRL_ALU(1)          ; Wrouter
    S_MOV_C0            R3, 0x194, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R1, 8192, R2, CTRL_ALU(6)   ; W + row*8192
    S_IMAD_WIDE_U32_I   R2, R43, 1, R2, CTRL_ALU(6)     ; W + tid*16

    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; X
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R43, 1, R4, CTRL_ALU(6)     ; X + tid*16
    S_IMAD_WIDE_U32_I   R4, R54, 0x80000, R4, CTRL_ALU(6) ; X + token*0x80000

    S_MOV_C0            R6, 0x198, CTRL_ALU(1)          ; Yrouter
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(6)      ; Y + row*4
    S_IMAD_WIDE_U32_I   R6, R54, 0x80000, R6, CTRL_ALU(6) ; Y + token*0x80000

    S_MOV_I             R40, F32_ZERO, CTRL_ALU(1)      ; even accumulator
    S_MOV_I             R41, F32_ZERO, CTRL_ALU(1)      ; odd accumulator

    %assign ri 0
    %rep 4
        S_LDG_E_128      (8 + 8*ri), R2, (2048*ri), CTRL_WR(ri, 1)
        S_LDG_E_128_L2EL (12 + 8*ri), R4, (2048*ri), CTRL_WR(ri, 1)
        %assign ri ri+1
    %endrep

    %assign ri 0
    %rep 4
        %assign wb (8 + 8*ri)
        %assign xb (12 + 8*ri)
        S_FFMA_R         R40, (wb + 0), (xb + 0), R40, CTRL_WAIT((1 << ri), 1)
        S_FFMA_R         R41, (wb + 1), (xb + 1), R41, CTRL_ALU(3)
        S_FFMA_R         R40, (wb + 2), (xb + 2), R40, CTRL_ALU(1)
        S_FFMA_R         R41, (wb + 3), (xb + 3), R41, CTRL_ALU(5)
        %assign ri ri+1
    %endrep

    S_FADD_R            R29, R40, R41, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R14, R42, 2, CTRL_ALU(6)
    S_STS               R14, 0, R29, CTRL_RD(RB120(3), 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_ISETP_U32_I       CMP_NE, P0, R42, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_LDS_128           R20, RZ, 0, CTRL_WR(0, 1)
    S_FADD_R            R29, R20, R21, CTRL_WAIT(1, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R29, R29, R22, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%%normal:
%endmacro

; GB10 co-launch prefix: c0[0x1a0] counts extra CTAs that compute BF16
; projection rows r = 4*CTAID_X + warp (W0 for r<512, else W1 row r-512) over
; x[0:2048] and store FP32 out[r]. Normal CTAs subtract the count from CTAID_X
; and continue the original kernel with R0/R1 preserved. Prefix CTAs use no
; SMEM until GB_GATHER4 and exit without FINISH.
; %1 selects the token layout: 0 keeps the original single-token prefix
; (head_ctas threshold and binary-exact legacy bytes); 8 renders the tile
; prefix, where each prefix CTA processes four rows of one token (token
; CTAID_X&7 selects the +token<<19 X/Y offset, original prefix CTA is
; CTAID_X>>3) and projection CTAs subtract 8*head_ctas. %2=1 splits that
; projection CTA offset into IQ4 pair p (R46=2*(R1&3)) and row CTA (R1>>2);
; wide tile kernels call with the default 0.
%macro GB_BF16_PREFIX_BODY 2
    S_MOV_C0            R2, 0x1a0, CTRL_WAIT(3, 6)
%if %1 == 8
    S_SHL_I             R3, R2, 3, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R1, R3, CTRL_YLD(13)
%else
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
%endif
    S_BRA               %%bf_normal, PRED_P0, CTRL_ALU(5)

%if %1 == 8
    S_LOP3_I            R45, R1, 7, LOP3_AND, CTRL_ALU(3)
    S_SHF_R_U32_I       R1, R1, 3, CTRL_ALU(2)
    S_SHL_I             R45, R45, 19, CTRL_ALU(6)
%endif
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R1, R1, 4, R3, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_GE, P1, R1, 512, CTRL_YLD(13)
    S_MOV_C0            R4, 0x1a8, CTRL_ALU(6)
    S_MOV_C0            R5, 0x1ac, CTRL_ALU(6)
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_R             R4, R6, CTRL_ALU(6), PRED_P1
    S_MOV_R             R5, R7, CTRL_ALU(6), PRED_P1
    S_MOV_R             R3, R1, CTRL_ALU(6)
    S_IADD3_I           R3, R1, -512, RZ, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R4, R3, 4096, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R0, 2, R4, CTRL_ALU(6)
    S_MOV_C0            R6, 0x1b8, CTRL_ALU(6)
    S_MOV_C0            R7, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)
%if %1 == 8
    S_IMAD_WIDE_U32_I   R6, R45, 1, R6, CTRL_ALU(6)
%endif

    S_MOV_I             R29, F32_ZERO, CTRL_ALU(6)
    S_MOV_I             R3, 8, CTRL_ALU(6)
    S_MOV_I             R10, 1, CTRL_ALU(6)
%%bf16_lp:
    %assign %%b 0
    %rep 8
        S_LDG_E_U16     (R20+%%b), R8, %%b*64, CTRL_WR(%%b/4, 1)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep 8
%ifmacro S_LDG_E_L2EL 4
        S_LDG_E_L2EL    (R36+%%b), R6, %%b*128, CTRL_WR(%%b/4, 2)
%else
        S_LDG_E         (R36+%%b), R6, %%b*128, CTRL_WR(%%b/4, 2)
%endif
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep 8
        %if %%b % 4 = 0
            S_SHL_I     (R20+%%b), (R20+%%b), 16, CTRL_WAIT(1 << (%%b/4), 1)
        %else
            S_SHL_I     (R20+%%b), (R20+%%b), 16, CTRL_ALU(1)
        %endif
        %assign %%b %%b+1
    %endrep
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R10, 512, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R10, 1024, R6, CTRL_ALU(6)
    %assign %%b 0
    %rep 8
        S_FFMA_R        R29, (R20+%%b), (R36+%%b), R29, CTRL_ALU(4)
        %assign %%b %%b+1
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)
    S_BRA               %%bf16_lp, PRED_P0, CTRL_ALU(5)

    REDUCE              R29, R2, S_FADD_R
    GB_GATHER4          R1, R0, R29
    S_MOV_C0            R2, 0x1c0, CTRL_ALU(6)
    S_MOV_C0            R3, 0x1c4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R1, 4, R2, CTRL_ALU(6)
%if %1 == 8
    S_IMAD_WIDE_U32_I   R2, R45, 1, R2, CTRL_ALU(6)
%endif
    S_STG_E_128         R2, 0, R16, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(6)
%%bf_normal:
%if %1 == 8
    S_IMAD_I            R1, R2, -8, R1, CTRL_ALU(6)
%if %2 == 1
    S_LOP3_I            R46, R1, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R1, R1, 2, CTRL_ALU(6)
    S_SHL_I             R46, R46, 1, CTRL_ALU(6)
%endif
%else
    S_IMAD_I            R1, R2, -1, R1, CTRL_ALU(6)
%endif
%endmacro

%macro GB_BF16_PREFIX 0
    GB_BF16_PREFIX_BODY 0, 0
%endmacro
%macro GB_BF16_PREFIX_TILE 0-1 0
    GB_BF16_PREFIX_BODY 8, %1
%endmacro

; Q4_K/Q5_K/Q6_K one-warp-per-row epilogue: gather four row results and
; write Y[batch*M + row] as one 128-bit store. R1=row, R29=result,
; R37=batch, C0[0x170]=Y base, C0[0x178]=M.
%macro GB_PACK4_STG 0
    GB_GATHER4          R1, R0, R29
    S_MOV_C0            R6, 0x170, CTRL_WAIT(WB120(1), 1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)
    S_IMAD_R            R12, R37, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_WAIT(1, 6)
    S_STG_E_128         R6, 0, R16, CTRL_ALU(6)
    FINISH
%endmacro
%endif
%ifdef GB_RESIDENT
; ID11 rank pointer table: publish gate/up/down expert pointers for ranks 0..7.
; Args: +40 Wtable[24] u64, +48 gate_base, +56 up_base, +64 down_base,
; +72 u32 gate_stride_bytes, +76 u32 down_stride_bytes. R18=id, R0=rank,
; R1=CTAID_X token slice (0 for single-token calls).
%macro GB_RANK_TABLE 0
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)         ; Wtable lo
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)         ; Wtable hi
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)         ; gate_base lo
    S_MOV_C0            R27, 0x194, CTRL_ALU(1)         ; gate_base hi
    S_MOV_C0            R28, 0x198, CTRL_ALU(1)         ; up_base lo
    S_MOV_C0            R29, 0x19c, CTRL_ALU(1)         ; up_base hi
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(1)         ; down_base lo
    S_MOV_C0            R31, 0x1a4, CTRL_ALU(1)         ; down_base hi
    S_MOV_C0            R32, 0x1a8, CTRL_ALU(1)         ; gate_stride_bytes
    S_MOV_C0            R33, 0x1ac, CTRL_ALU(1)         ; down_stride_bytes
    S_LOP3_I            R34, R18, 255, LOP3_AND, CTRL_ALU(6) ; id & 255
    S_IMAD_WIDE_U32_I   R24, R1, 0x80000, R24, CTRL_ALU(4) ; Wtable + token slice
    S_IMAD_WIDE_U32_I   R24, R0, 8, R24, CTRL_ALU(1)    ; Wtable + rank*8
    S_IMAD_WIDE_U32_R   R36, R34, R32, R26, CTRL_ALU(1) ; gate + id*stride
    S_IMAD_WIDE_U32_R   R38, R34, R32, R28, CTRL_ALU(1) ; up + id*stride
    S_IMAD_WIDE_U32_R   R40, R34, R33, R30, CTRL_ALU(6) ; down + id*stride
    S_STG_E_64          R24, 0,   R36, CTRL_ALU(1)
    S_STG_E_64          R24, 64,  R38, CTRL_ALU(1)
    S_STG_E_64          R24, 128, R40, CTRL_ALU(6)
%endmacro
%endif
%include "kernels.asm"
%ifdef GB_RESIDENT
%undef k_gemv_q8_1w
%endif

section .rodata align=256

; The six IQ matvec IDs share one warp-per-row kernel. With slot3 zero the
; warp computes one row of a single matrix from slot0. Otherwise the linear
; row splits into an expert rank (slot7 shift) and an expert row (slot6 mask),
; so eight selected experts run in one launch on the original packed bytes.
%ifdef GB_RESIDENT
; IQ3_S DP4A: one 256-value block per warp, eight values per lane. X is the
; packed 16-byte record [8 s8 q, f32 d, 4 pad] at R6 (four records per 32
; input values, produced by gb_pack8). Each raw 110-byte weight block is
; read in place (f16 d, qs, qh, 32 sign bytes, 4 scale bytes). ID21 expands
; each lane's sign byte into signed-byte masks with PRMT to transform two
; 4-byte grid lookups in registers, then IDP4A accumulates against q bytes
; directly, no SMEM.
; Raw W field loads for one 110-byte IQ3_S block at R4 + offset. Address
; pairs R22, R32, R48, R36 are shared by both blocks; offset adds the block
; stride (0 or 110) to every immediate.
%macro GB_IQ3S_LOADW 6
    S_LDG_E_U16 %1,R4,(%6),CTRL_WR(1,2)
    S_LDG_E_U16 %2,R22,(%6)+2,CTRL_WR(1,2)
    S_LDG_E_U8  %3,R32,(%6)+74,CTRL_WR(1,2)
    S_LDG_E_U8  %4,R48,(%6)+66,CTRL_WR(1,2)
    S_LDG_E_U8  %5,R36,(%6)+106,CTRL_WR(1,2)
%endmacro

; One 256-value block epilogue: XOR/add signed grids, DP4A, scale by d_w*scale
; then d_x, and fold into R20. %11 is the barrier wait mask.
%macro GB_IQ3S_CONSUME 11
    S_LOP3_R            %1,%1,%5,LOP3_XOR,CTRL_WAIT(%11,1)
    S_LOP3_R            %2,%2,%6,LOP3_XOR,CTRL_ALU(4)
    S_IADD3_R           %1,%1,%7,RZ,CTRL_ALU(1)
    S_IADD3_R           %2,%2,%8,RZ,CTRL_ALU(4)
    S_IDP4A_S8          R21,%1,%3,RZ,CTRL_ALU(5)
    S_IDP4A_S8          R21,%2,%4,R21,CTRL_ALU(5)
    S_I2F_S32           R21,R21,CTRL_ALU(6)
    S_FMUL_R            R21,R21,%9,CTRL_ALU(4)
    S_FMUL_R            R21,R21,%10,CTRL_ALU(4)
    S_FADD_R            R20,R20,R21,CTRL_ALU(1)
%endmacro

%macro GB_IQ3S_DP 0
    ; Lane-only factors hoisted out of the K block loop: R50=1,
    ; R51=(lane&3)<<1 (qh shift), R52=lane&4 (scale shift),
    ; R53=lane>>2, R54=lane>>3.
    S_LOP3_I            R51,R0,3,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_I       R53,R0,2,CTRL_ALU(1)
    S_SHF_R_U32_I       R54,R0,3,CTRL_ALU(1)
    S_LOP3_I            R52,R0,4,LOP3_AND,CTRL_ALU(1)
    S_MOV_I             R50,1,CTRL_ALU(1)
    S_SHL_I             R51,R51,1,CTRL_ALU(1)
    ; R19 is zero at entry. A paired iteration needs two blocks: skip the
    ; pair loop when R19 + 512 > K (R12). R19 is a multiple of 256.
    S_IADD3_I           R27,R19,512,RZ,CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT,P0,R27,R12,CTRL_YLD(13)
    S_BRA               %%tail_check,PRED_P0,CTRL_ALU(5)

%%pair:
    ; Both 110-byte blocks share address pairs; block 1 uses +110 immediate
    ; offsets. X records are 16 bytes each, 512 bytes apart per block.
    S_IMAD_WIDE_U32_I   R22,R0,2,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32,R0,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48,R53,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36,R54,1,R4,CTRL_ALU(1)
    S_LDG_E_128         R40,R6,0,CTRL_WR(0,2)
    S_LDG_E_128         R44,R6,512,CTRL_WR(0,2)
    GB_IQ3S_LOADW       R24,R27,R26,R29,R25,0
    GB_IQ3S_LOADW       R14,R15,R16,R17,R18,110
    ; Next-pair bound computed before the bar 1 wait: R19+1024 <= K.
    S_IADD3_I           R55,R19,1024,RZ,CTRL_ALU(1)
    ; Both blocks' raw W fields are in flight on bar 1. Decode block 0 and
    ; block 1 back to back; grid lookups overlap each other and later decode.
    S_SHF_R_U32_R       R29,R29,R51,CTRL_WAIT(2,1)
    S_SHF_R_U32_R       R17,R17,R51,CTRL_ALU(1)
    S_SHF_R_U32_I       R28,R27,8,CTRL_ALU(1)
    S_SHF_R_U32_I       R13,R15,8,CTRL_ALU(1)
    S_LOP3_I            R1,R26,15,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R59,R16,15,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_I       R2,R26,4,CTRL_ALU(1)
    S_LOP3_I            R27,R27,255,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R15,R15,255,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_I       R60,R16,4,CTRL_ALU(1)
    S_SHF_R_U32_R       R25,R25,R52,CTRL_ALU(1)
    S_SHF_R_U32_R       R18,R18,R52,CTRL_ALU(1)
    S_F16_TO_F32_H0     R24,R24,CTRL_ALU(1)
    S_F16_TO_F32_H0     R14,R14,CTRL_ALU(1)
    S_LOP3_I            R32,R29,1,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R56,R17,1,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R33,R29,2,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R57,R17,2,LOP3_AND,CTRL_ALU(1)
    S_IMAD_I            R1,R1,0x10204080,RZ,CTRL_ALU(1)
    S_IMAD_I            R27,R32,256,R27,CTRL_ALU(1)
    S_IMAD_I            R15,R56,256,R15,CTRL_ALU(1)
    S_IMAD_I            R28,R33,128,R28,CTRL_ALU(1)
    S_IMAD_I            R13,R57,128,R13,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22,R27,4,R38,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48,R15,4,R38,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32,R28,4,R38,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36,R13,4,R38,CTRL_ALU(1)
    S_IMAD_I            R59,R59,0x10204080,RZ,CTRL_ALU(1)
    S_LDG_E             R34,R22,15488,CTRL_WR(2,2)
    S_LDG_E             R35,R32,15488,CTRL_WR(2,2)
    S_LDG_E             R30,R48,15488,CTRL_WR(3,2)
    S_LDG_E             R31,R36,15488,CTRL_WR(3,2)
    S_IMAD_I            R2,R2,0x10204080,RZ,CTRL_ALU(1)
    S_IMAD_I            R60,R60,0x10204080,RZ,CTRL_ALU(1)
    S_LOP3_I            R25,R25,15,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R18,R18,15,LOP3_AND,CTRL_ALU(1)
    S_PRMT_I            R1,R1,0xba98,RZ,CTRL_ALU(1)
    S_PRMT_I            R59,R59,0xba98,RZ,CTRL_ALU(1)
    S_PRMT_I            R2,R2,0xba98,RZ,CTRL_ALU(1)
    S_PRMT_I            R60,R60,0xba98,RZ,CTRL_ALU(1)
    S_IMAD_I            R25,R25,2,R50,CTRL_ALU(1)
    S_IMAD_I            R18,R18,2,R50,CTRL_ALU(1)
    S_LOP3_I            R3,R1,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R61,R59,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R10,R2,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R11,R60,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_I2F_S32           R25,R25,CTRL_ALU(1)
    S_I2F_S32           R18,R18,CTRL_ALU(4)
    ; R19 += 512 fills the I2F delay slot before the FMULs.
    S_IADD3_I           R19,R19,512,RZ,CTRL_ALU(1)
    S_FMUL_R            R24,R24,R25,CTRL_ALU(1)
    S_FMUL_R            R14,R14,R18,CTRL_ALU(1)
    ; Advance the W pointer after the bar 1 wait cleared its late reads.
    S_IMAD_WIDE_U32_I   R4,R50,220,R4,CTRL_ALU(1)
    ; R55 <= K decides whether another pair follows. The predicate is tested
    ; by the loop branch after two consumes (>13 cycles).
    S_ISETP_U32_R       CMP_LE,P0,R55,R12,CTRL_ALU(1)
    ; Block 0: wait X (bar 0) and grid lookup (bar 2), fold into R20.
    GB_IQ3S_CONSUME     R34,R35,R40,R41,R1,R2,R3,R10,R24,R42,5
    ; Advance the X pointer now that bar 0 cleared the X load late reads.
    S_IMAD_WIDE_U32_I   R6,R50,1024,R6,CTRL_ALU(1)
    ; Block 1: wait its grid lookup (bar 3), fold into R20 after block 0.
    GB_IQ3S_CONSUME     R30,R31,R44,R45,R59,R60,R61,R11,R14,R46,8
    S_BRA               %%pair,PRED_P0,CTRL_ALU(5)

%%tail_check:
    ; One block remains only when R19 < K (odd multiple of 256).
    S_ISETP_U32_R       CMP_GE,P0,R19,R12,CTRL_YLD(13)
    S_BRA               %%done,PRED_P0,CTRL_ALU(5)
    S_LDG_E_128         R40,R6,0,CTRL_WR(0,2)
    S_IMAD_WIDE_U32_I   R22,R0,2,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32,R0,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R48,R53,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36,R54,1,R4,CTRL_ALU(1)
    S_LDG_E_U16         R24,R4,0,CTRL_WR(1,2)
    S_LDG_E_U16         R27,R22,2,CTRL_WR(1,2)
    S_LDG_E_U8          R26,R32,74,CTRL_WR(1,2)
    S_LDG_E_U8          R29,R48,66,CTRL_WR(1,2)
    S_LDG_E_U8          R25,R36,106,CTRL_WR(1,3)
    S_SHF_R_U32_R       R29,R29,R51,CTRL_WAIT(2,1)
    S_LOP3_I            R44,R26,15,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_I       R45,R26,4,CTRL_ALU(1)
    S_SHF_R_U32_I       R28,R27,8,CTRL_ALU(1)
    S_LOP3_I            R27,R27,255,LOP3_AND,CTRL_ALU(1)
    S_SHF_R_U32_R       R25,R25,R52,CTRL_ALU(1)
    S_F16_TO_F32_H0     R24,R24,CTRL_ALU(1)
    S_LOP3_I            R32,R29,1,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R33,R29,2,LOP3_AND,CTRL_ALU(1)
    S_IMAD_I            R44,R44,0x10204080,RZ,CTRL_ALU(1)
    S_IMAD_I            R45,R45,0x10204080,RZ,CTRL_ALU(1)
    S_LOP3_I            R25,R25,15,LOP3_AND,CTRL_ALU(1)
    S_IMAD_I            R27,R32,256,R27,CTRL_ALU(1)
    S_IMAD_I            R28,R33,128,R28,CTRL_ALU(1)
    S_PRMT_I            R44,R44,0xba98,RZ,CTRL_ALU(1)
    S_PRMT_I            R45,R45,0xba98,RZ,CTRL_ALU(1)
    S_IMAD_I            R25,R25,2,R50,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22,R27,4,R38,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32,R28,4,R38,CTRL_ALU(1)
    S_IADD3_I           R19,R19,256,RZ,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4,R50,110,R4,CTRL_ALU(1)
    S_I2F_S32           R25,R25,CTRL_ALU(1)
    S_LDG_E             R34,R22,15488,CTRL_WR(2,2)
    S_LDG_E             R35,R32,15488,CTRL_WR(2,2)
    S_LOP3_I            R46,R44,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I            R47,R45,0x01010101,LOP3_AND,CTRL_ALU(1)
    S_FMUL_R            R24,R24,R25,CTRL_ALU(1)
    S_LOP3_R            R34,R34,R44,LOP3_XOR,CTRL_WAIT(5,1)
    S_LOP3_R            R35,R35,R45,LOP3_XOR,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,R50,512,R6,CTRL_ALU(3)
    S_IADD3_R           R34,R34,R46,RZ,CTRL_ALU(1)
    S_IADD3_R           R35,R35,R47,RZ,CTRL_ALU(4)
    S_IDP4A_S8          R21,R34,R40,RZ,CTRL_ALU(5)
    S_IDP4A_S8          R21,R35,R41,R21,CTRL_ALU(5)
    S_I2F_S32           R21,R21,CTRL_ALU(6)
    S_FMUL_R            R21,R21,R24,CTRL_ALU(4)
    S_FMUL_R            R21,R21,R42,CTRL_ALU(4)
    S_FADD_R            R20,R20,R21,CTRL_ALU(6)
%%done:
%endmacro
%endif

%ifdef GB_RESIDENT
; Refined FP32 division for normal nonzero denominators: MUFU_RCP initial
; estimate then Newton/remainder correction with fused operations.
; num, den, out, tmp_r, tmp_res, one_reg, mufu_bar (out must differ from num/den)
%macro GB_DIV_REFINED 7
    S_MUFU              MUFU_RCP, %4, %2, CTRL_WR(%7, 6)
    S_NOP               CTRL_WAIT((1 << %7), 6)
    S_FFMA_NEGA_R       %5, %2, %4, %6, CTRL_ALU(6)  ; e = -d*r + 1
    S_FFMA_R            %4, %5, %4, %4, CTRL_ALU(6)  ; r = e*r + r
    S_FMUL_R            %3, %1, %4, CTRL_ALU(6)      ; q = n*r
    S_FFMA_NEGA_R       %5, %2, %3, %1, CTRL_ALU(6)  ; res = -d*q + n
    S_FFMA_R            %3, %4, %5, %3, CTRL_ALU(6)  ; q = r*res + q
    S_FFMA_NEGA_R       %5, %2, %3, %1, CTRL_ALU(6)  ; res = -d*q + n
    S_FFMA_R            %3, %4, %5, %3, CTRL_ALU(6)  ; q = r*res + q
%endmacro
%endif

%ifdef GB_RESIDENT
; fast_expf constants (math.S FP32 bits) loaded into R40..R49.
%macro GB_EXP_CONSTANTS 0
    S_MOV_I             R40, 0xc2aeac50, CTRL_ALU(6)  ; F_EXP_LO = -87.3365447504
    S_MOV_I             R41, 0x3fb8aa3b, CTRL_ALU(6)  ; F_LOG2E
    S_MOV_I             R42, 0x3f318000, CTRL_ALU(6)  ; F_LN2_HI
    S_MOV_I             R43, 0xb95e8083, CTRL_ALU(6)  ; F_LN2_LO
    S_MOV_I             R44, 0x3ab60b61, CTRL_ALU(6)  ; F_C6
    S_MOV_I             R45, 0x3c088889, CTRL_ALU(6)  ; F_C5
    S_MOV_I             R46, 0x3d2aaaab, CTRL_ALU(6)  ; F_C4
    S_MOV_I             R47, 0x3e2aaaab, CTRL_ALU(6)  ; F_C3
    S_MOV_I             R48, 0x3f000000, CTRL_ALU(6)  ; F_C2 = 0.5
    S_MOV_I             R49, 0x3f800000, CTRL_ALU(6)  ; 1.0
%endmacro

; exp(-abs(gate)) and sigmoid numerator/denominator shared by k_gb_silu_pack
; and the fused k_gemv_q8_1w path. R18 is the input; R40..R49 hold constants.
%macro GB_SIGMOID_EXP 0
    S_LOP3_I            R20, R18, 0x80000000, LOP3_OR, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P0, R20, R40, CTRL_ALU(6)
    S_FMAX_R            R20, R20, R40, CTRL_ALU(6)
    S_FMUL_R            R21, R20, R41, CTRL_ALU(6)
    S_F2I_S32_RN        R23, R21, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 6)
    S_I2F_S32           R22, R23, CTRL_WR(1, 6)
    S_NOP               CTRL_WAIT(2, 6)
    S_FFMA_NEGA_R       R24, R22, R42, R20, CTRL_ALU(6)
    S_FFMA_NEGA_R       R24, R22, R43, R24, CTRL_ALU(6)
    S_FFMA_R            R25, R44, R24, R45, CTRL_ALU(6)
    S_FFMA_R            R25, R25, R24, R46, CTRL_ALU(6)
    S_FFMA_R            R25, R25, R24, R47, CTRL_ALU(6)
    S_FFMA_R            R25, R25, R24, R48, CTRL_ALU(6)
    S_FFMA_R            R25, R25, R24, R49, CTRL_ALU(6)
    S_FFMA_R            R25, R25, R24, R49, CTRL_ALU(6)
    S_IADD3_I           R26, R23, 127, RZ, CTRL_ALU(6)
    S_SHL_I             R26, R26, 23, CTRL_ALU(6)
    S_FMUL_R            R27, R25, R26, CTRL_ALU(6)
    S_SEL_R             R27, R27, RZ, P0, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P1, R18, RZ, CTRL_ALU(6)
    S_SEL_R             R28, R27, R49, P1, CTRL_ALU(6)
    S_FADD_I            R29, R27, 0x3f800000, CTRL_ALU(6)
%endmacro
%endif

%ifdef GB_RESIDENT
; Resident GB10 IQ readers (IQ_DOT 16/17/18/22): X on barrier 0, independent
; packed weight fields on barrier 1, dependent grid/sign reads on barrier 2.
%macro GB_IQ_HEADER 1
    S_LDG_E_128 R40,R6,0,CTRL_WR(0,1)
    S_LDG_E_128 R44,R6,16,CTRL_WR(0,1)
    S_SHF_R_U32_I R30,R0,2,ALU
    S_LOP3_I R31,R0,3,LOP3_AND,ALU
    S_LDG_E_U16 R24,R4,0,CTRL_WR(1,1)
    %if %1 = 16 || %1 = 18
        %if %1 = 16
            %define PACK_SIZE 66
            ADDR R22,R4,R30,8
            ADDR R32,R22,R31,1
            S_LDG_E_U8 R27,R32,2,CTRL_WR(1,1)
            S_LDG_E_U16 R26,R22,6,CTRL_WR(1,1)
            S_LDG_E_U16 R25,R22,8,CTRL_WR(1,2)
        %else
            %define PACK_SIZE 98
            ADDR R22,R4,R30,4
            ADDR R32,R4,R0,2
            S_LDG_E_U8 R27,R32,2,CTRL_WR(1,1)
            S_LDG_E_U8 R28,R32,3,CTRL_WR(1,1)
            S_LDG_E_U16 R26,R22,66,CTRL_WR(1,1)
            S_LDG_E_U16 R25,R22,68,CTRL_WR(1,2)
        %endif
        S_IMAD_I R26,R25,65536,R26,CTRL_WAIT(2,6)
        S_SHF_R_U32_I R25,R25,12,ALU
        S_IMAD_I R32,R31,7,RZ,ALU
        S_SHF_R_U32_R R26,R26,R32,ALU
        S_LOP3_I R26,R26,127,LOP3_AND,ALU
        ADDR R22,R38,R26,1
        S_LDG_E_U8 R26,R22,0,CTRL_WR(2,1)
        %if %1 = 16
            ADDR R32,R38,R27,8
            S_LDG_E_64 R34,R32,128,CTRL_WR(2,1)
        %else
            ADDR R32,R38,R27,4
            ADDR R50,R38,R28,4
            S_LDG_E R34,R32,14464,CTRL_WR(2,1)
            S_LDG_E R35,R50,14464,CTRL_WR(2,1)
        %endif
    %else
        ADDR R22,R4,R30,1
        %if %1 = 17
            %define PACK_SIZE 74
            S_LDG_E_U8 R25,R22,66,CTRL_WR(1,1)
            ADDR R32,R4,R0,2
            S_LDG_E_U16 R27,R32,2,CTRL_WR(1,2)
            S_SHF_R_U32_I R26,R27,9,CTRL_WAIT(2,6)
            S_LOP3_I R27,R27,511,LOP3_AND,ALU
            ADDR R32,R38,R26,1
            S_LDG_E_U8 R26,R32,0,CTRL_WR(2,1)
            ADDR R22,R38,R27,8
            S_LDG_E_64 R34,R22,2176,CTRL_WR(2,1)
        %else
            %define PACK_SIZE 82
            S_LDG_E_U8 R25,R22,74,CTRL_WR(1,1)
            S_LDG_E_U8 R28,R22,66,CTRL_WR(1,1)
            ADDR R32,R4,R0,1
            S_LDG_E_U8 R27,R32,2,CTRL_WR(1,1)
            S_LDG_E_U8 R26,R32,34,CTRL_WR(1,2)
            S_SHL_I R32,R31,1,CTRL_WAIT(2,6)
            S_SHF_R_U32_R R28,R28,R32,ALU
            S_LOP3_I R28,R28,3,LOP3_AND,ALU
            S_IMAD_I R27,R28,256,R27,ALU
            ADDR R22,R38,R27,8
            S_LDG_E_64 R34,R22,6272,CTRL_WR(2,1)
        %endif
        S_LOP3_I R52,R31,2,LOP3_AND,ALU
        S_SHL_I R52,R52,1,ALU
        S_SHF_R_U32_R R25,R25,R52,ALU
        S_LOP3_I R25,R25,15,LOP3_AND,ALU
    %endif
    HALF R24,R24
    S_MOV_I R52,1,ALU
    S_IMAD_I R25,R25,2,R52,ALU
    S_I2F_S32 R25,R25,CTRL_ALU(6)
    S_FMUL_R R24,R24,R25,ALU
    %if %1 = 18
        S_FMUL_I R24,R24,0x3e800000,ALU
    %else
        S_FMUL_I R24,R24,0x3e000000,ALU
    %endif
    S_MOV_I R36,0x4b000000,ALU
    S_NOP CTRL_WAIT(5,1)
%endmacro

; c0[0x184] tile marker: scalar 0 leaves row unchanged. Marker 8: one CTA
; covers 4 consecutive rows, consecutive CTAs cover the 8 positions of one
; local row group, each using its own rank table.
%macro GB_IQ_TILE_ROW 0
    S_MOV_C0 R17,0x184,CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ,P1,R17,8,CTRL_ALU(5)
    S_SHF_R_U32_I R17,R58,8,CTRL_ALU(1)              ; h = row >> 8
    S_LOP3_I R18,R58,3,LOP3_AND,CTRL_ALU(2)          ; w = row & 3
    S_SHF_R_U32_I R2,R58,5,CTRL_ALU(3)               ; rank band bits
    S_IMAD_I R17,R17,4,R18,CTRL_ALU(2)               ; q = 4*h + w
    S_LOP3_I R18,R2,7,LOP3_AND,CTRL_ALU(3)           ; r = (row>>5) & 7
    S_SHF_R_U32_R R2,R17,R15,CTRL_ALU(5)             ; half = q >> log2(M)
    S_IMAD_I R18,R2,7,R18,CTRL_ALU(2)                ; k = r + 7*half
    S_SHF_R_U32_I R2,R58,2,CTRL_ALU(2)               ; raw token bits
    S_IMAD_R R17,R18,R14,R17,CTRL_ALU(3)             ; newrow = q + k*M
    S_LOP3_I R2,R2,7,LOP3_AND,CTRL_ALU(5)            ; token 0..7
    S_SEL_R R2,R2,RZ,P1,CTRL_ALU(2)                  ; zero for non-tiles
    S_SEL_R R58,R17,R58,P1,CTRL_ALU(3)               ; keep row for non-tiles
    S_IMAD_WIDE_U32_I R6,R2,0x80000,R6,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10,R2,0x80000,R10,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8,R2,0x80000,R8,CTRL_ALU(1)
%endmacro
%endif

%macro GB_PACK_IQ 2
    %ifdef GB_RESIDENT
        %assign GB_IQ_DP21 (%2 = 21)
    %else
        %assign GB_IQ_DP21 0
    %endif
    KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R58,SR_TID_X
    S_SHF_R_U32_I R58,R58,5,ALU      ; warp within CTA
    S_IMAD_I R1,R1,4,R58,ALU         ; linear row = 4*CTA + warp
    S_MOV_R R58,R1,ALU
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    PTR R38,11
    ARG32 R12,4
    ARG32 R13,5
    ARG32 R14,6
    ARG32 R15,7
    ARG32 R16,8
%ifndef GB_RESIDENT
    ADDR R8,R8,R58,4
%endif
    S_LOP3_R R17,R10,R11,LOP3_OR,ALU
    S_ISETP_U32_I CMP_EQ,P0,R17,0,CTRL_YLD(13)
    S_BRA %%single,PRED_P0
%ifdef GB_RESIDENT
    GB_IQ_TILE_ROW
%endif
    S_SHF_R_U32_R R17,R58,R15,ALU    ; rank = linear_row >> shift
    S_IADD3_I R18,R14,-1,RZ,ALU      ; M-1
    S_LOP3_R R2,R58,R18,LOP3_AND,ALU ; row within rank
    ADDR R10,R10,R17,8
    S_LDG_E_64 R4,R10,0,CTRL_WR(0,1) ; W = table[rank]
    S_IMAD_R R18,R17,R16,RZ,ALU      ; rank*input_stride
    S_IMAD_I R18,R0,8,R18,ALU        ; + lane*8 elements
    ; X packing: FP32 uses 4 B/element; IQ3_S DP4A reads packed records at
    ; 2 B/element (8 s8 q + f32 d + pad per 8 values), so halve the lane
    ; and block offsets for type 21 in resident builds.
    ADDR R6,R6,R18,(4-2*GB_IQ_DP21)
    S_NOP CTRL_WAIT(1,6)
    S_BRA %%row_ready
%%single:
    S_MOV_R R2,R58,ALU
    S_IMAD_I R18,R0,8,RZ,ALU
    ADDR R6,R6,R18,(4-2*GB_IQ_DP21)
%%row_ready:
%ifdef GB_RESIDENT
    ADDR R8,R8,R58,4
%endif
    S_IMAD_WIDE_U32_R R4,R2,R13,R4,ALU
    S_MOV_I R19,0,ALU
    S_MOV_I R20,0,ALU
%if GB_IQ_DP21
    GB_IQ3S_DP
%else
    %define GROUPS 8
%%block:
    IQ_DOT %2,0
    S_IADD3_I R19,R19,GROUPS*32,RZ,ALU
    S_MOV_I R32,1,ALU
    ADDR R4,R4,R32,PACK_SIZE
    ; 256 values advance 1024 B (FP32) or 512 B (packed 16-byte records).
    ADDR R6,R6,R32,GROUPS*(128-64*GB_IQ_DP21)
    S_ISETP_U32_R CMP_LT,P0,R19,R12,CTRL_YLD(13)
    S_BRA %%block,PRED_P0
%endif
    REDUCE R20,R21,S_FADD_R
%ifmacro GB_GATHER4 3
    GB_GATHER4 R58,R0,R20
    S_STG_E_128 R8,0,R16,CTRL_ALU(6)
    FINISH
%else
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    PUT R8,0,R20
    FINISH
%endif
%endmacro

GB_PACK_IQ k_gemv_iq2xxs,16
GB_PACK_IQ k_gemv_iq2xs,17
GB_PACK_IQ k_gemv_iq3xxs,18
GB_PACK_IQ k_gemv_iq3s,21
GB_PACK_IQ k_gemv_iq2s,22
GB_PACK_IQ k_gemv_iq1m,29

%ifdef GB_RESIDENT
%assign Q8_PLANAR 0

%macro GB_Q8_DP4A_BODY 0
    EMIT_Q8_LOAD_W_SAFE 12, 1, 0
    S_LDG_E_128         R16, R8, 0, CTRL_WR_RD_WAIT(3, 0, 0, 1)

    ; Wait W (bar 1) and X (bar 3); convert W half scale to f32
    S_F16_TO_F32_H0     R20, R15, CTRL_WAIT(10, 1)
    ; Even g shifts the 16-bit-offset window; odd g already aligned
    S_SHF_R_U32_2R      R12, R12, 16, R13, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R13, R13, 16, R14, CTRL_ALU(4), PRED_NP4
    S_IDP4A_S8          R24, R16, R12, RZ, CTRL_ALU(1)
    S_FMUL_R            R21, R20, R18, CTRL_ALU(4)      ; d_w * d_x
    S_IDP4A_S8          R24, R17, R13, R24, CTRL_ALU(5)
    S_I2F_S32           R24, R24, CTRL_WR(4, 2)
    S_IMAD_WIDE_U32_I   R6, R28, 272, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 272, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R28, 512, R8, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
%endmacro

KERNEL k_gemv_q8_1w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R36, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R3, 0x17c, CTRL_ALU(1)          ; K
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va (Q8 packed)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R38, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R39, 0x174, CTRL_ALU(4)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)

    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(7, 1)     ; warp, wait S2R bars
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R14, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_I       CMP_NE, P0, R3, 256, CTRL_YLD(13)
    S_BRA               .q8_generic, PRED_P0, CTRL_ALU(5)

    ; K=256 fast path: one warp computes four consecutive rows 4*r+{0..3},
    ; reusing X once and prefetching all four raw Q8 rows in parallel.
    ; args+40 (Xn) nonzero selects the fused 4-stream HC reduction.
    PTR                 R56, 5
    S_LOP3_R            R16, R56, R57, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R16, 0, CTRL_YLD(13)
    ; Fused tiles dispatch 8 tokens on CTAID_X>>9: R1=4*CTA+warp carries
    ; token R1>>11. R16 keeps that token for P5 (NP5 leaves the OR test's
    ; zero); split the 2048-row local stream before adding warp*2047.
    ; The extra 0x80000 stride selects the token's 512 KiB Xn/Y/X slice.
    S_SHF_R_U32_I       R16, R1, 11, CTRL_ALU(1), PRED_P5
    S_SHL_I             R1, R1, 2, CTRL_ALU(1), PRED_NP5
    S_LOP3_I            R1, R1, 2047, LOP3_AND, CTRL_ALU(5), PRED_P5
    S_IMAD_I            R1, R14, 2047, R1, CTRL_ALU(5), PRED_P5
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Fused tiles write contiguous B*2048 mixed rows; plain uses B*M.
    S_IMAD_R            R14, R36, R2, R1, CTRL_ALU(6), PRED_NP5
    S_IMAD_I            R14, R36, 2048, R1, CTRL_ALU(6), PRED_P5
    S_IMAD_WIDE_U32_I   R38, R14, 4, R38, CTRL_ALU(1)  ; Y row0
    S_IMAD_R            R15, R36, R3, RZ, CTRL_ALU(3)
    S_IMAD_WIDE_U32_I   R56, R16, 0x80000, R56, CTRL_ALU(1) ; Xn token
    S_IMAD_WIDE_U32_I   R38, R16, 0x80000, R38, CTRL_ALU(2) ; Y token
    S_IMAD_WIDE_U32_I   R8, R15, 2, R8, CTRL_ALU(1)    ; X batch offset
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)    ; W row0 base

    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R8, R16, 0x80000, R8, CTRL_ALU(4) ; X token
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1)
    S_IMAD_I            R17, R14, 34, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R15, 8, R17, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 0xfffffffc, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R17, 1, R6, CTRL_ALU(1)   ; scale ptr row0
    S_IMAD_WIDE_U32_I   R6, R18, 1, R6, CTRL_ALU(1)    ; qW ptr row0
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(6)    ; X += 16*lane

    S_LDG_E_128         R16, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R12, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R13, R6, 4, CTRL_WR(1, 1)
    S_LDG_E             R14, R6, 8, CTRL_WR(1, 1), PRED_NP4
    S_LDG_E_U16         R15, R10, 0, CTRL_WR(1, 2)
    S_LDG_E             R20, R6, 272, CTRL_WR(2, 1)
    S_LDG_E             R21, R6, 276, CTRL_WR(2, 1)
    S_LDG_E             R22, R6, 280, CTRL_WR(2, 1), PRED_NP4
    S_LDG_E_U16         R23, R10, 272, CTRL_WR(2, 2)
    S_LDG_E             R24, R6, 544, CTRL_WR(3, 1)
    S_LDG_E             R25, R6, 548, CTRL_WR(3, 1)
    S_LDG_E             R26, R6, 552, CTRL_WR(3, 1), PRED_NP4
    S_LDG_E_U16         R27, R10, 544, CTRL_WR(3, 2)
    S_LDG_E             R28, R6, 816, CTRL_WR(4, 1)
    S_LDG_E             R29, R6, 820, CTRL_WR(4, 1)
    S_LDG_E             R30, R6, 824, CTRL_WR(4, 1), PRED_NP4
    S_LDG_E_U16         R31, R10, 816, CTRL_WR(4, 2)

    S_MOV_I             R32, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R33, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R34, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R35, F32_ZERO, CTRL_ALU(1)

    S_F16_TO_F32_H0     R40, R15, CTRL_WAIT(31, 1)
    S_F16_TO_F32_H0     R41, R23, CTRL_ALU(1)
    S_F16_TO_F32_H0     R42, R27, CTRL_ALU(1)
    S_F16_TO_F32_H0     R43, R31, CTRL_ALU(1)
    S_SHF_R_U32_2R      R12, R12, 16, R13, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R20, R20, 16, R21, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R24, R24, 16, R25, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R28, R28, 16, R29, CTRL_ALU(4), PRED_NP4
    S_SHF_R_U32_2R      R13, R13, 16, R14, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R21, R21, 16, R22, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R25, R25, 16, R26, CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      R29, R29, 16, R30, CTRL_ALU(4), PRED_NP4
    S_IDP4A_S8          R48, R16, R12, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R49, R16, R20, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R50, R16, R24, RZ, CTRL_ALU(1)
    S_IDP4A_S8          R51, R16, R28, RZ, CTRL_ALU(5)
    S_FMUL_R            R44, R40, R18, CTRL_ALU(1)
    S_FMUL_R            R45, R41, R18, CTRL_ALU(1)
    S_FMUL_R            R46, R42, R18, CTRL_ALU(1)
    S_FMUL_R            R47, R43, R18, CTRL_ALU(4)
    S_IDP4A_S8          R48, R17, R13, R48, CTRL_ALU(1)
    S_IDP4A_S8          R49, R17, R21, R49, CTRL_ALU(1)
    S_IDP4A_S8          R50, R17, R25, R50, CTRL_ALU(1)
    S_IDP4A_S8          R51, R17, R29, R51, CTRL_ALU(5)
    S_I2F_S32           R48, R48, CTRL_WR(1, 1)
    S_I2F_S32           R49, R49, CTRL_WR(2, 1)
    S_I2F_S32           R50, R50, CTRL_WR(3, 1)
    S_I2F_S32           R51, R51, CTRL_WR(4, 2)
    S_FFMA_R            R32, R48, R44, R32, CTRL_WAIT(2, 2)
    S_FFMA_R            R33, R49, R45, R33, CTRL_WAIT(4, 2)
    S_FFMA_R            R34, R50, R46, R34, CTRL_WAIT(8, 2)
    S_FFMA_R            R35, R51, R47, R35, CTRL_WAIT(16, 2)
    REDUCE_FP32_PAIR    R32, R33, R52, R53
    REDUCE_FP32_PAIR    R34, R35, R54, R55
    S_BRA               .q8_fused, PRED_P5, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E_128         R38, 0, R32, CTRL_ALU(6)
    S_BRA               .q8_done, PRED_PT, CTRL_ALU(5)

.q8_fused:
    ; Four warps hold the gate outputs for the four 2048-row streams.
    S_SHF_R_U32_I       R12, R1, 11, CTRL_ALU(6)
    S_SHL_I             R12, R12, 4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_STS_128           R12, 0, R32, CTRL_RD(3, 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(6)

    ; Math constants compatible with k_gb_silu_pack.
    GB_EXP_CONSTANTS

    ; lane l: gate at smem (l&15)*4, Xn at f32[R1 + (l&3) + (((l>>2)&3)<<11)].
    S_LOP3_I            R20, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 2, CTRL_ALU(6)
    S_LDS               R18, R20, 0, CTRL_WR(1, 6)
    S_LOP3_I            R21, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R22, R0, 2, CTRL_ALU(6)
    S_LOP3_I            R22, R22, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R22, R22, 11, CTRL_ALU(6)
    S_IADD3_R           R22, R1, R21, R22, CTRL_ALU(6)
    ; Xn batches are contiguous B*8192 f32; add batch offset before byte scaling.
    S_IMAD_I            R22, R36, 8192, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R22, 4, R56, CTRL_ALU(6)
    S_LDG_E             R19, R22, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(6, 6)

    GB_SIGMOID_EXP
    GB_DIV_REFINED      R28, R29, R32, R30, R31, R49, 2
    S_FMUL_R            R33, R32, R19, CTRL_ALU(6)
    %assign fp_dist 4
    %rep 3
        S_SHFL_BFLY     R34, R32, fp_dist, CTRL_WR(1, 6)
        S_SHFL_BFLY     R35, R19, fp_dist, CTRL_WR(2, 6)
        S_FFMA_R        R33, R34, R35, R33, CTRL_WAIT(6, 6)
        %assign fp_dist (fp_dist + 4)
    %endrep
    S_FMUL_I            R33, R33, 0x3e800000, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R0, 4, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R38, R0, 4, R38, CTRL_ALU(6), PRED_P0
    S_STG_E             R38, 0, R33, CTRL_ALU(6), PRED_P0
    FINISH

.q8_generic:
    S_ISETP_U32_I       CMP_EQ, P5, R3, 8192, CTRL_YLD(13)
    S_BRA               .q8_generic_setup, PRED_NP5, CTRL_ALU(5)
    ; K=8192: four warps share one row, each takes 8 consecutive chunks.
    S_LOP3_I            R40, R1, 3, LOP3_AND, CTRL_ALU(6) ; warp in CTA
    S_SHF_R_U32_I       R1, R1, 2, CTRL_ALU(6)            ; row = CTA
.q8_generic_setup:
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Batch offsets: Y += (batch*M + row)*4, X += batch*K*2
    S_IMAD_R            R14, R36, R2, R1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R14, 4, R38, CTRL_ALU(1)
    S_IMAD_R            R15, R36, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 2, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)     ; W row base
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)          ; n_chunks = K / 256

    ; Lane g=lane>>2 (block), sub=lane&3. qW = (34g + 2 + 8sub) & ~3.
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1) ; P4 = odd g
    S_IMAD_I            R17, R14, 34, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R15, 8, R17, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 0xfffffffc, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R17, 1, R6, CTRL_ALU(1)    ; scale ptr = row_base + 34g
    S_IMAD_WIDE_U32_I   R6, R18, 1, R6, CTRL_ALU(1)     ; qW ptr
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(4)     ; X += 16*lane
    S_BRA               .q8_dp4a_lp, PRED_NP5, CTRL_ALU(5)

.q8_split_prep:
    ; K8192: R3 = 32 chunks; each warp takes 8. Offset pointers to its range.
    S_SHF_R_U32_I       R3, R3, 2, CTRL_ALU(6)          ; 8 chunks per warp
    S_SHL_I             R41, R40, 3, CTRL_ALU(6)        ; chunk start = warp*8
    S_SHL_I             R42, R41, 8, CTRL_ALU(6)        ; shared chunk base
    S_IMAD_WIDE_U32_I   R6, R41, 272, R6, CTRL_ALU(6)   ; qW += warp*2176
    S_IMAD_WIDE_U32_I   R10, R41, 272, R10, CTRL_ALU(6) ; scale += warp*2176
    S_IMAD_WIDE_U32_I   R8, R41, 512, R8, CTRL_ALU(6)   ; X += warp*4096
    S_IMAD_I            R42, R0, 4, R42, CTRL_ALU(6)    ; + lane*4

.q8_split_lp:
    ; Four independent chunk load groups per iteration use write barriers 0..3.
    ; Each chunk waits on its own barrier before consuming its loads.
    %assign c 0
    %rep 4
        %assign wb (44 + 4*c)
        %assign xb (12 + 4*c)
        S_LDG_E             (wb + 0), R6,  (c*272 + 0), CTRL_WR(c, 1)
        S_LDG_E             (wb + 1), R6,  (c*272 + 4), CTRL_WR(c, 1)
        S_LDG_E             (wb + 2), R6,  (c*272 + 8), CTRL_WR(c, 1), PRED_NP4
        S_LDG_E_U16         (wb + 3), R10, (c*272),     CTRL_WR(c, 2)
        S_LDG_E_128         (xb + 0), R8,  (c*512),     CTRL_WR(c, 1)
        %assign c c + 1
    %endrep
    %assign c 0
    %rep 4
        %assign wb (44 + 4*c)
        %assign xb (12 + 4*c)
        ; Wait chunk c loads on barrier c; scale conversion uses barrier 4.
        S_F16_TO_F32_H0     (xb + 3), (wb + 3), CTRL_WR_WAIT(4, (1 << c), 1)
        S_SHF_R_U32_2R      (wb + 0), (wb + 0), 16, (wb + 1), CTRL_ALU(1), PRED_NP4
        S_SHF_R_U32_2R      (wb + 1), (wb + 1), 16, (wb + 2), CTRL_ALU(4), PRED_NP4
        S_IDP4A_S8          (wb + 2), (xb + 0), (wb + 0), RZ, CTRL_ALU(1)
        S_FMUL_R            (wb + 0), (xb + 3), (xb + 2), CTRL_WAIT(16, 4)
        S_IDP4A_S8          (wb + 2), (xb + 1), (wb + 1), (wb + 2), CTRL_ALU(5)
        ; 6-cycle issue gap plus wait bar 4 keeps I2F before its STS consume.
        S_I2F_S32           (wb + 2), (wb + 2), CTRL_WR(4, 6)
        S_STS               R42, (c*256),       (wb + 2), CTRL_RD_WAIT(5, 16, 1)
        S_STS               R42, (c*256 + 128), (wb + 0), CTRL_RD(5, 1)
        %assign c c + 1
    %endrep
    S_IMAD_WIDE_U32_I   R6,  R28, 1088, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R28, 1088, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 2048, R8,  CTRL_ALU(1)
    S_IADD3_I           R3,  R3,  -4,   RZ,  CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0,   CTRL_YLD(13)
    S_IADD3_I           R42, R42, 1024, RZ,  CTRL_WAIT(32, 6)
    S_BRA               .q8_split_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_NE, P0, R40, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; Warp 0 accumulates all 32 chunk pairs in the original order.
    S_SHL_I             R42, R0, 2, CTRL_ALU(6)          ; lane*4
    S_MOV_I             R3, 8, CTRL_ALU(6)
.q8_split_red:
    S_LDS               R12, R42, 0, CTRL_WR(0, 1)
    S_LDS               R13, R42, 128, CTRL_WR(0, 1)
    S_LDS               R14, R42, 256, CTRL_WR(0, 1)
    S_LDS               R15, R42, 384, CTRL_WR(0, 1)
    S_LDS               R16, R42, 512, CTRL_WR(0, 1)
    S_LDS               R17, R42, 640, CTRL_WR(0, 1)
    S_LDS               R18, R42, 768, CTRL_WR(0, 1)
    S_LDS               R19, R42, 896, CTRL_WR(0, 1)
    S_FFMA_R            R29, R12, R13, R29, CTRL_WAIT(1, 6)
    S_FFMA_R            R29, R14, R15, R29, CTRL_ALU(6)
    S_FFMA_R            R29, R16, R17, R29, CTRL_ALU(6)
    S_FFMA_R            R29, R18, R19, R29, CTRL_ALU(6)
    S_IADD3_I           R42, R42, 1024, RZ, CTRL_ALU(6)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_YLD(13)
    S_BRA               .q8_split_red, PRED_P1, CTRL_ALU(5)
    S_BRA               .q8_reduce, PRED_PT, CTRL_ALU(5)

.q8_dp4a_lp:
    GB_Q8_DP4A_BODY
    S_FFMA_R            R29, R24, R21, R29, CTRL_WAIT(16, 2)
    S_BRA               .q8_dp4a_lp, PRED_P1, CTRL_ALU(5)

.q8_reduce:
    ; Warp reduction of R29
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R38, 0, R29, CTRL_ALU(6)
.q8_done:
    FINISH
%endif

%ifdef GB_RESIDENT
; ID3 fused activation. c0 args: +0x160 gate f32*, +0x168 up f32*,
; +0x170 out*, c0+24 (+0x178, ARG(3)) down type.
;   type 8: HC fused path, 2 CTA*128 = 256 elements; gate *= 0.25, up = 1.0
;           (no up multiply), packs 256 silu_mul results as gb_pack8 records.
;   type 21: 4096 elements (32 CTA*128), packs 4096 silu_mul results as
;           gb_pack8 records [8 s8 q, f32 d, 4 zero bytes]
;           (d = maxabs(32)/127, ties away, clamped -127..127).
;   other: 4096 elements, writes f32[4096].
; GB_SILU_PACK_BODY tile=0 is ID3 (CTAID_X); tile=1 is ID27 with grid X*8,
; token T=CTAID_X&7 and original CTA CTAID_X>>3.
%macro GB_SILU_PACK_BODY 1
    SPECIAL             R0, SR_TID_X
    SPECIAL             R1, SR_CTAID_X
%if %1
    S_LOP3_I            R3, R1, 7, LOP3_AND, CTRL_ALU(6) ; token T
    S_SHF_R_U32_I       R1, R1, 3, CTRL_ALU(6)           ; original CTA
%endif
    PTR                 R4, 0
    PTR                 R6, 1
    PTR                 R8, 2
%if %1
    S_IMAD_WIDE_U32_I   R4, R3, 0x80000, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R3, 0x80000, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R3, 0x80000, R8, CTRL_ALU(6)
%endif
    S_MOV_C0            R10, ARG(3), CTRL_ALU(1)
    S_IMAD_I            R2, R1, 128, R0, CTRL_ALU(6)
    ; Raw F32 pack modes 0/1; legacy 8/21/other types keep activation path.
    S_ISETP_U32_I       CMP_LT, P0, R10, 2, CTRL_YLD(13)
    S_BRA               .Lpk_raw, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R11, R2, 2, CTRL_ALU(6)
    ; type 8 reads 260-row HC: add 4 pad floats per 256 values to byte offset only.
    S_ISETP_U32_I       CMP_EQ, P1, R10, 8, CTRL_YLD(13)
    S_SHF_R_U32_I       R12, R2, 8, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 16, R11, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R14, R11, 1, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R11, 1, R6, CTRL_ALU(6)
    S_LDG_E             R18, R14, 0, CTRL_WR(4, 6)
    S_LDG_E             R19, R16, 0, CTRL_WR(5, 6)
    ; math.S fast_expf constants (FP32 bits)
    GB_EXP_CONSTANTS
    S_MOV_I             R50, 0x42fe0000, CTRL_ALU(6)  ; 127.0
    S_NOP               CTRL_WAIT(48, 6)              ; wait gate/up loads
    ; type 8 (HC fused): gate = 0.25*down, up = 1.0, then pack path
    S_ISETP_U32_I       CMP_EQ, P0, R10, 8, CTRL_YLD(13)
    S_FMUL_I            R18, R18, 0x3e800000, CTRL_ALU(6), PRED_P0
    S_MOV_I             R19, 0x3f800000, CTRL_ALU(6), PRED_P0
    S_MOV_I             R10, 21, CTRL_ALU(6), PRED_P0
    ; sigmoid approximation shared with the fused k_gemv_q8_1w path
    GB_SIGMOID_EXP
    ; silu(gate) * up = (gate * (gate < 0 ? exp : 1)) / (exp + 1) * up
    S_FMUL_R            R28, R28, R18, CTRL_ALU(6)
    GB_DIV_REFINED      R28, R29, R32, R30, R31, R49, 2
    S_LOP3_I            R32, R32, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; restore -0.0 numerator sign; den > 0
    S_LOP3_3I           R32, R28, 0x80000000, R32, LOP3_AB_OR_C, CTRL_ALU(6)
    S_FMUL_R            R32, R32, R19, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R10, 21, CTRL_YLD(13)
    S_BRA               .Lpk_pack, PRED_P2, CTRL_ALU(5)
    ; non-pack: f32 output
    S_IMAD_WIDE_U32_I   R14, R2, 4, R8, CTRL_ALU(6)
    S_STG_E             R14, 0, R32, CTRL_ALU(6)
    S_BRA               .Lpk_done, PRED_PT, CTRL_ALU(5)
.Lpk_raw:
    ; Raw source is ARG0 only; ARG1 is planar AUX for type 1, never input.
    S_SHL_I             R11, R2, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R11, 1, R4, CTRL_ALU(6)
    S_LDG_E             R32, R14, 0, CTRL_WR(4, 6)
    S_MOV_I             R49, 0x3f800000, CTRL_ALU(6)  ; 1.0
    S_MOV_I             R50, 0x42fe0000, CTRL_ALU(6)  ; 127.0
    S_NOP               CTRL_WAIT(16, 6)              ; wait raw load
.Lpk_pack:
    S_LOP3_I            R33, R32, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    %assign pk_dist 16
    %rep 5
        S_SHFL_BFLY     R34, R33, pk_dist, CTRL_WR(3, 6)
        S_NOP           CTRL_WAIT(8, 6)
        S_FMAX_R        R33, R33, R34, CTRL_ALU(6)
        %assign pk_dist (pk_dist >> 1)
    %endrep
    S_ISETP_U32_I       CMP_EQ, P3, R33, 0, CTRL_YLD(13)
    S_BRA               .Lpk_zero, PRED_P3, CTRL_ALU(5)
    GB_DIV_REFINED      R33, R50, R35, R36, R37, R49, 2
    GB_DIV_REFINED      R49, R35, R36, R37, R38, R49, 2
    S_FMUL_R            R39, R32, R36, CTRL_ALU(6)
    ; nearest ties away: RN-even then adjust only half ties toward zero
    S_F2I_S32_RN        R40, R39, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 6)
    S_I2F_S32           R41, R40, CTRL_WR(1, 6)
    S_NOP               CTRL_WAIT(2, 6)
    S_FSUB_R            R42, R39, R41, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P4, R42, 0x3f000000, CTRL_ALU(6)
    S_FSETP_R           CMP_GE, P5, R32, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P6, R42, 0xbf000000, CTRL_ALU(6)
    S_FSETP_R           CMP_LT, P0, R32, RZ, CTRL_ALU(6)
    S_MOV_I             R45, 1, CTRL_ALU(6)
    S_MOV_I             R46, 0xffffffff, CTRL_ALU(6)
    S_MOV_I             R43, 0, CTRL_ALU(6)
    S_SEL_R             R43, R45, RZ, P4, CTRL_ALU(6)
    S_SEL_R             R43, R43, RZ, P5, CTRL_ALU(6)
    S_SEL_R             R44, R46, RZ, P6, CTRL_ALU(6)
    S_SEL_R             R44, R44, RZ, P0, CTRL_ALU(6)
    S_IADD3_R           R43, R43, R44, RZ, CTRL_ALU(6)
    S_IADD3_R           R40, R40, R43, RZ, CTRL_ALU(6)
    S_IMIN_S32_I        R40, R40, 127, CTRL_ALU(6)
    S_IMAX_S32_I        R40, R40, 0xffffff81, CTRL_ALU(6)
    S_BRA               .Lpk_after_quant, PRED_PT, CTRL_ALU(5)
.Lpk_zero:
    S_MOV_I             R40, 0, CTRL_ALU(6)
    S_MOV_I             R35, 0, CTRL_ALU(6)
.Lpk_after_quant:
    S_ISETP_U32_I       CMP_EQ, P1, R10, 1, CTRL_YLD(13)
    S_BRA               .Lpk_planar, PRED_P1, CTRL_ALU(5)
.Lpk_store:
    S_SHF_R_U32_I       R41, R2, 3, CTRL_ALU(6)
    S_SHL_I             R41, R41, 4, CTRL_ALU(6)
    S_LOP3_I            R42, R2, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_R           R41, R41, R42, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R41, 1, R8, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R42, 0, CTRL_YLD(13)
    S_STG_E_U8          R14, 0, R40, CTRL_ALU(6)
    S_STG_E             R14, 8, R35, CTRL_ALU(6), PRED_P3
    S_STG_E             R14, 12, RZ, CTRL_ALU(6), PRED_P3
.Lpk_done:
    FINISH
.Lpk_planar:
    ; Planar signed q bytes to ARG2; [f32 scale, 0] per group to ARG1.
    S_IMAD_WIDE_U32_I   R14, R2, 1, R8, CTRL_ALU(6)
    S_STG_E_U8          R14, 0, R40, CTRL_ALU(6)
    S_SHF_R_U32_I       R41, R2, 5, CTRL_ALU(6)
    S_SHL_I             R42, R41, 3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R42, 1, R6, CTRL_ALU(6)
    S_LOP3_I            R43, R2, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P3, R43, 0, CTRL_YLD(13)
    S_STG_E             R16, 0, R35, CTRL_ALU(6), PRED_P3
    S_STG_E             R16, 4, RZ, CTRL_ALU(6), PRED_P3
    FINISH
%endmacro

KERNEL k_gb_silu_pack
    GB_SILU_PACK_BODY 0
KERNEL k_gb_silu_pack_tile
    GB_SILU_PACK_BODY 1
%endif

%ifdef GB_RESIDENT
%include "combine.inc"
%include "wide.inc"
%include "tilenorm.inc"
%endif
KERNEL_ALIGN
global gb_pack_end
gb_pack_end:
