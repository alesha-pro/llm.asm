; GB10 resident ID20 k_gb_hc_tile: K=8192 M=260 Q8_0 HC down projection
; for 8 prefill tokens with weight reuse. Same ABI as ID8 k_gemv_q8_1w:
;   c0[0x160] u64 W (main), c0[0x168] u64 X (packed Q8), c0[0x170] u64 Y f32,
;   c0[0x178] u32 M=260, c0[0x17c] u32 K=8192, c0[0x180] u32 row_stride=8704.
; Grid (260, 1, 1), CTA 128 threads (4 warps), one CTA per row.
; Warp w owns tokens 2*w and 2*w+1; their X and Y bases differ by 0x80000.
; Each warp streams all 32 chunks ascending, loading each 272-byte W chunk
; once and decoding it once for both tokens, and keeps two independent
; accumulators R29 and R30 with the ID8 FP order (2x IDP.4A, I2FP, FMUL,
; FFMA, then the XOR16/8/4/2/1 FADD butterfly). No shared memory or CTA
; barrier is used.
%ifdef GB_RESIDENT

; Advance one 272-byte W chunk and one 512-byte packed-X chunk for token A.
; The first IMAD.WIDE stall covers the SM120 address-use latency before the
; prefetch LDGs; the remaining two pointer writes are separated by the first.
%macro GB_HC_TILE_ADVANCE 0
    S_IMAD_WIDE_U32_I   R6,  R28, 272, R6,  CTRL_ALU(PAD120(4, 1))
    S_IMAD_WIDE_U32_I   R10, R28, 272, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R28, 512, R8,  CTRL_ALU(1)
%endmacro

; Load one 272-byte W chunk into wnext..wnext+3 (barrier 1) and the two
; 128-bit packed X records into xanext/xbnext (barrier 3). Token B lives
; 0x80000 bytes past token A in both X and Y.
%macro GB_HC_TILE_PREFETCH 3
    EMIT_Q8_LOAD_W_SAFE %1, 1, 0
    S_LDG_E_128         %2, R8, 0,       CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         %3, R8, 0x80000, CTRL_WR_RD_WAIT(3, 0, 0, 1)
%endmacro

; Wait for the current chunk's W and X loads (mask 10 = barriers 1 and 3),
; convert its W half scale to f32 in R24, advance the pointers, and prefetch
; the next chunk into the other register set.
%macro GB_HC_TILE_STAGE 4
    S_F16_TO_F32_H0     R24, (%1 + 3), CTRL_WAIT(10, 1)
    GB_HC_TILE_ADVANCE
    GB_HC_TILE_PREFETCH %2, %3, %4
%endmacro

; Accumulate one decoded W chunk for both tokens. %1=W base, %2=token A X
; quad, %3=token B X quad. R24 already holds the f32 W scale. Each token keeps
; the ID8 operation order and association; only independent token work and the
; two 128-bit X loads are interleaved.
; Each I2FP to its consuming FFMA schedules six cycles: R25 I2FP -> R29
; FFMA is 2+4 and R26 I2FP -> R30 FFMA is 4+2.
%macro GB_HC_TILE_COMPUTE 3
    S_SHF_R_U32_2R      (%1 + 0), (%1 + 0), 16, (%1 + 1), CTRL_ALU(1), PRED_NP4
    S_SHF_R_U32_2R      (%1 + 1), (%1 + 1), 16, (%1 + 2), CTRL_ALU(4), PRED_NP4
    S_IDP4A_S8          R25, (%2 + 0), (%1 + 0), RZ, CTRL_ALU(1)
    S_IDP4A_S8          R26, (%3 + 0), (%1 + 0), RZ, CTRL_ALU(1)
    S_FMUL_R            R27, R24, (%2 + 2), CTRL_ALU(1)
    S_FMUL_R            R31, R24, (%3 + 2), CTRL_ALU(4)
    S_IDP4A_S8          R25, (%2 + 1), (%1 + 1), R25, CTRL_ALU(1)
    S_IDP4A_S8          R26, (%3 + 1), (%1 + 1), R26, CTRL_ALU(4)
    S_I2F_S32           R25, R25, CTRL_WR(4, 2)
    S_I2F_S32           R26, R26, CTRL_WR(2, 4)
    S_FFMA_R            R29, R25, R27, R29, CTRL_WAIT(16, 2)
    S_FFMA_R            R30, R26, R31, R30, CTRL_WAIT(4, 2)
%endmacro

KERNEL k_gb_hc_tile
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R5, 0x178, CTRL_ALU(1)         ; M = 260
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)         ; row_stride = 8704
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)         ; W lo
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)         ; W hi
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)         ; X lo
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)         ; X hi
    S_MOV_C0            R48, 0x170, CTRL_ALU(1)        ; Y lo
    S_MOV_C0            R49, 0x174, CTRL_ALU(6)        ; Y hi

    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 1)     ; warp, wait both S2Rs
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_ISETP_U32_R       CMP_GE, P0, R1, R5, CTRL_YLD(13) ; row >= M
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)    ; W + row*row_stride
    S_IMAD_WIDE_U32_I   R8, R2, 0x100000, R8, CTRL_ALU(1) ; X + warp*0x100000
    S_IMAD_I            R5, R2, 0x100000, RZ, CTRL_ALU(6)
    S_IMAD_I            R5, R1, 4, R5, CTRL_ALU(6)     ; row*4 + 2*warp*0x80000
    S_IMAD_WIDE_U32_I   R48, R5, 1, R48, CTRL_ALU(6)   ; Y token A base

    ; Same lane-block decode as ID8: g = lane>>2, sub = lane&3, P4 = odd g.
    S_SHF_R_U32_I       R14, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R15, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R16, R14, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R16, 0, CTRL_ALU(1)
    S_IMAD_I            R17, R14, 34, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R15, 8, R17, CTRL_ALU(6)
    S_IADD3_I           R18, R18, 2, RZ, CTRL_ALU(6)
    S_LOP3_I            R18, R18, 0xfffffffc, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R17, 1, R6, CTRL_ALU(1)   ; W scale pointer
    S_IMAD_WIDE_U32_I   R6, R18, 1, R6, CTRL_ALU(1)    ; W q pointer
    S_IMAD_WIDE_U32_I   R8, R0, 16, R8, CTRL_ALU(1)    ; X += lane*16

    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R30, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R3, 15, CTRL_ALU(1)            ; 15 chunk pairs
    GB_HC_TILE_PREFETCH 12, 16, 20                     ; chunk 0 in buffer 0

.hc_tile_phase_a:
    ; Current buffer 0, prefetch buffer 1.
    GB_HC_TILE_STAGE    12, 36, 40, 44
    GB_HC_TILE_COMPUTE  12, 16, 20
    ; Current buffer 1, prefetch buffer 0; loop counter before compute so
    ; the guarded back-branch gets its 13-cycle predicate distance.
    GB_HC_TILE_STAGE    36, 12, 16, 20
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(PAD120(4, 1))
    S_ISETP_U32_I       CMP_NE, P1, R3, 0, CTRL_ALU(1)
    GB_HC_TILE_COMPUTE  36, 40, 44
    S_BRA               .hc_tile_phase_a, PRED_P1, CTRL_ALU(5)
    ; Chunk 30 in buffer 0: compute it and prefetch chunk 31 into buffer 1.
    GB_HC_TILE_STAGE    12, 36, 40, 44
    GB_HC_TILE_COMPUTE  12, 16, 20
    ; Chunk 31 in buffer 1: final chunk, no pointer advance or prefetch.
    S_F16_TO_F32_H0     R24, R39, CTRL_WAIT(10, 1)
    GB_HC_TILE_COMPUTE  36, 40, 44

    ; Same XOR16/8/4/2/1 butterfly as ID8, interleaved over both tokens.
    %assign hcd 16
    %rep 5
        S_SHFL_BFLY     R20, R29, hcd, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R30, hcd, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R30, R30, R21, CTRL_WAIT(4, 6)
        %assign hcd (hcd >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_STG_E             R48, 0, R29, CTRL_ALU(6)
    S_STG_E             R48, 0x80000, R30, CTRL_ALU(6)
    FINISH
%endif
