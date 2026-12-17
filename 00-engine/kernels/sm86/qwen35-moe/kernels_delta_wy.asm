; ============================================================================
; Chunkwise WY Gated DeltaNet prefill (SM86/SM89/SM120, -DNO_DELTA_WY drops it)
;
; k_delta128_prefill_c2 walks T tokens one at a time per value column. With
; C = 32 tokens per chunk and gamma_t = prod(g) inside the chunk (cum = log2 gamma):
;   A[i][j] = beta_i * 2^(cum_i - cum_j) * k_i.k_j     (i > j)
;   M[i][j] =          2^(cum_i - cum_j) * q_i.k_j     (i >= j)
;   (I + A) W = beta * 2^cum * K,  (I + A) U = beta * V
;   V_new = U - W S,  O = (Q_dec S + M V_new) / sqrt(128),  Q_dec = 2^cum * Q
;   S' = 2^cum_31 * S + K_end^T V_new,  K_end = 2^(cum_31 - cum) * K
; which is the token recurrence exactly. k_delta_chunk_prep builds the per-(head,
; chunk) record (forward substitution per column instead of an explicit inverse),
; k_delta_chunk_state carries S through the chunks on HMMA.16816.F32.F16.
; tests/test_delta_wy.py models both kernels (FP16 rounding, record layout, lane
; fragments) against the recurrence.
;
; Record per (head h, chunk c), at rec_va + (h * nC + c) * 34832, all FP16 except gtot:
;   +0     W    [32 i][128 k]     +8192  Q_dec [32 i][128 k]
;   +16384 K_end^T [128 k][32 i]  +24576 U^T [128 v][32 i]
;   +32768 M    [32 i][32 j]      +34816 gtot f32
; Every row's 32-entry segments store column 16s + (2tq, 2tq+1, 2tq+8, 2tq+9)[e] at
; position 8tq + 4s + e, so lane tq of the state kernel reads both k16 steps of its
; m16n8k16 B fragments (or its V_new^T rows) with one LDG.128.
; ============================================================================
%ifndef NO_DELTA_WY
%ifndef SASS_SM120
; SM86/SM89 share the same >=2-cycle scoreboard registration rule as SM120 on
; instructions setting a barrier, and need STS/STG read barriers before BAR.SYNC/LDS.
%define SASS_STALL(st, wr, rd) ((st) + ((((st) & 15) < 2) && ((((wr) & 7) != 7) || (((rd) & 7) != 7))) * (2 - ((st) & 15)))
%define RB120(bar)  (bar)
%define WB120(mask) (mask)
%endif
%define DWY_REC     34832
%define DWY_OFF_Q   8192
%define DWY_OFF_KE  16384
%define DWY_OFF_U   24576
%define DWY_OFF_M   32768
%define DWY_OFF_G   34816

; ============================================================================
; k_delta_gates_log_precompute: k_delta_gates_precompute that also stores
; log2(g) = A * softplus(alpha + dt_bias) * log2(e) (the EX2 input), so the chunk
; kernels form 2^(cum_i - cum_j) without dividing two underflowed decays.
; grid = (ceil(T * Hv / 128), 1, 1), block = 128, regs = 32, shmem = 0x400
; c0[0x160] u64 sa_va (alpha -> g), 0x168 u64 sb_va (beta -> beta_sig),
; 0x170 u64 acoef_va, 0x178 u64 dt_va, 0x180 u32 T * Hv, 0x184 u32 Hv - 1,
; 0x188 u64 lg_va ([T * Hv] f32), 0x190 u64 ab_va (P20: 0, or [T, 2 Hv] alpha | beta)
; ============================================================================
KERNEL k_delta_gates_log_precompute
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sa_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)             ; total_elems
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)             ; hv_mask
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; lg_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(4)

    S_IMAD_I            R2, R1, 128, R0, CTRL_WAIT(3, 6)    ; idx = cta*128 + tid
    S_ISETP_U32_R       CMP_GE, P0, R2, R12, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_R            R3, R2, R13, LOP3_AND, CTRL_ALU(6)  ; h = idx & hv_mask
    S_IMAD_WIDE_U32_I   R4,  R2, 4, R4,  CTRL_ALU(1)        ; &sa[idx]
    S_IMAD_WIDE_U32_I   R6,  R2, 4, R6,  CTRL_ALU(1)        ; &sb[idx]
    S_IMAD_WIDE_U32_I   R8,  R3, 4, R8,  CTRL_ALU(1)        ; &acoef[h]
    S_IMAD_WIDE_U32_I   R10, R3, 4, R10, CTRL_ALU(1)        ; &dt_bias[h]
    S_IMAD_WIDE_U32_I   R14, R2, 4, R14, CTRL_ALU(6)        ; &lg[idx]

%ifdef SASS_SM120
%ifndef NO_P20_AB_FUSE
    ; P20: ab_va != 0 holds alpha | beta as one [T, 2 Hv] GEMM output:
    ; alpha at ab[2 idx - h], beta Hv floats later. g and beta_sig still go to sa, sb.
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; ab_va
    S_MOV_C0            R27, 0x194, CTRL_ALU(1)
    S_LOP3_R            R28, R26, R27, LOP3_OR, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R28, 0, CTRL_ALU(1)     ; SELs below are >= 13 cycles on
    S_SHL_I             R29, R2, 1, CTRL_ALU(5)
    S_ISUB_R            R29, R29, R3, CTRL_ALU(5)           ; 2 idx - h
    S_IMAD_WIDE_U32_I   R30, R29, 4, R26, CTRL_ALU(1)       ; &alpha
    S_IADD3_I           R29, R13, 1, RZ, CTRL_ALU(5)        ; Hv
    S_IMAD_WIDE_U32_I   R26, R29, 4, R30, CTRL_ALU(5)       ; &beta
    S_SEL_R             R30, R30, R4, P1, CTRL_ALU(1)
    S_SEL_R             R31, R31, R5, P1, CTRL_ALU(1)
    S_SEL_R             R26, R26, R6, P1, CTRL_ALU(1)
    S_SEL_R             R27, R27, R7, P1, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R16, R30, 0, CTRL_WR(0, 1)          ; alpha (chain output: L2)
    S_LDG_E_STRONG_GPU  R17, R26, 0, CTRL_WR(0, 1)          ; beta
%else
    S_LDG_E_STRONG_GPU  R16, R4,  0, CTRL_WR(0, 1)          ; alpha (chain output: L2)
    S_LDG_E_STRONG_GPU  R17, R6,  0, CTRL_WR(0, 1)          ; beta
%endif
%else
    ; SM86/SM89: ab_va != 0 holds [T, 2 Hv] alpha | beta rows from ab_pack_gemm (#444).
    ; Keep max register <= R29 so k_regs=32 preserves the SM89 hardware reserve.
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)             ; ab_va
    S_MOV_C0            R25, 0x194, CTRL_ALU(1)
    S_LOP3_I            R27, R13, 0xffffffff, LOP3_XOR, CTRL_ALU(1) ; ~hv_mask
    S_IADD3_I           R26, R13, 1, RZ, CTRL_ALU(5)        ; Hv
    S_LOP3_R            R27, R2, R27, LOP3_AND, CTRL_ALU(1) ; t * Hv
    S_LOP3_R            R23, R24, R25, LOP3_OR, CTRL_ALU(5)
    S_IADD3_R           R27, R27, R2, RZ, CTRL_ALU(1)       ; t * 2Hv + h
    S_ISETP_U32_I       CMP_NE, P1, R23, 0, CTRL_ALU(5)     ; P1: interleaved source
    S_IMAD_WIDE_U32_I   R24, R27, 4, R24, CTRL_ALU(6)       ; &ab[t][h]
    S_IMAD_WIDE_U32_I   R28, R26, 4, R24, CTRL_ALU(6)       ; &ab[t][Hv + h]
    S_LDG_E             R16, R4,  0, CTRL_WR(0, 1), PRED_NP1 ; alpha
    S_LDG_E             R16, R24, 0, CTRL_WR(0, 1), PRED_P1
    S_LDG_E             R17, R6,  0, CTRL_WR(0, 1), PRED_NP1 ; beta
    S_LDG_E             R17, R28, 0, CTRL_WR(0, 1), PRED_P1
%endif
    S_LDG_E             R18, R8,  0, CTRL_WR(0, 1)          ; A
    S_LDG_E             R19, R10, 0, CTRL_WR(0, 4)          ; dt_bias

    ; Kahan softplus + beta_sig, as k_delta_gates_precompute
    S_FADD_R            R16, R16, R19, CTRL_WAIT(1, 1)      ; x = alpha + dt_bias
    S_FMUL_I            R17, R17, F32_NEG_LOG2E, CTRL_ALU(4)
    S_FMAX_ABS_R        R20, RZ, R16, CTRL_ALU(2)           ; |x|
    S_MUFU              MUFU_EX2, R17, R17, CTRL_WR(1, 6)   ; exp(-beta)
    S_FMUL_I            R20, R20, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(2, 4)   ; u = exp(-|x|)
    S_FADD_I            R17, R17, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R21, R20, F32_ONE, CTRL_WAIT(4, 5)  ; 1 + u
    S_MUFU              MUFU_RCP, R17, R17, CTRL_WR(1, 1)   ; beta_sig
    S_FADD_I            R22, R21, 0xbf800000, CTRL_ALU(4)   ; (1+u) - 1
    S_MUFU              MUFU_RCP, R23, R21, CTRL_WR(2, 1)   ; 1/(1+u)
    S_FSUB_R            R22, R20, R22, CTRL_ALU(4)          ; lo = u - ((1+u)-1)
    S_MUFU              MUFU_LG2, R20, R21, CTRL_WR(3, 1)   ; log2(1+u)
    S_FMUL_R            R22, R22, R23, CTRL_WAIT(4, 1)      ; lo / (1+u)
    S_FMAX_R            R16, R16, RZ, CTRL_ALU(6)           ; max(x, 0)
    S_FFMA_I            R20, R20, F32_LN2, R22, CTRL_WAIT(8, 6) ; ln(1+u)
    S_FADD_R            R16, R16, R20, CTRL_ALU(4)          ; softplus(x)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(4)          ; A * softplus(x)
    S_FMUL_I            R16, R16, F32_LOG2E, CTRL_ALU(6)    ; log2(g)
    S_MUFU              MUFU_EX2, R24, R16, CTRL_WR(2, 4)   ; g

    S_STG_E             R6, 0, R17, CTRL_WAIT(2, 1)         ; beta_sig (wait bar 1)
    S_STG_E             R14, 0, R16, CTRL_ALU(1)            ; log2(g)
    S_STG_E             R4, 0, R24, CTRL_WAIT(4, 6)         ; g (wait bar 2)
    FINISH

; ============================================================================
; k_delta_chunk_prep: one CTA per (head h, chunk c) builds the chunk record.
; grid = (Hv, nC, 1), block = 128, regs = 96 (max R95), shmem = 0xAB00
; c0[0x160] u64 sq_va ([T, Hk*128] f32, L2-normalized), 0x168 u64 sk_va,
; 0x170 u64 sv_va ([T, v_stride] f32), 0x178 u64 lg_va ([T, Hv] log2 g),
; 0x180 u64 beta_va ([T, Hv] beta_sig), 0x188 u64 rec_va, 0x190 u32 Hk (pow2),
; 0x194 u32 Hv, 0x198 u32 v_stride, 0x19c u32 nC (WY records, excluding any C2 suffix)
; WY_MASK_TAIL: 0x1a0 u32 T. Missing rows have Q = K = V = beta = log2 g = 0,
; so cum_31 ends at the last real token and the extra rows add nothing to S.
; SMEM: Ks [32][132] f32 at 0 (V, then W staging), Qs [32][132] at 0x4200
; (Q_dec staging), A [32][36] at 0x8400, M [32][36] at 0x9600 (permuted
; columns), per-token lg, beta, cum, 2^cum, beta*2^cum, 2^(cum_31-cum) at 0xA800.
; Phases: gram (thread i = tid/4 takes j = tid%4 + 4m, m = 0..7, 128-wide FP32
; dots from SMEM), then one value/key column per thread: forward substitution
; of (I + A) over W and U in registers, A rows streamed through a 4-deep LDS.128
; ring on barriers 2..5.
; ============================================================================
%define DWY_KS      0x0000
%define DWY_QS      0x4200
%define DWY_AS      0x8400
%define DWY_MS      0x9600
%define DWY_LGS     0xA800
%define DWY_BES     0xA880
%define DWY_CUMS    0xA900
%define DWY_EGS     0xA980
%define DWY_BGS     0xAA00
%define DWY_EES     0xAA80

; Forward-substitution A-row ring: load cursor (row, quad, slot).
%macro DWY_FS_LOAD 0
%if dwy_li < 32
    S_LDS_128           (16 + 4*dwy_ls), RZ, (DWY_AS + dwy_li*144 + dwy_lq*16), CTRL_WR(2 + dwy_ls, 1)
    %assign dwy_lq dwy_lq + 1
    %if dwy_lq*4 >= dwy_li
        %assign dwy_lq 0
        %assign dwy_li dwy_li + 1
    %endif
    %assign dwy_ls (dwy_ls + 1) % 4
%endif
%endmacro

; Pack the 32 per-token values in R(%2)..R(%2+31) (FP32, token order) into
; 16 FP16x2 registers at R(%1) in record order: R(%1 + 4tq + 2s + h) holds
; tokens 16s + 2tq + 8h (low) and + 1 (high).
%macro DWY_PACK32 2
%assign _tq 0
%rep 4
%assign _s 0
%rep 2
    S_F32_TO_F16_PACK   (%1 + 4*_tq + 2*_s),     (%2 + 16*_s + 2*_tq + 1), (%2 + 16*_s + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (%1 + 4*_tq + 2*_s + 1), (%2 + 16*_s + 2*_tq + 9), (%2 + 16*_s + 2*_tq + 8), CTRL_ALU(1)
%assign _s _s + 1
%endrep
%assign _tq _tq + 1
%endrep
%endmacro

%ifdef WY_MASK_TAIL
%define DWY_ROW PRED_P4
%define DWY_GATE PRED_P5
%define DWY_EVEN PRED_P1
%define DWY_ODD PRED_P2

; R16..R19 feed the shared stores for rows that skipped LDG.
%macro DWY_ZERO_STRIPE 0
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(6)
%endmacro
%else
%define DWY_ROW PRED_PT
%define DWY_GATE PRED_P0
%define DWY_EVEN PRED_PT
%define DWY_ODD PRED_PT
%endif

KERNEL k_delta_chunk_prep
%ifdef SASS_SM120
    S_CCTL_IVALL
%endif
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; c
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; sk_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; lg_va
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; beta_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; Hk
%ifdef SASS_SM120
    S_MOV_C0            R17, 0x194, CTRL_ALU(4)             ; Hv
%else
    S_MOV_C0            R17, 0x194, CTRL_ALU(6)             ; Hv (R16 >= 6c before read)
%endif

    S_IADD3_I           R18, R16, -1, RZ, CTRL_WAIT(7, 6)   ; Hk - 1 (S2R bars 0..2)
    S_LOP3_R            R18, R1, R18, LOP3_AND, CTRL_ALU(6) ; kh = h & (Hk - 1)
    S_SHL_I             R19, R2, 5, CTRL_ALU(6)             ; t0 = c * 32
%ifdef WY_MASK_TAIL
    S_MOV_C0            R30, 0x1a0, CTRL_ALU(6)
    S_ISUB_R            R30, R30, R19, CTRL_ALU(6)
    S_IMIN_S32_I        R30, R30, 32, CTRL_ALU(6)          ; rows in this chunk
    S_ISETP_U32_R       CMP_LT, P5, R0, R30, CTRL_ALU(1)
%endif
    S_SHL_I             R20, R16, 7, CTRL_ALU(6)            ; keywidth = Hk * 128
    S_SHF_R_U32_I       R21, R0, 2, CTRL_ALU(6)             ; r = tid / 4
%ifdef WY_MASK_TAIL
    S_ISETP_U32_R       CMP_LT, P4, R21, R30, CTRL_ALU(1)  ; tid / 4 owns the same row for Q, K and V
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(1)
%endif
    S_LOP3_I            R22, R0, 3, LOP3_AND, CTRL_ALU(6)   ; q = tid % 4
    S_IADD3_R           R23, R19, R21, RZ, CTRL_ALU(6)      ; t0 + r
    S_SHL_I             R24, R22, 5, CTRL_ALU(6)            ; q * 32
    S_IMAD_I            R24, R18, 128, R24, CTRL_ALU(6)     ; kh*128 + q*32
    S_IMAD_R            R23, R23, R20, R24, CTRL_ALU(6)     ; (t0 + r)*keywidth + kh*128 + q*32
    S_IMAD_WIDE_U32_I   R24, R23, 4, R6, CTRL_ALU(1)        ; pK
    S_IMAD_WIDE_U32_I   R26, R23, 4, R4, CTRL_ALU(6)        ; pQ
    S_IADD3_R           R28, R19, R0, RZ, CTRL_ALU(6)       ; t0 + tid
    S_IMAD_R            R28, R28, R17, R1, CTRL_ALU(6)      ; (t0 + tid)*Hv + h
    S_IMAD_WIDE_U32_I   R12, R28, 4, R8, CTRL_ALU(1)        ; &lg
    S_IMAD_WIDE_U32_I   R14, R28, 4, R10, CTRL_ALU(1)       ; &beta
    S_ISETP_U32_I       CMP_LT, P0, R0, 32, CTRL_ALU(1)     ; P0: tid < 32 (token tid)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(6)      ; P1: tid == 0

%assign _k 0
%rep 8
    S_LDG_E_128 (R32 + 4*_k), R24, (16*_k), CTRL_WR(0, 1), DWY_ROW
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_LDG_E_128 (R64 + 4*_k), R26, (16*_k), CTRL_WR(0, 1), DWY_ROW
%assign _k _k + 1
%endrep
    S_LDG_E  R30, R12, 0, CTRL_WR(1, 1), DWY_GATE ; lg[t0 + tid]
    S_LDG_E  R31, R14, 0, CTRL_WR(1, 2), DWY_GATE ; beta[t0 + tid]

    S_SHL_I             R3, R0, 2, CTRL_ALU(1)              ; tid * 4
    S_IMAD_I            R29, R21, 528, RZ, CTRL_ALU(6)      ; r * 528
    S_IMAD_I            R29, R22, 128, R29, CTRL_ALU(6)     ; Ks/Qs store: r*528 + q*128
    S_STS               R3, DWY_LGS, R30, CTRL_RD_WAIT(RB120(2), 2, 1), PRED_P0
    S_STS               R3, DWY_BES, R31, CTRL_RD(RB120(2), 1), PRED_P0
%ifdef WY_MASK_TAIL
    DWY_ZERO_STRIPE
%endif
%assign _k 0
%rep 8
%if _k == 0
    S_STS_128           R29, (DWY_KS + 16*_k), (R32 + 4*_k), CTRL_RD_WAIT(RB120(2), 1, 1), DWY_ROW
%else
    S_STS_128           R29, (DWY_KS + 16*_k), (R32 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%endif
%ifdef WY_MASK_TAIL
    S_STS_128           R29, (DWY_KS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_STS_128           R29, (DWY_QS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%ifdef WY_MASK_TAIL
    S_STS_128           R29, (DWY_QS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- cum = running FP32 sum of log2 g in token order; thread 0 stores it ---
%assign _k 0
%rep 8
    S_LDS_128           (R32 + 4*_k), RZ, (DWY_LGS + 16*_k), CTRL_WR(0, 1)
%assign _k _k + 1
%endrep
    S_FADD_R            R64, RZ, R32, CTRL_WAIT(1, 4)
%assign _k 1
%rep 31
    S_FADD_R            (R64 + _k), (R64 + _k - 1), (R32 + _k), CTRL_ALU(4)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 8
    S_STS_128           RZ, (DWY_CUMS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), PRED_P1
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- per-token scalars (tid < 32): 2^cum, beta * 2^cum, 2^(cum_31 - cum) ---
    S_LDS               R32, R3, DWY_CUMS, CTRL_WR(0, 1)    ; cum_i
    S_LDS               R33, R3, DWY_BES,  CTRL_WR(0, 1)    ; beta_i
    S_LDS               R34, RZ, (DWY_CUMS + 124), CTRL_WR(0, 2) ; cum_31
    S_MUFU              MUFU_EX2, R35, R32, CTRL_WR_WAIT(1, 1, 1) ; 2^cum_i
    S_FSUB_R            R36, R34, R32, CTRL_ALU(5)          ; cum_31 - cum_i
    S_MUFU              MUFU_EX2, R37, R36, CTRL_WR(3, 1)   ; 2^(cum_31 - cum_i)
    S_MUFU              MUFU_EX2, R38, R34, CTRL_WR(4, 2)   ; gtot = 2^cum_31
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)             ; rec_va
    S_MOV_C0            R13, 0x18c, CTRL_ALU(1)
%ifdef SASS_SM120
    S_MOV_C0            R19, 0x19c, CTRL_ALU(4)             ; nC
%else
    S_MOV_C0            R19, 0x19c, CTRL_ALU(6)             ; nC (>= 6c before IMAD)
%endif
    S_IMAD_R            R19, R1, R19, R2, CTRL_ALU(6)       ; h * nC + c
    S_IMAD_WIDE_U32_I   R12, R19, DWY_REC, R12, CTRL_ALU(1) ; pRec (R12:R13 from here on)
    S_FMUL_R            R39, R33, R35, CTRL_WAIT(26, 6)     ; beta * 2^cum (wait bars 1, 3, 4)
    S_STS               R3, DWY_EGS, R35, CTRL_RD(RB120(2), 1), PRED_P0
    S_STS               R3, DWY_BGS, R39, CTRL_RD(RB120(2), 1), PRED_P0
    S_STS               R3, DWY_EES, R37, CTRL_RD(RB120(2), 1), PRED_P0
    S_STG_E             R12, DWY_OFF_G, R38, CTRL_RD(RB120(2), 1), PRED_P1

    ; --- gram: KK[m] = k_i.k_j, QK[m] = q_i.k_j for j = jg + 4m ---
    S_SHF_R_U32_I       R24, R0, 2, CTRL_ALU(1)             ; i
    S_LOP3_I            R25, R0, 3, LOP3_AND, CTRL_ALU(6)   ; jg
    S_IMAD_I            R26, R24, 528, RZ, CTRL_ALU(1)      ; Ks row i
    S_IMAD_I            R27, R25, 528, RZ, CTRL_ALU(1)      ; Ks row jg
    S_MOV_I             R28, 32, CTRL_ALU(1)
%assign _k 0
%rep 16
    S_MOV_I             (R72 + _k), F32_ZERO, CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(WB120(4), 4)              ; scalar STS/STG have read R35..R39
.dwy_gram:
    S_LDS_128           R32, R26, DWY_KS, CTRL_WR(0, 1)     ; k_i[d..d+3]
    S_LDS_128           R36, R26, DWY_QS, CTRL_WR(0, 1)     ; q_i[d..d+3]
%assign _m 0
%rep 8
    S_LDS_128           (R40 + 4*_m), R27, (DWY_KS + 2112*_m), CTRL_WR(0, 1) ; k_(jg+4m)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(1, 1)
%assign _e 0
%rep 4
%assign _m 0
%rep 8
    S_FFMA_R            (R72 + _m), (R32 + _e), (R40 + 4*_m + _e), (R72 + _m), CTRL_ALU(1)
    S_FFMA_R            (R80 + _m), (R36 + _e), (R40 + 4*_m + _e), (R80 + _m), CTRL_ALU(1)
%assign _m _m + 1
%endrep
%assign _e _e + 1
%endrep
    S_IADD3_I           R26, R26, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R27, R27, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R28, R28, -1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R28, 0, CTRL_YLD(13)
    S_BRA               .dwy_gram, PRED_P2, CTRL_ALU(5)

    ; --- A[i][j] = (i > j) beta_i e KK, M[i][j] = (i >= j) e QK, e = 2^min(cum_i - cum_j, 0) ---
    S_SHL_I             R29, R24, 2, CTRL_ALU(1)            ; i * 4
    S_SHL_I             R30, R25, 2, CTRL_ALU(6)            ; jg * 4
    S_LDS               R31, R29, DWY_BES, CTRL_WR(0, 1)    ; beta_i
    S_LDS               R48, R29, DWY_CUMS, CTRL_WR(0, 1)   ; cum_i
%assign _m 0
%rep 8
    S_LDS               (R32 + _m), R30, (DWY_CUMS + 16*_m), CTRL_WR(0, 1) ; cum_(jg+4m)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(1, 1)                     ; loads have read R29, R30
    S_ISUB_R            R26, R24, R25, CTRL_ALU(1)          ; i - jg
    S_IMAD_I            R27, R24, 144, R30, CTRL_ALU(1)     ; i*144 + jg*4
    S_SHF_R_U32_I       R28, R25, 1, CTRL_ALU(1)            ; jg >> 1
    S_LOP3_I            R29, R25, 1, LOP3_AND, CTRL_ALU(6)  ; jg & 1
    S_IMAD_I            R28, R28, 8, R29, CTRL_ALU(6)       ; position of column jg
    S_IMAD_I            R29, R24, 36, R28, CTRL_ALU(6)      ; i*36 + pos(jg)
    S_SHL_I             R29, R29, 2, CTRL_ALU(1)            ; M store base (bytes)
%assign _m 0
%rep 8
    S_FSUB_R            (R40 + _m), R48, (R32 + _m), CTRL_ALU(1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(3)
%assign _m 0
%rep 8
    S_FMIN_R            (R40 + _m), (R40 + _m), RZ, CTRL_ALU(1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _m 0
%rep 4
    S_MUFU              MUFU_EX2, (R40 + _m), (R40 + _m), CTRL_WR(_m, 1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(15, 1)
%assign _m 4
%rep 4
    S_MUFU              MUFU_EX2, (R40 + _m), (R40 + _m), CTRL_WR((_m - 4), 1)
%assign _m _m + 1
%endrep
    S_NOP               CTRL_WAIT(15, 1)
%assign _m 0
%rep 8
    S_FMUL_R            (R48 + _m), (R40 + _m), (R72 + _m), CTRL_ALU(1) ; e * KK
    S_FMUL_R            (R56 + _m), (R40 + _m), (R80 + _m), CTRL_ALU(1) ; e * QK
%assign _m _m + 1
%endrep
    S_NOP               CTRL_ALU(3)
%assign _m 0
%rep 8
    S_FMUL_R            (R48 + _m), (R48 + _m), R31, CTRL_ALU(1)        ; * beta_i
%assign _m _m + 1
%endrep
%assign _m 0
%rep 8
    S_ISETP_S32_I       CMP_GT, P2, R26, (4*_m), CTRL_ALU(1)            ; i > jg + 4m
    S_ISETP_S32_I       CMP_GE, P3, R26, (4*_m), CTRL_YLD(13)           ; i >= jg + 4m
    S_FSEL_R            (R48 + _m), (R48 + _m), RZ, P2, CTRL_ALU(1)
    S_FSEL_R            (R56 + _m), (R56 + _m), RZ, P3, CTRL_ALU(5)
    S_STS               R27, (DWY_AS + 16*_m), (R48 + _m), CTRL_RD(RB120(2), 1)
    S_STS               R29, (DWY_MS + 4*(16*(_m & 1) + 2*((_m >> 1) & 1) + 4*(_m >> 2))), (R56 + _m), CTRL_RD(RB120(2), 1)
%assign _m _m + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)

    ; --- one column d = tid per thread: K_end^T row, W = beta 2^cum K ---
%assign _i 0
%rep 32
    S_LDS               (R32 + _i), R3, (DWY_KS + 528*_i), CTRL_WR(0, 1) ; k[i][d]
%assign _i _i + 1
%endrep
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_EES + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R80 + _i), (R80 + _i), (R32 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _tq 0
%rep 4
    S_F32_TO_F16_PACK   (R64 + 4*_tq),     (R80 + 2*_tq + 1), (R80 + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 1), (R80 + 2*_tq + 9), (R80 + 2*_tq + 8), CTRL_ALU(1)
%assign _tq _tq + 1
%endrep
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_EES + 64 + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R80 + _i), (R80 + _i), (R48 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _tq 0
%rep 4
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 2), (R80 + 2*_tq + 1), (R80 + 2*_tq),     CTRL_ALU(1)
    S_F32_TO_F16_PACK   (R64 + 4*_tq + 3), (R80 + 2*_tq + 9), (R80 + 2*_tq + 8), CTRL_ALU(1)
%assign _tq _tq + 1
%endrep
    S_SHL_I             R4, R0, 6, CTRL_ALU(6)              ; d * 64
    S_IMAD_WIDE_U32_I   R14, R4, 1, R12, CTRL_ALU(6)
%assign _tq 0
%rep 4
    S_STG_E_128         R14, (DWY_OFF_KE + 16*_tq), (R64 + 4*_tq), CTRL_RD(2, 1) ; K_end^T row d
%assign _tq _tq + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R80 + 4*_k), RZ, (DWY_BGS + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R32 + 16*_h + _i), (R32 + 16*_h + _i), (R80 + _i), CTRL_ALU(1) ; W init
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep

    ; --- Q_dec column: 2^cum q (after the K_end^T stores read R64..R79) ---
%assign _i 0
%rep 32
%if _i == 0
    S_LDS               (R64 + _i), R3, (DWY_QS + 528*_i), CTRL_WR_WAIT(0, 4, 1)
%else
    S_LDS               (R64 + _i), R3, (DWY_QS + 528*_i), CTRL_WR(0, 1)
%endif
%assign _i _i + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R16 + 4*_k), RZ, (DWY_EGS + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R64 + 16*_h + _i), (R64 + 16*_h + _i), (R16 + _i), CTRL_ALU(1)
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep
    ; position of column d in its 32-segment (record order), as a byte offset
    S_LOP3_I            R4, R0, 96, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 6, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R0, 24, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R0, 1, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R4, R4, 4, R6, CTRL_ALU(6)
    S_IMAD_I            R4, R5, 16, R4, CTRL_ALU(6)
    S_IMAD_I            R4, R7, 4, R4, CTRL_ALU(6)          ; R4 = 4 * position(d)
    S_BAR_SYNC          CTRL_ALU(6)                         ; Ks and Qs reads done
%assign _i 0
%rep 32
    S_STS               R4, (DWY_QS + 528*_i), (R64 + _i), CTRL_RD(RB120(2), 1) ; Q_dec staging
%assign _i _i + 1
%endrep

    ; --- V chunk through Ks: thread (r, q) loads row r, columns q*32 .. +31 ---
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; sv_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(4)              ; v_stride
    S_SHL_I             R9, R2, 5, CTRL_ALU(1)              ; t0
    S_SHF_R_U32_I       R10, R0, 2, CTRL_ALU(6)             ; r
    S_IADD3_R           R9, R9, R10, RZ, CTRL_ALU(6)        ; t0 + r
    S_LOP3_I            R11, R0, 3, LOP3_AND, CTRL_ALU(6)   ; q
    S_IMAD_I            R5, R1, 4, R11, CTRL_ALU(6)         ; h*4 + q
    S_SHL_I             R5, R5, 5, CTRL_ALU(6)              ; h*128 + q*32
    S_IMAD_R            R5, R9, R8, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R5, 4, R6, CTRL_ALU(6)         ; pV
%assign _k 0
%rep 8
%if _k == 0
    S_LDG_E_128 (R64 + 4*_k), R14, (16*_k), CTRL_WR_WAIT(0, 4, 1), DWY_ROW
%else
    S_LDG_E_128 (R64 + 4*_k), R14, (16*_k), CTRL_WR(0, 1), DWY_ROW
%endif
%assign _k _k + 1
%endrep
    S_IMAD_I            R5, R10, 528, RZ, CTRL_ALU(6)
    S_IMAD_I            R5, R11, 128, R5, CTRL_ALU(6)       ; r*528 + q*128
%ifdef WY_MASK_TAIL
    DWY_ZERO_STRIPE
%endif
%assign _k 0
%rep 8
%if _k == 0
    S_STS_128           R5, (DWY_KS + 16*_k), (R64 + 4*_k), CTRL_RD_WAIT(RB120(2), 1, 1), DWY_ROW
%else
    S_STS_128           R5, (DWY_KS + 16*_k), (R64 + 4*_k), CTRL_RD(RB120(2), 1), DWY_ROW
%endif
%ifdef WY_MASK_TAIL
    S_STS_128           R5, (DWY_KS + 16*_k), R16, CTRL_RD(RB120(2), 1), PRED_NP4
%endif
%assign _k _k + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
%assign _i 0
%rep 32
    S_LDS               (R64 + _i), R3, (DWY_KS + 528*_i), CTRL_WR(0, 1) ; v[i][d]
%assign _i _i + 1
%endrep
%assign _h 0
%rep 2
%assign _k 0
%rep 4
    S_LDS_128           (R16 + 4*_k), RZ, (DWY_BES + 64*_h + 16*_k), CTRL_WR(1, 1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(3, 1)
%assign _i 0
%rep 16
    S_FMUL_R            (R64 + 16*_h + _i), (R64 + 16*_h + _i), (R16 + _i), CTRL_ALU(1) ; U init
%assign _i _i + 1
%endrep
%assign _h _h + 1
%endrep
    S_NOP               CTRL_ALU(4)

    ; --- (I + A) [W U] = [W U]: row i -= A[i][j] * row j, j ascending ---
%assign dwy_li 1
%assign dwy_lq 0
%assign dwy_ls 0
%rep 4
    DWY_FS_LOAD
%endrep
%assign dwy_ci 1
%assign dwy_cq 0
%assign dwy_cs 0
%rep 136
%assign _j0 (dwy_cq*4)
%assign _jn (dwy_ci - _j0)
%if _jn > 4
%assign _jn 4
%endif
%assign _e 0
%rep _jn
%if _e == 0
    S_FFMA_NEGA_R       (R32 + dwy_ci), (R16 + 4*dwy_cs + _e), (R32 + _j0 + _e), (R32 + dwy_ci), CTRL_WAIT((1 << (2 + dwy_cs)), 2)
%else
    S_FFMA_NEGA_R       (R32 + dwy_ci), (R16 + 4*dwy_cs + _e), (R32 + _j0 + _e), (R32 + dwy_ci), CTRL_ALU(2)
%endif
    S_FFMA_NEGA_R       (R64 + dwy_ci), (R16 + 4*dwy_cs + _e), (R64 + _j0 + _e), (R64 + dwy_ci), CTRL_ALU(2)
%assign _e _e + 1
%endrep
    DWY_FS_LOAD
%assign dwy_cq dwy_cq + 1
%if dwy_cq*4 >= dwy_ci
%assign dwy_cq 0
%assign dwy_ci dwy_ci + 1
%endif
%assign dwy_cs (dwy_cs + 1) % 4
%endrep
%if dwy_ci != 32
%error "DeltaNet WY forward substitution: group count"
%endif
    S_NOP               CTRL_ALU(4)

    ; --- U^T row d ---
    DWY_PACK32          R16, R64
    S_SHL_I             R5, R0, 6, CTRL_ALU(6)              ; d * 64
    S_IMAD_WIDE_U32_I   R14, R5, 1, R12, CTRL_ALU(6)
%assign _tq 0
%rep 4
    S_STG_E_128         R14, (DWY_OFF_U + 16*_tq), (R16 + 4*_tq), CTRL_RD(2, 1)
%assign _tq _tq + 1
%endrep
    S_BAR_SYNC          CTRL_ALU(6)                         ; V column reads done
%assign _i 0
%rep 32
    S_STS               R4, (DWY_KS + 528*_i), (R32 + _i), CTRL_RD(RB120(3), 1) ; W staging
%assign _i _i + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(12), 6)

    ; --- copy W, Q_dec (FP32 staging, record order) and M out as FP16 ---
    S_SHF_R_U32_I       R5, R0, 4, CTRL_ALU(1)              ; row (+ 8k)
    S_LOP3_I            R6, R0, 15, LOP3_AND, CTRL_ALU(6)   ; 8-column group
    S_IMAD_I            R7, R5, 528, RZ, CTRL_ALU(6)
    S_IMAD_I            R7, R6, 32, R7, CTRL_ALU(6)         ; staging row*528 + group*32
    S_SHL_I             R5, R5, 8, CTRL_ALU(6)
    S_IMAD_I            R5, R6, 16, R5, CTRL_ALU(6)         ; record row*256 + group*16
    S_IMAD_WIDE_U32_I   R14, R5, 1, R12, CTRL_ALU(6)
%assign _k 0
%rep 4
    S_LDS_128           (R32 + 8*_k), R7, (DWY_KS + 4224*_k), CTRL_WR(0, 1)
    S_LDS_128           (R36 + 8*_k), R7, (DWY_KS + 4224*_k + 16), CTRL_WR(0, 1)
    S_LDS_128           (R64 + 8*_k), R7, (DWY_QS + 4224*_k), CTRL_WR(0, 1)
    S_LDS_128           (R68 + 8*_k), R7, (DWY_QS + 4224*_k + 16), CTRL_WR(0, 1)
%assign _k _k + 1
%endrep
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(1)              ; M row
    S_LOP3_I            R6, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R8, R5, 144, RZ, CTRL_ALU(6)
    S_IMAD_I            R8, R6, 32, R8, CTRL_ALU(6)         ; row*144 + group*32
    S_LDS_128           R24, R8, DWY_MS, CTRL_WR(1, 1)
    S_LDS_128           R28, R8, (DWY_MS + 16), CTRL_WR(1, 1)
    S_SHL_I             R5, R5, 6, CTRL_ALU(6)
    S_IMAD_I            R5, R6, 16, R5, CTRL_ALU(6)
    S_IADD3_I           R5, R5, DWY_OFF_M, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R5, 1, R12, CTRL_ALU(1)        ; M record row
    S_NOP               CTRL_WAIT(1, 1)
%assign _k 0
%rep 4
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R16 + _e), (R32 + 8*_k + 2*_e + 1), (R32 + 8*_k + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R20 + _e), (R64 + 8*_k + 2*_e + 1), (R64 + 8*_k + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%ifndef SASS_SM120
    S_NOP               CTRL_ALU(4)                     ; finish FP16 packing before the vector store
%elifdef WY_MASK_TAIL
    S_NOP               CTRL_ALU(2)                     ; finish FP16 packing before the vector store
%endif
    S_STG_E_128         R14, (2048*_k), R16, CTRL_RD(2, 1)
    S_STG_E_128         R14, (DWY_OFF_Q + 2048*_k), R20, CTRL_RD(2, 1)
    S_NOP               CTRL_WAIT(4, 1)                     ; R16..R23 read before the next pack
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(2, 1)
%assign _e 0
%rep 4
    S_F32_TO_F16_PACK   (R16 + _e), (R24 + 2*_e + 1), (R24 + 2*_e), CTRL_ALU(1)
%assign _e _e + 1
%endrep
%ifndef SASS_SM120
    S_NOP               CTRL_ALU(4)                     ; finish FP16 packing before the vector store
%elifdef WY_MASK_TAIL
    S_NOP               CTRL_ALU(4)                     ; finish FP16 packing before the vector store
%endif
    S_STG_E_128         R10, 0, R16, CTRL_RD(2, 2)
    FINISH

; ============================================================================
; k_delta_chunk_state: one CTA per (head h, 16 value columns vb), S^T[16 v][128 k]
; held as HMMA C fragments (warp w owns k = 32w .. 32w+31, n-tile n = 8 keys),
; carried through the nC chunk records in order:
;   P1_w = S^T_w W^T_w, P2_w = S^T_w Q_dec^T_w        (S^T rounded to FP16)
;   V_new^T = U^T - sum_w P1_w,  O^T = sum_w P2_w + V_new^T M^T,  out = O / sqrt(128)
;   S^T_w = gtot * S^T_w + V_new^T K_end_w             (FP32 accumulate)
; The warp partials meet in shared memory (double buffered by chunk parity) and
; every warp sums them in warp order, so all four hold the same V_new^T.
; grid = (Hv, 8, 1), block = 128, regs = 120 (max R119), shmem = 0x8000
; c0[0x160] u64 rec_va, 0x168 u64 state_va ([Hv][128 v][128 k] f32),
; 0x170 u64 out_va ([T, valuewidth] f32), 0x178 u32 valuewidth, 0x17c u32 nC
; WY_MASK_TAIL: 0x180 u32 T
; Registers: R16..R31 S, R32..R39 S^T / V_new^T A fragments, R40..R55 W then
; K_end B fragments, R56..R71 Q_dec B fragments, R72..R79 U^T, R80..R83 M,
; R84 gtot, R88..R103 P1, R104..R119 P2. HMMA operand reads set read barrier 4.
; ============================================================================
KERNEL k_delta_chunk_state
%ifdef SASS_SM120
    S_CCTL_IVALL
%endif
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; h
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; vb
    S_MOV_C0            R32, 0x160, CTRL_ALU(1)             ; rec_va
    S_MOV_C0            R33, 0x164, CTRL_ALU(1)
    S_MOV_C0            R34, 0x168, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R35, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x170, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R37, 0x174, CTRL_ALU(1)
    S_MOV_C0            R85, 0x178, CTRL_ALU(1)             ; valuewidth
    S_MOV_C0            R3,  0x17c, CTRL_ALU(4)             ; nC (chunks left)

    S_SHF_R_U32_I       R40, R0, 5, CTRL_WAIT(7, 6)         ; w
    S_LOP3_I            R41, R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane
    S_SHF_R_U32_I       R42, R41, 2, CTRL_ALU(6)            ; g
    S_LOP3_I            R43, R41, 3, LOP3_AND, CTRL_ALU(6)  ; tq
    S_IMAD_R            R44, R1, R3, RZ, CTRL_ALU(6)        ; h * nC
    S_IMAD_WIDE_U32_I   R32, R44, DWY_REC, R32, CTRL_ALU(6) ; record of (h, chunk 0)
    S_SHL_I             R45, R43, 4, CTRL_ALU(6)            ; tq * 16
    S_IMAD_I            R46, R42, 64, R45, CTRL_ALU(6)      ; g*64 + tq*16
    S_IMAD_I            R47, R42, 256, R45, CTRL_ALU(6)
    S_IMAD_I            R47, R40, 64, R47, CTRL_ALU(6)      ; W row g, warp w, lane tq
    S_IMAD_WIDE_U32_I   R4, R47, 1, R32, CTRL_ALU(6)        ; pA (W, Q_dec)
    S_IMAD_I            R47, R40, 2048, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_KE, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R47, 1, R32, CTRL_ALU(6)        ; pB (K_end^T rows 32w + g)
    S_IMAD_I            R47, R2, 1024, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_U, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R47, 1, R32, CTRL_ALU(6)        ; pC (U^T rows vb*16 + g)
    S_IMAD_I            R47, R40, 512, R46, CTRL_ALU(6)
    S_IADD3_I           R47, R47, DWY_OFF_M, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R47, 1, R32, CTRL_ALU(6)       ; pD (M rows 8w + g)
    S_MOV_I             R86, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R86, DWY_OFF_G, R32, CTRL_ALU(6) ; pG
    S_IMAD_I            R48, R1, 8, R2, CTRL_ALU(6)         ; h*8 + vb
    S_IMAD_I            R48, R48, 16, R42, CTRL_ALU(6)      ; h*128 + vb*16 + g (value column)
    S_SHL_I             R47, R48, 7, CTRL_ALU(6)
    S_IMAD_I            R47, R40, 32, R47, CTRL_ALU(6)
    S_IMAD_I            R47, R43, 2, R47, CTRL_ALU(6)       ; column*128 + 32w + 2tq
    S_IMAD_WIDE_U32_I   R72, R47, 4, R34, CTRL_ALU(6)       ; state row g, keys 32w + 2tq
    S_IMAD_I            R47, R40, 8, RZ, CTRL_ALU(6)
    S_IMAD_I            R47, R43, 2, R47, CTRL_ALU(6)       ; token 8w + 2tq
%ifdef WY_MASK_TAIL
    S_MOV_C0            R87, 0x180, CTRL_ALU(6)
    S_ISUB_R            R87, R87, R47, CTRL_ALU(1)         ; T - first token of this lane
%endif
    S_IMAD_R            R47, R47, R85, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R14, R47, 4, R36, CTRL_ALU(6)       ; pO
    S_SHL_I             R2, R41, 4, CTRL_ALU(6)             ; sL = lane*16
    S_IMAD_I            R0, R40, 2048, R2, CTRL_ALU(6)      ; sW = w*2048 + lane*16
    S_IMAD_I            R1, R40, 512, R2, CTRL_ALU(6)
    S_IADD3_I           R1, R1, 8192, RZ, CTRL_ALU(6)       ; sL2 = 8192 + w*512 + lane*16

%assign _n 0
%rep 4
    S_LDG_E_64 (R16 + 4*_n), R72, (32*_n), CTRL_WR(5, 1)
    S_LDG_E_64 (R18 + 4*_n), R72, (4096 + 32*_n), CTRL_WR(5, 1)
%assign _n _n + 1
%endrep
%assign _n 0
%rep 4
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR(0, 1)
    S_LDG_E_128 (R56 + 4*_n), R4, (DWY_OFF_Q + 2048*_n), CTRL_WR(0, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(32, 1)                    ; S loaded

.dwy_chunk:
    S_LDG_E_128 R72, R8, 0,   CTRL_WR(1, 1)      ; U^T row vb*16 + g
    S_LDG_E_128 R76, R8, 512, CTRL_WR(1, 1)      ; U^T row vb*16 + g + 8
    S_LDG_E_128 R80, R10, 0,  CTRL_WR(1, 1)      ; M row 8w + g
    S_LDG_E  R84, R12, 0,     CTRL_WR(1, 1)      ; gtot

    ; S^T -> FP16 A fragments (k16 step s = n-tiles 2s, 2s + 1)
    S_F32_TO_F16_PACK   R32, R17, R16, CTRL_WAIT(16, 1)     ; previous chunk's HMMAs read R32..R39
    S_F32_TO_F16_PACK   R33, R19, R18, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R34, R21, R20, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R35, R23, R22, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R36, R25, R24, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R37, R27, R26, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R38, R29, R28, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R39, R31, R30, CTRL_ALU(6)

    ; P1 = S^T W^T, P2 = S^T Q_dec^T over this warp's 32 keys (wait W/Q and the
    ; previous O stores, which read R96..R99)
%assign _n 0
%rep 4
%if _n == 0
    S_HMMA_16816_F32    (R88 + 4*_n),  R32, (R40 + 4*_n), RZ, CTRL_WR_RD_WAIT(7, 4, 9, 4)
%else
    S_HMMA_16816_F32    (R88 + 4*_n),  R32, (R40 + 4*_n), RZ, CTRL_RD(4, 4)
%endif
    S_HMMA_16816_F32    (R104 + 4*_n), R32, (R56 + 4*_n), RZ, CTRL_RD(4, 4)
%assign _n _n + 1
%endrep
%assign _n 0
%rep 4
    S_HMMA_16816_F32    (R88 + 4*_n),  R36, (R42 + 4*_n), (R88 + 4*_n),  CTRL_RD(4, 4)
    S_HMMA_16816_F32    (R104 + 4*_n), R36, (R58 + 4*_n), (R104 + 4*_n), CTRL_RD(4, 4)
%assign _n _n + 1
%endrep

    ; K_end^T B fragments into R40..R55 once the HMMAs have read W
%assign _n 0
%rep 4
%if _n == 0
    S_LDG_E_128 (R40 + 4*_n), R6, (512*_n), CTRL_WR_WAIT(0, 16, 1)
%else
    S_LDG_E_128 (R40 + 4*_n), R6, (512*_n), CTRL_WR(0, 1)
%endif
%assign _n _n + 1
%endrep
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)
    S_NOP               CTRL_YLD(12)                        ; >= 36c after the last HMMA
%assign _n 0
%rep 4
    S_STS_128           R0, (512*_n), (R88 + 4*_n), CTRL_RD(RB120(5), 1)
    S_STS_128           R0, (8192 + 512*_n), (R104 + 4*_n), CTRL_RD(RB120(5), 1)
%assign _n _n + 1
%endrep
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)

    ; sum P1 over warps 0..3 in order; P2 of n-tile w over warps 0..3
%assign _n 0
%rep 4
    S_LDS_128           (R88 + 4*_n),  R2, (512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R104 + 4*_n), R2, (2048 + 512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R56 + 4*_n),  R2, (4096 + 512*_n), CTRL_WR(2, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(4, 1)
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R104 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R56 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _n 0
%rep 4
    S_LDS_128           (R104 + 4*_n), R2, (6144 + 512*_n), CTRL_WR(2, 1)
    S_LDS_128           (R56 + 4*_n),  R1, (2048*_n), CTRL_WR(3, 1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_WAIT(4, 1)
%assign _k 0
%rep 16
    S_FADD_R            (R88 + _k), (R88 + _k), (R104 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_WAIT(8, 1)
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R60 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R64 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 4
    S_FADD_R            (R56 + _k), (R56 + _k), (R68 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep

    ; V_new^T = U^T - P1 (FP32), then FP16 A fragments
%assign _n 0
%rep 4
%if _n == 0
    S_F16_TO_F32_H0     (R104 + 4*_n), (R72 + _n), CTRL_WAIT(2, 1)
%else
    S_F16_TO_F32_H0     (R104 + 4*_n), (R72 + _n), CTRL_ALU(1)
%endif
    S_F16_TO_F32_H1     (R105 + 4*_n), (R72 + _n), CTRL_ALU(1)
    S_F16_TO_F32_H0     (R106 + 4*_n), (R76 + _n), CTRL_ALU(1)
    S_F16_TO_F32_H1     (R107 + 4*_n), (R76 + _n), CTRL_ALU(1)
%assign _n _n + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _k 0
%rep 16
    S_FSUB_R            (R104 + _k), (R104 + _k), (R88 + _k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
    S_NOP               CTRL_ALU(4)
%assign _k 0
%rep 8
    S_F32_TO_F16_PACK   (R32 + _k), (R105 + 2*_k), (R104 + 2*_k), CTRL_ALU(1)
%assign _k _k + 1
%endrep
%assign _k 0
%rep 16
    S_FMUL_R            (R16 + _k), (R16 + _k), R84, CTRL_ALU(1) ; S *= gtot
%assign _k _k + 1
%endrep

    ; S^T += V_new^T K_end (4 n-tiles x 2 k16 steps); O^T = P2 + V_new^T M^T
    S_HMMA_16816_F32    R16, R32, R40, R16, CTRL_WR_RD_WAIT(7, 4, 1, 6)
    S_HMMA_16816_F32    R20, R32, R44, R20, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R24, R32, R48, R24, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R28, R32, R52, R28, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R96, R32, R80, R56, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R16, R36, R42, R16, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R20, R36, R46, R20, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R24, R36, R50, R24, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R28, R36, R54, R28, CTRL_RD(4, 6)
    S_HMMA_16816_F32    R96, R36, R82, R96, CTRL_RD(4, 6)

    ; next chunk's record (loads read their pointers before they complete: all waited)
    S_IMAD_WIDE_U32_I   R4,  R86, DWY_REC, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R86, DWY_REC, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R86, DWY_REC, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R86, DWY_REC, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R86, DWY_REC, R12, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(6)
%ifdef WY_MASK_TAIL
    S_ISETP_S32_I       CMP_GT, P1, R87, 0, CTRL_ALU(1)
    S_ISETP_S32_I       CMP_GT, P2, R87, 1, CTRL_ALU(1)
    S_IADD3_I           R87, R87, -32, RZ, CTRL_ALU(1)
%endif
    S_ISETP_U32_I       CMP_NE, P0, R3, 0, CTRL_YLD(13)     ; P0: another chunk
%assign _n 0
%rep 4
%if _n == 0
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR_WAIT(0, 16, 1), PRED_P0
%else
    S_LDG_E_128 (R40 + 4*_n), R4, (2048*_n), CTRL_WR(0, 1), PRED_P0
%endif
    S_LDG_E_128 (R56 + 4*_n), R4, (DWY_OFF_Q + 2048*_n), CTRL_WR(0, 1), PRED_P0
%assign _n _n + 1
%endrep
    S_LOP3_I            R0, R0, 16384, LOP3_XOR, CTRL_ALU(1) ; other partial buffer
    S_LOP3_I            R1, R1, 16384, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R2, R2, 16384, LOP3_XOR, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R100, R85, 4, R14, CTRL_ALU(1)      ; pO + valuewidth*4 (token + 1)
    S_NOP               CTRL_YLD(12)                        ; >= 36c after the O HMMA
    S_FMUL_I            R96, R96, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R97, R97, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R98, R98, F32_INV_SQRT128, CTRL_ALU(1)
    S_FMUL_I            R99, R99, F32_INV_SQRT128, CTRL_ALU(4)
    S_STG_E             R14,  0,  R96, CTRL_RD(3, 1), DWY_EVEN ; (token 8w + 2tq,     value g)
    S_STG_E             R100, 0,  R97, CTRL_RD(3, 1), DWY_ODD  ; (token 8w + 2tq + 1, value g)
    S_STG_E             R14,  32, R98, CTRL_RD(3, 1), DWY_EVEN ; value g + 8
    S_STG_E             R100, 32, R99, CTRL_RD(3, 1), DWY_ODD
    S_IMAD_WIDE_U32_I   R14, R85, 128, R14, CTRL_WAIT(8, 1) ; next 32 tokens (stores read pO)
    S_NOP               CTRL_YLD(12)                        ; S HMMAs done before the next pack
    S_BRA               .dwy_chunk, PRED_P0, CTRL_ALU(5)

    ; final state
    S_S2R               R88, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R89, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R90, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R92, 0x168, CTRL_ALU(1)
    S_MOV_C0            R93, 0x16c, CTRL_ALU(4)
    S_SHF_R_U32_I       R91, R88, 5, CTRL_WAIT(7, 6)        ; w
    S_LOP3_I            R94, R88, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHF_R_U32_I       R95, R94, 2, CTRL_ALU(6)            ; g
    S_LOP3_I            R94, R94, 3, LOP3_AND, CTRL_ALU(6)  ; tq
    S_IMAD_I            R89, R89, 8, R90, CTRL_ALU(6)
    S_IMAD_I            R89, R89, 16, R95, CTRL_ALU(6)      ; value column
    S_SHL_I             R89, R89, 7, CTRL_ALU(6)
    S_IMAD_I            R89, R91, 32, R89, CTRL_ALU(6)
    S_IMAD_I            R89, R94, 2, R89, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R92, R89, 4, R92, CTRL_ALU(6)
%assign _n 0
%rep 4
    S_STG_E_64          R92, (32*_n), (R16 + 4*_n), CTRL_ALU(1)
    S_STG_E_64          R92, (4096 + 32*_n), (R18 + 4*_n), CTRL_ALU(1)
%assign _n _n + 1
%endrep
    FINISH
%ifndef SASS_SM120
%define SASS_STALL(st, wr, rd) (st)
%define RB120(bar)  7
%define WB120(mask) 0
%endif
%endif
