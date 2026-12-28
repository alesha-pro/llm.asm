; ============================================================================
; PREFILL KERNEL 7C: k_causal_gqa_hmma_4w_batch* (SM86 Ampere)
; Hand-Assembled 4-Warp Pipelined Bc=32 Q-in-Registers HMMA.16816.F32.F16
; FlashAttention-2 (D=128) with Fused Q8_0 / Packed-FP16 Epilogue!
;
; Architecture & Optimizations over 2-warp Bc=16 k_causal_gqa_hmma_batch:
;   - 4 warps/CTA (128 threads), regs=168 (3 CTAs/SM = 12 warps/SM on SM86),
;     16 KB SMEM (0x4000, 3 CTAs/SM = 48 KB <= 64 KB carveout).
;   - Adaptive GQA warp assignment via c0[0x1a8] = h_per_cta in {1, 2, 4}:
;       h_per_cta=4 (GQA % 4 == 0: 4B/8B/32B): 4 Q-heads x Br=16 (0 causal waste)
;       h_per_cta=2 (GQA % 2 == 0: 0.6B):      2 Q-heads x Br=32
;       h_per_cta=1 (odd GQA: 14B, MHA):       1 Q-head  x Br=64
;     All 4 warps share 1 KV head -> 2x KV DRAM bandwidth reduction vs 2-warp!
;   - Q[16, 128] FP16 lives permanently in registers R32..R63 (32 regs/thread):
;     ZERO smem_Q after prologue, ZERO Q LDSM instructions inside the KV loop!
;   - Bc=32 KV tile in 16 KB flat XOR-swizzled SMEM (smem_K 8 KB + smem_V 8 KB,
;     c_swiz = c ^ (r & 7)): 100% coalesced 128B global loads, 0 SMEM bank
;     conflicts on STS.128, LDSM.16.M88.4, and LDSM.16.MT88.4!
;   - Staggered KV global prefetch in R128..R143 (bar 0):
;       * V[t]   4x LDG.E.128 overlaps 100% with S = Q @ K[t]^T + Softmax
;       * K[t+1] 4x LDG.E.128 overlaps 100% with O += P @ V[t]
;     Eliminates all serialized FP16 KV round trips and halves BAR.SYNC count!
;   - 4 independent S[16, 32] accumulators (S0..S3 = R16..R31) -> 4-cycle HMMA
;     issue rate in Q@K^T (zero RAW stalls); 16 MUFU.EX2 interleaved inside 64
;     FMUL O-rescales (half as many rescales/reductions per KV token!).
;
;   grid_x = n_heads / h_per_cta, grid_y = ceil(B / (64 / h_per_cta)),
;   block_x = 128, regs = 168 (max reg R159), shmem = 0x4000.
;   cbuf0 ABI: identical to k_causal_gqa_hmma_batch + c0[0x1a8] = h_per_cta.
; ============================================================================

; Issue cooperative KV global prefetch into R128..R143 on wr_bar 0.
;   %1 = global ptr lo reg (148 for K, 150 for V)
;   Requires P5 = (t + row16 <= max_kv_cta), P6 = (t + row16 + 16 <= max_kv_cta).
%macro HMMA4W_ISSUE_KV 1
%if CACHE_HALF
    S_LDG_E_128         128, %1, 0,    CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         132, %1, 128,  CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         136, %1, 4096, CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         140, %1, 4224, CTRL_WR(0, 2), PRED_P6
%else
    S_LDG_E_128         128, %1, 0,    CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         132, %1, 16,   CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         136, %1, 256,  CTRL_WR(0, 1), PRED_P5
    S_LDG_E_128         140, %1, 272,  CTRL_WR(0, 2), PRED_P5
%endif
%endmacro

; Drain bar 0 prefetch, store [32, 128] FP16 into SMEM, advance ptr, BAR.SYNC.
;   %1 = global ptr lo reg (148 for K, 150 for V)
;   %2 = SMEM base offset (0x0000 for K, 0x2000 for V)
;   %3 = unique suffix label for CTA-uniform interior zero-skip branch
;   Requires P0 = CTA-uniform (t + 31 <= max_kv_cta) when CACHE_HALF==1!
;   Clobbers R0..R8, 128..143. Preserves R16..R127, 144..159 (except %1:%1+1), P0, P1, P5, P6.
%macro HMMA4W_COMMIT_KV 3
%if CACHE_HALF
    S_MOV_I             R0, 1, CTRL_ALU(1)
    S_BRA               .hmma4w_nozero_%3, PRED_P0, CTRL_WAIT(1, 5) ; wait bar 0; skip zeroing on interior tiles!
    %assign _z 128
    %rep 8
        S_MOV_I         _z, 0, CTRL_ALU(1), PRED_NP5
        %assign _z _z+1
    %endrep
    %assign _z 136
    %rep 7
        S_MOV_I         _z, 0, CTRL_ALU(1), PRED_NP6
        %assign _z _z+1
    %endrep
    S_MOV_I             143, 0, CTRL_ALU(6), PRED_NP6
.hmma4w_nozero_%3:
    S_STS_128           152, (%2 + 0x0000), 128, CTRL_RD(5, 1)
    S_STS_128           152, (%2 + 0x0080), 132, CTRL_RD(5, 1)
    S_STS_128           152, (%2 + 0x1000), 136, CTRL_RD(5, 1)
    S_STS_128           152, (%2 + 0x1080), 140, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   %1, R0, 8192, %1, CTRL_ALU(6)       ; +32 rows * 256 B
    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; wait STS bar 5 + publish
%else
    ; Drain lo FP32 (bar 0), pack -> R0..R7, issue hi FP32 (bar 0), store lo,
    ; drain hi, pack -> R0..R7, store hi, advance ptr +16384, BAR.SYNC.
    S_F32_TO_F16_PACK   R0, 129, 128, CTRL_WAIT(1, 1), PRED_P5
    S_F32_TO_F16_PACK   R1, 131, 130, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R2, 133, 132, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R3, 135, 134, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R4, 137, 136, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R5, 139, 138, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R6, 141, 140, CTRL_ALU(1), PRED_P5
    S_F32_TO_F16_PACK   R7, 143, 142, CTRL_ALU(1), PRED_P5
    S_LDG_E_128         128, %1, 8192, CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         132, %1, 8208, CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         136, %1, 8448, CTRL_WR(0, 1), PRED_P6
    S_LDG_E_128         140, %1, 8464, CTRL_WR(0, 1), PRED_P6
    %assign _z 0
    %rep 7
        S_MOV_I         _z, 0, CTRL_ALU(1), PRED_NP5
        %assign _z _z+1
    %endrep
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP5
    S_STS_128           152, (%2 + 0x0000), R0, CTRL_RD(5, 1)
    S_STS_128           152, (%2 + 0x0080), R4, CTRL_RD(5, 2)
    ; Wait hi LDG (bar 0 = 1) + lo STS (bar 5 = 32) -> mask 33
    S_MOV_I             R8, 1, CTRL_WAIT(33, 1)
    S_F32_TO_F16_PACK   R0, 129, 128, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R1, 131, 130, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R2, 133, 132, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R3, 135, 134, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R4, 137, 136, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R5, 139, 138, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R6, 141, 140, CTRL_ALU(1), PRED_P6
    S_F32_TO_F16_PACK   R7, 143, 142, CTRL_ALU(1), PRED_P6
    %assign _z 0
    %rep 7
        S_MOV_I         _z, 0, CTRL_ALU(1), PRED_NP6
        %assign _z _z+1
    %endrep
    S_MOV_I             R7, 0, CTRL_ALU(6), PRED_NP6
    S_STS_128           152, (%2 + 0x1000), R0, CTRL_RD(5, 1)
    S_STS_128           152, (%2 + 0x1080), R4, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   %1, R8, 16384, %1, CTRL_ALU(6)      ; +32 rows * 512 B
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endif
%endmacro

align 256
%assign OUT_HALF 0
%rep 2
%assign CACHE_HALF 0
%rep 2
%if OUT_HALF
%if CACHE_HALF
global k_causal_gqa_hmma_4w_batch_f16_outf16
k_causal_gqa_hmma_4w_batch_f16_outf16:
%else
global k_causal_gqa_hmma_4w_batch_outf16
k_causal_gqa_hmma_4w_batch_outf16:
%endif
%else
%if CACHE_HALF
global k_causal_gqa_hmma_4w_batch_f16
k_causal_gqa_hmma_4w_batch_f16:
%else
global k_causal_gqa_hmma_4w_batch
k_causal_gqa_hmma_4w_batch:
%endif
%endif
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)         ; tid = 0..127
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; ctaid.x
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)       ; ctaid.y
    S_S2R               R3, SR_LANEID, CTRL_WR(3, 1)        ; lane = 0..31

    ; Zero all 64 FP32 O accumulators (R64..R127) while S2R completes!
    %assign _oi 64
    %rep 64
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi _oi+1
    %endrep

    ; Init online softmax state: m0=m1=-1e20, l0=l1=0
    S_MOV_I             144, F32_NEG_1E20, CTRL_ALU(1)      ; m0
    S_MOV_I             145, F32_NEG_1E20, CTRL_ALU(1)      ; m1
    S_MOV_I             146, F32_ZERO, CTRL_ALU(1)          ; l0
    S_MOV_I             147, F32_ZERO, CTRL_ALU(1)          ; l1

    ; Load state_va -> B (R4) and start_pos (R5)
    S_MOV_C0            R6, 0x188, CTRL_ALU(1)
    S_MOV_C0            R7, 0x18c, CTRL_ALU(6)
    S_LDG_E             R4, R6, 16, CTRL_WR(4, 1)           ; B
    S_LDG_E             R5, R6, 20, CTRL_WR(4, 2)           ; start_pos

    ; Compute warp w = tid>>5 (0..3), row16 (159) = tid>>3, col8 (R10) = tid&7
    S_SHF_R_U32_I       R8,  R0, 5, CTRL_WAIT(15, 1)        ; w = 0..3
    S_SHF_R_U32_I       159, R0, 3, CTRL_ALU(1)             ; row16 = 0..15
    S_LOP3_I            R10, R0, 7, LOP3_AND, CTRL_ALU(1)   ; col8 = 0..7
    S_MOV_C0            R17, 0x1a8, CTRL_ALU(6)             ; h_per_cta in {1, 2, 4}

    S_ISETP_U32_I       CMP_EQ, P1, R17, 4, CTRL_ALU(1)     ; P1 = (h == 4)
    S_ISETP_U32_I       CMP_EQ, P2, R17, 2, CTRL_YLD(13)    ; P2 = (h == 2)

    ; w_head_off (R9): h==4 -> w, h==2 -> w>>1, h==1 -> 0
    S_SHF_R_U32_I       R11, R8, 1, CTRL_ALU(6)             ; w >> 1
    S_SEL_R             R9, R11, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R9, R8, R9, P1, CTRL_ALU(6)

    ; w_row_off (R12): h==4 -> 0, h==2 -> (w&1)*16, h==1 -> w*16
    S_LOP3_I            R13, R8, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R13, R13, 4, CTRL_ALU(1)            ; (w&1)*16
    S_SHL_I             R14, R8, 4, CTRL_ALU(6)             ; w*16
    S_SEL_R             R12, R13, R14, P2, CTRL_ALU(6)
    S_SEL_R             R12, RZ, R12, P1, CTRL_ALU(6)

    ; b_cta_step (R13): h==4 -> 16, h==2 -> 32, h==1 -> 64
    S_MOV_I             R14, 32, CTRL_ALU(1)
    S_MOV_I             R15, 64, CTRL_ALU(1)
    S_MOV_I             R16, 16, CTRL_ALU(6)
    S_SEL_R             R13, R14, R15, P2, CTRL_ALU(6)
    S_SEL_R             R13, R16, R13, P1, CTRL_ALU(6)

    ; base_h = ctaid.x * h_per_cta, q_h (R9) = base_h + w_head_off, kh (R1) = (base_h * gqa_recip) >> 16
    S_IMAD_R            R11, R1, R17, RZ, CTRL_ALU(1)       ; base_h
    S_MOV_C0            R14, 0x19c, CTRL_ALU(6)             ; gqa_recip
    S_IADD3_R           R9, R11, R9, RZ, CTRL_ALU(1)        ; q_h
    S_IMAD_R            R1, R11, R14, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R1, R1, 16, CTRL_ALU(1)             ; kh
    S_IMAD_R            R11, R2, R13, RZ, CTRL_ALU(6)       ; b_cta = ctaid.y * b_cta_step
    S_IADD3_R           R12, R11, R12, RZ, CTRL_ALU(6)      ; b_warp = b_cta + w_row_off

    ; Wait bar 4 (mask=16) for B (R4) and start_pos (R5)
    S_IADD3_R           157, R5, R12, RZ, CTRL_WAIT(16, 1)  ; min_q_warp = start_pos + b_warp
    S_IADD3_I           R14, R4, -1, RZ, CTRL_ALU(1)        ; B - 1
    S_IADD3_R           R15, R11, R13, RZ, CTRL_ALU(6)      ; b_cta + b_cta_step
    S_IADD3_I           R15, R15, -1, RZ, CTRL_ALU(6)       ; b_cta + b_cta_step - 1
    S_ISETP_U32_R       CMP_LT, P0, R15, R14, CTRL_YLD(13)
    S_SEL_R             R14, R15, R14, P0, CTRL_ALU(6)      ; min(B-1, b_cta+step-1)
    S_IADD3_R           156, R5, R14, RZ, CTRL_ALU(1)       ; max_kv_cta
    S_SHF_R_U32_I       R14, R3, 2, CTRL_ALU(6)             ; g = lane >> 2 (0..7)
    S_IADD3_R           158, 157, R14, RZ, CTRL_ALU(6)      ; q0_pos = start_pos + b_warp + g

    ; --- PROLOGUE: Each warp loads Q[16, 128] * att_scale -> smem[w*0x1000] -> R32..R63 ---
    S_SHF_R_U32_I       R13, R3, 1, CTRL_ALU(1)             ; r_q = lane >> 1 (0..15)
    S_LOP3_I            R14, R3, 1, LOP3_AND, CTRL_ALU(6)   ; h_q = lane & 1 (0..1)
    S_IADD3_R           R15, R12, R13, RZ, CTRL_ALU(6)      ; b_q = b_warp + r_q
    S_ISETP_U32_R       CMP_LT, P0, R15, R4, CTRL_YLD(13)   ; P0 = (b_q < B)

    ; g_q_ptr (R20:R21) = pqkv_va + (b_q * qkv_dim + q_h * 128 + h_q * 8) * 4
    S_MOV_C0            R20, 0x170, CTRL_ALU(1)
    S_MOV_C0            R21, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x190, CTRL_ALU(1)             ; qkv_dim
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)             ; att_scale
    S_MOV_I             R25, 1, CTRL_ALU(6)                 ; const 1
    S_IMAD_R            R17, R15, R16, RZ, CTRL_ALU(6)      ; b_q * qkv_dim
    S_IMAD_I            R17, R9, 128, R17, CTRL_ALU(6)      ; + q_h * 128
    S_IMAD_I            R17, R14, 8, R17, CTRL_ALU(6)       ; + h_q * 8
    S_IMAD_WIDE_U32_I   R20, R17, 4, R20, CTRL_ALU(6)

    ; s_q_st (R18) = w*0x1000 + r_q*32 + (h_q ^ ((r_q>>2)&1))*16
    S_SHF_R_U32_I       R19, R13, 2, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R14, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R18, R13, 32, R19, CTRL_ALU(6)
    S_SHL_I             R19, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R18, R18, R19, RZ, CTRL_ALU(1)      ; s_q_st
    S_MOV_I             R19, 0, CTRL_ALU(6)                 ; sub = 0..7

.hmma4w_load_q_lp:
    S_LDG_E_128         128, R20, 0,  CTRL_WR(0, 1), PRED_P0
    S_LDG_E_128         132, R20, 16, CTRL_WR(0, 2), PRED_P0
    S_FMUL_R            128, 128, R24, CTRL_WAIT(1, 1), PRED_P0
    S_FMUL_R            129, 129, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            130, 130, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            131, 131, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            132, 132, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            133, 133, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            134, 134, R24, CTRL_ALU(1), PRED_P0
    S_FMUL_R            135, 135, R24, CTRL_ALU(4), PRED_P0
    S_F32_TO_F16_PACK   128, 129, 128, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   129, 131, 130, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   130, 133, 132, CTRL_ALU(1), PRED_P0
    S_F32_TO_F16_PACK   131, 135, 134, CTRL_ALU(1), PRED_P0
    S_MOV_I             128, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             129, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             130, 0, CTRL_ALU(1), PRED_NP0
    S_MOV_I             131, 0, CTRL_ALU(6), PRED_NP0
    S_STS_128           R18, 0, 128, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I   R20, R25, 64, R20, CTRL_WAIT(32, 1)
    S_IADD3_I           R18, R18, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R19, R19, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R19, 8, CTRL_YLD(13)
    S_BRA               .hmma4w_load_q_lp, PRED_P1, CTRL_ALU(5)

    S_BAR_SYNC          CTRL_ALU(6)                         ; publish smem_Q[0..3]

    ; Load warp's entire Q[16, 128] FP16 into R32..R63 (zero smem_Q after this!)
    S_LOP3_I            R15, R3, 15, LOP3_AND, CTRL_ALU(1)  ; r_l = lane & 15
    S_SHF_R_U32_I       R16, R3, 4, CTRL_ALU(6)             ; h_l = lane >> 4
    S_SHF_R_U32_I       R17, R15, 2, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 32, R17, CTRL_ALU(6)
    S_SHL_I             R18, R8, 12, CTRL_ALU(6)            ; w * 0x1000
    S_IADD3_R           R18, R18, R17, RZ, CTRL_ALU(6)      ; s_q_ldsm

    S_LDSM_16_M88_4     R32, R18, 0x000, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R36, R18, 0x200, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R40, R18, 0x400, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R44, R18, 0x600, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R48, R18, 0x800, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R52, R18, 0xa00, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R56, R18, 0xc00, CTRL_WR(0, 1)
    S_LDSM_16_M88_4     R60, R18, 0xe00, CTRL_WR(0, 2)
    S_BAR_SYNC          CTRL_WAIT(1, 6)                     ; Q in R32..R63; SMEM 100% free!

    ; --- Setup flat XOR-swizzled KV SMEM & global pointers ---
    ; s_kv_st (152) = row16 * 256 + (col8 ^ (row16 & 7)) * 16
    S_LOP3_I            R17, 159, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R10, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            152, 159, 256, R17, CTRL_ALU(1)     ; s_kv_st

    ; g_k_ptr (148:149) = k_cache_l + kh*kv_head_stride + row16*(512>>CH) + col8*(32>>CH)
    ; g_v_ptr (150:151) = v_cache_l + kh*kv_head_stride + row16*(512>>CH) + col8*(32>>CH)
    S_MOV_C0            148, 0x178, CTRL_ALU(1)
    S_MOV_C0            149, 0x17c, CTRL_ALU(1)
    S_MOV_C0            150, 0x180, CTRL_ALU(1)
    S_MOV_C0            151, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(6)             ; kv_head_stride
    S_IMAD_R            R17, R1, R14, RZ, CTRL_ALU(6)       ; kh * kv_head_stride
    S_IMAD_I            R17, 159, (512 >> CACHE_HALF), R17, CTRL_ALU(6)
    S_IMAD_I            R17, R10, (32 >> CACHE_HALF), R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   148, R17, 1, 148, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   150, R17, 1, 150, CTRL_ALU(1)

    ; s_v_ldsm (154) = 0x2000 + r_v * 256 + (h_v ^ (r_v & 7)) * 16   (r_v=R15, h_v=R16)
    S_LOP3_I            R17, R15, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            R17, R15, 256, R17, CTRL_ALU(6)
    S_IADD3_I           154, R17, 0x2000, RZ, CTRL_ALU(1)   ; s_v_ldsm

    ; s_k_ldsm (153) = r_k * 256 + (h_k ^ (r_k & 7)) * 16
    ;   r_k = (lane & 7) + (lane >> 4) * 8, h_k = (lane >> 3) & 1
    S_LOP3_I            R15, R3, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R15, R16, 8, R15, CTRL_ALU(1)       ; r_k
    S_SHF_R_U32_I       R16, R3, 3, CTRL_ALU(6)
    S_LOP3_I            R16, R16, 1, LOP3_AND, CTRL_ALU(1)  ; h_k
    S_LOP3_I            R17, R15, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R17, R16, R17, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R17, R17, 4, CTRL_ALU(6)
    S_IMAD_I            153, R15, 256, R17, CTRL_ALU(1)     ; s_k_ldsm
    S_MOV_I             155, 0, CTRL_ALU(1)                 ; t_base = 0

    ; --- Prime K[0] into smem_K, then issue V[0] prefetch on bar 0 ---
    S_IADD3_I           R14, 159, 16, RZ, CTRL_ALU(1)       ; row16 + 16
    S_MOV_I             R15, 31, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LE, P0, R15, 156, CTRL_ALU(1)   ; P0 = CTA-uniform (31 <= max_kv_cta)
    S_ISETP_U32_R       CMP_LE, P5, 159, 156, CTRL_ALU(1)   ; P5 = (row16 <= max_kv_cta)
    S_ISETP_U32_R       CMP_LE, P6, R14, 156, CTRL_YLD(13)  ; P6 = (row16+16 <= max_kv_cta)
    HMMA4W_ISSUE_KV     148
    HMMA4W_COMMIT_KV    148, 0x0000, k0
    HMMA4W_ISSUE_KV     150                                 ; V[0] overlaps Q@K[0]^T + Softmax!

    ; ========================================================================
    ; MAIN KV-TILE LOOP (Bc = 32): t_base = 0, 32, ..., <= max_kv_cta
    ; Invariant at loop entry:
    ;   - K[t] is published in smem_K (0x0000..0x1FFF), s_k_ldsm (153) at addr_0
    ;   - V[t] prefetch is in flight in R128..R143 on bar 0 (predicates P5, P6)
    ;   - smem_V (0x2000..0x3FFF) is free to overwrite
    ; ========================================================================
.hmma4w_kv_lp:
    ; --- 1. S = Q @ K[t]^T ([16,128] @ [128,32] -> S0..S3 = R16..R31): 32 HMMAs, 0 Q LDSMs! ---
    S_LDSM_16_M88_4     R0,  153, 0x0000, CTRL_WR_RD_WAIT(1, 3, 0, 1) ; K_lo[0]
    S_LDSM_16_M88_4     R4,  153, 0x1000, CTRL_WR_RD_WAIT(1, 3, 0, 2) ; K_hi[0]
    S_LOP3_I            153, 153, 0x20, LOP3_XOR, CTRL_WAIT(8, 6)     ; -> addr_1
    S_LDSM_16_M88_4     R8,  153, 0x0000, CTRL_WR_RD_WAIT(2, 4, 0, 1) ; K_lo[1]
    S_LDSM_16_M88_4     R12, 153, 0x1000, CTRL_WR_RD_WAIT(2, 4, 0, 2) ; K_hi[1]

    %assign _k 0
    %rep 8
        %assign _q (32 + 4 * _k)
        %if (_k & 1) == 0
            %assign _kb 0
            %assign _wbm 2          ; bar 1
            %assign _prdm 16        ; rd_bar 4 of k+1
            %assign _nwb 1
            %assign _nrd 3
            %assign _xd 0x60
        %else
            %assign _kb 8
            %assign _wbm 4          ; bar 2
            %assign _prdm 8         ; rd_bar 3 of k+1
            %assign _nwb 2
            %assign _nrd 4
            %assign _xd 0x20
        %endif
        %if _k == 0
            S_HMMA_16816_F32 R16, _q, (_kb + 0), RZ,  CTRL_WAIT(_wbm, 4)
            S_HMMA_16816_F32 R20, _q, (_kb + 2), RZ,  CTRL_ALU(4)
            S_HMMA_16816_F32 R24, _q, (_kb + 4), RZ,  CTRL_ALU(4)
            S_HMMA_16816_F32 R28, _q, (_kb + 6), RZ,  CTRL_ALU(4)
        %else
            S_HMMA_16816_F32 R16, _q, (_kb + 0), R16, CTRL_WAIT(_wbm, 4)
            S_HMMA_16816_F32 R20, _q, (_kb + 2), R20, CTRL_ALU(4)
            S_HMMA_16816_F32 R24, _q, (_kb + 4), R24, CTRL_ALU(4)
            S_HMMA_16816_F32 R28, _q, (_kb + 6), R28, CTRL_ALU(4)
        %endif
        %if _k < 6
            %assign _nk (_k + 2)
            %assign _hi80 ((_nk >= 4) * 0x80)
            S_LOP3_I        153, 153, _xd, LOP3_XOR, CTRL_WAIT(_prdm, 6)
            S_LDSM_16_M88_4 (_kb + 0), 153, (0x0000 + _hi80), CTRL_WR_RD_WAIT(_nwb, _nrd, 0, 1)
            S_LDSM_16_M88_4 (_kb + 4), 153, (0x1000 + _hi80), CTRL_WR_RD_WAIT(_nwb, _nrd, 0, 2)
        %elif _k == 6
            ; Restore 153 back to addr_0 (0x60 ^ 0x60 = 0); 16+8=24c HMMA gap!
            S_LOP3_I        153, 153, 0x60, LOP3_XOR, CTRL_WAIT(16, 8)
        %endif
        %assign _k _k+1
    %endrep

    ; --- 2. Causal Mask (skipped on all interior tiles where t_base + 31 <= min_q_warp!) ---
    ; Note: 4+4+4+4 (k=7 HMMAs) + 6 + 13 + 5 = 40c >= 24c before S0..S3 are read!
    S_IADD3_I           R0, 155, 31, RZ, CTRL_ALU(6)        ; t_end = t_base + 31
    S_ISETP_U32_R       CMP_LE, P1, R0, 157, CTRL_YLD(13)   ; warp-uniform!
    S_BRA               .hmma4w_softmax, PRED_P1, CTRL_ALU(5)

    ; Diagonal / tail tile: mask any kv_col > q_pos to -1.58e30f (uses P1..P4 ONLY!)
    S_S2R               R10, SR_LANEID, CTRL_WR(1, 2)
    S_MOV_I             R0, F32_NEG_1P6E30, CTRL_ALU(1)
    S_IADD3_I           R11, 158, 8, RZ, CTRL_ALU(1)        ; q1_pos = q0_pos + 8
    S_LOP3_I            R1, R10, 3, LOP3_AND, CTRL_WAIT(2, 6) ; t = lane & 3
    S_IMAD_I            R1, R1, 2, 155, CTRL_ALU(6)         ; c0 = t_base + 2*t
    S_IADD3_I           R2, R1, 1, RZ, CTRL_ALU(1)          ; c1
    S_IADD3_I           R3, R1, 8, RZ, CTRL_ALU(1)          ; c2
    S_IADD3_I           R4, R1, 9, RZ, CTRL_ALU(1)          ; c3
    S_IADD3_I           R5, R1, 16, RZ, CTRL_ALU(1)         ; c4
    S_IADD3_I           R6, R1, 17, RZ, CTRL_ALU(1)         ; c5
    S_IADD3_I           R7, R1, 24, RZ, CTRL_ALU(1)         ; c6
    S_IADD3_I           R8, R1, 25, RZ, CTRL_ALU(6)         ; c7

    ; S0 & S1 (cols 0..15): Row 0 then Row 1
    S_ISETP_U32_R       CMP_GT, P1, R1, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R2, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R3, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R4, 158, CTRL_YLD(13)
    S_MOV_R             R16, R0, CTRL_ALU(1), PRED_P1
    S_MOV_R             R17, R0, CTRL_ALU(1), PRED_P2
    S_MOV_R             R20, R0, CTRL_ALU(1), PRED_P3
    S_MOV_R             R21, R0, CTRL_ALU(1), PRED_P4

    S_ISETP_U32_R       CMP_GT, P1, R1, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R2, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R3, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R4, R11, CTRL_YLD(13)
    S_MOV_R             R18, R0, CTRL_ALU(1), PRED_P1
    S_MOV_R             R19, R0, CTRL_ALU(1), PRED_P2
    S_MOV_R             R22, R0, CTRL_ALU(1), PRED_P3
    S_MOV_R             R23, R0, CTRL_ALU(1), PRED_P4

    ; S2 & S3 (cols 16..31): Row 0 then Row 1
    S_ISETP_U32_R       CMP_GT, P1, R5, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R6, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R7, 158, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R8, 158, CTRL_YLD(13)
    S_MOV_R             R24, R0, CTRL_ALU(1), PRED_P1
    S_MOV_R             R25, R0, CTRL_ALU(1), PRED_P2
    S_MOV_R             R28, R0, CTRL_ALU(1), PRED_P3
    S_MOV_R             R29, R0, CTRL_ALU(1), PRED_P4

    S_ISETP_U32_R       CMP_GT, P1, R5, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P2, R6, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P3, R7, R11, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GT, P4, R8, R11, CTRL_YLD(13)
    S_MOV_R             R26, R0, CTRL_ALU(1), PRED_P1
    S_MOV_R             R27, R0, CTRL_ALU(1), PRED_P2
    S_MOV_R             R30, R0, CTRL_ALU(1), PRED_P3
    S_MOV_R             R31, R0, CTRL_ALU(6), PRED_P4

.hmma4w_softmax:
    ; --- 3. Online Softmax (Bc=32, uses bars 1..4 ONLY, bar 0 untouched!) ---
    S_FMAX_R            R0, R16, R17, CTRL_ALU(1)           ; row0 pair 0
    S_FMAX_R            R1, R20, R21, CTRL_ALU(1)           ; row0 pair 1
    S_FMAX_R            R2, R24, R25, CTRL_ALU(1)           ; row0 pair 2
    S_FMAX_R            R3, R28, R29, CTRL_ALU(1)           ; row0 pair 3
    S_FMAX_R            R4, R18, R19, CTRL_ALU(1)           ; row1 pair 0
    S_FMAX_R            R5, R22, R23, CTRL_ALU(1)           ; row1 pair 1
    S_FMAX_R            R6, R26, R27, CTRL_ALU(1)           ; row1 pair 2
    S_FMAX_R            R7, R30, R31, CTRL_ALU(1)           ; row1 pair 3
    S_MOV_I             R14, F32_LOG2E, CTRL_ALU(1)         ; log2(e)
    S_FMAX_R            R0, R0, R1, CTRL_ALU(1)
    S_FMAX_R            R2, R2, R3, CTRL_ALU(1)
    S_FMAX_R            R4, R4, R5, CTRL_ALU(1)
    S_FMAX_R            R6, R6, R7, CTRL_ALU(4)
    S_FMAX_R            R0, R0, R2, CTRL_ALU(1)             ; row0 local max
    S_FMAX_R            R4, R4, R6, CTRL_ALU(4)             ; row1 local max

    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(2, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(2, 1)
    S_FMAX_R            R4, R4, R5, CTRL_WAIT(4, 4)
    S_SHFL_BFLY         R1, R0, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R5, R4, 1, CTRL_WR(2, 2)
    S_FMAX_R            R0, R0, R1, CTRL_WAIT(2, 1)         ; row0 tile max
    S_FMAX_R            R4, R4, R5, CTRL_WAIT(4, 4)         ; row1 tile max

    ; new_m0 (R10) = max(m0, row0_max), new_m1 (R11) = max(m1, row1_max)
    S_FMAX_R            R10, 144, R0, CTRL_ALU(1)
    S_FMAX_R            R11, 145, R4, CTRL_ALU(4)
    S_FSUB_R            R12, 144, R10, CTRL_ALU(1)
    S_FSUB_R            R13, 145, R11, CTRL_ALU(4)
    S_FMUL_R            R12, R12, R14, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R14, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R12, R12, CTRL_WR(1, 1)   ; alpha0 -> R12 (bar 1)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 1)   ; alpha1 -> R13 (bar 2)
    S_MOV_R             144, R10, CTRL_ALU(1)               ; m0 = new_m0
    S_MOV_R             145, R11, CTRL_ALU(1)               ; m1 = new_m1

    ; Prepare all 16 (s_j - new_m) * LOG2E while alpha0/alpha1 complete in MUFU!
    S_FSUB_R            R16, R16, R10, CTRL_ALU(1)
    S_FSUB_R            R17, R17, R10, CTRL_ALU(1)
    S_FSUB_R            R18, R18, R11, CTRL_ALU(1)
    S_FSUB_R            R19, R19, R11, CTRL_ALU(1)
    S_FSUB_R            R20, R20, R10, CTRL_ALU(1)
    S_FSUB_R            R21, R21, R10, CTRL_ALU(1)
    S_FSUB_R            R22, R22, R11, CTRL_ALU(1)
    S_FSUB_R            R23, R23, R11, CTRL_ALU(1)
    S_FSUB_R            R24, R24, R10, CTRL_ALU(1)
    S_FSUB_R            R25, R25, R10, CTRL_ALU(1)
    S_FSUB_R            R26, R26, R11, CTRL_ALU(1)
    S_FSUB_R            R27, R27, R11, CTRL_ALU(1)
    S_FSUB_R            R28, R28, R10, CTRL_ALU(1)
    S_FSUB_R            R29, R29, R10, CTRL_ALU(1)
    S_FSUB_R            R30, R30, R11, CTRL_ALU(1)
    S_FSUB_R            R31, R31, R11, CTRL_ALU(1)

    S_FMUL_R            R16, R16, R14, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R14, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R14, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R14, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R14, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R14, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R14, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R14, CTRL_ALU(1)
    S_FMUL_R            R24, R24, R14, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R14, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R14, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R14, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R14, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R14, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R14, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R14, CTRL_ALU(4)

    ; Interleave ALL 16 MUFU.EX2 (p_0..p_15) inside the 64 FMUL O-rescales!
    ; j=0 drains alpha0/alpha1 (bar 1+2 = mask 6); j>=4 drains own rotating bar (20c later).
    %assign _j 0
    %rep 16
        %assign _bar (1 + (_j & 3))
        %if _j == 0
            %assign _wt 6
        %elif _j >= 4
            %assign _wt (1 << _bar)
        %else
            %assign _wt 0
        %endif
        S_MUFU          MUFU_EX2, (16 + _j), (16 + _j), CTRL_WR_WAIT(_bar, _wt, 1)
        S_FMUL_R        (64 + 4*_j + 0), (64 + 4*_j + 0), R12, CTRL_ALU(1)
        S_FMUL_R        (64 + 4*_j + 1), (64 + 4*_j + 1), R12, CTRL_ALU(1)
        S_FMUL_R        (64 + 4*_j + 2), (64 + 4*_j + 2), R13, CTRL_ALU(1)
        S_FMUL_R        (64 + 4*_j + 3), (64 + 4*_j + 3), R13, CTRL_ALU(1)
        %assign _j _j+1
    %endrep

    ; Row sums l0 = l0*alpha0 + sum(p_row0), l1 = l1*alpha1 + sum(p_row1) (wait bars 1..4 = mask 30)
    S_FADD_R            R0, R16, R17, CTRL_WAIT(30, 1)
    S_FADD_R            R1, R20, R21, CTRL_ALU(1)
    S_FADD_R            R2, R24, R25, CTRL_ALU(1)
    S_FADD_R            R3, R28, R29, CTRL_ALU(1)
    S_FADD_R            R4, R18, R19, CTRL_ALU(1)
    S_FADD_R            R5, R22, R23, CTRL_ALU(1)
    S_FADD_R            R6, R26, R27, CTRL_ALU(1)
    S_FADD_R            R7, R30, R31, CTRL_ALU(1)
    S_FADD_R            R0, R0, R1, CTRL_ALU(1)
    S_FADD_R            R2, R2, R3, CTRL_ALU(1)
    S_FADD_R            R4, R4, R5, CTRL_ALU(1)
    S_FADD_R            R6, R6, R7, CTRL_ALU(4)
    S_FADD_R            R0, R0, R2, CTRL_ALU(1)
    S_FADD_R            R4, R4, R6, CTRL_ALU(4)

    S_SHFL_BFLY         R1, R0, 2, CTRL_WR(1, 1)
    S_SHFL_BFLY         R5, R4, 2, CTRL_WR(2, 2)
    S_FADD_R            R0, R0, R1, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 4)
    S_SHFL_BFLY         R1, R0, 1, CTRL_WR(1, 1)
    S_SHFL_BFLY         R5, R4, 1, CTRL_WR(2, 2)
    S_FADD_R            R0, R0, R1, CTRL_WAIT(2, 1)
    S_FADD_R            R4, R4, R5, CTRL_WAIT(4, 4)
    S_FFMA_R            146, 146, R12, R0, CTRL_ALU(1)      ; l0 = l0*alpha0 + sum0
    S_FFMA_R            147, 147, R13, R4, CTRL_ALU(1)      ; l1 = l1*alpha1 + sum1

    ; Pack P[16, 32] directly into HMMA A-fragments P_lo (R16..R19) & P_hi (R20..R23)!
    S_F32_TO_F16_PACK   R16, R17, R16, CTRL_ALU(1)          ; P_lo a0
    S_F32_TO_F16_PACK   R17, R19, R18, CTRL_ALU(1)          ; P_lo a1
    S_F32_TO_F16_PACK   R18, R21, R20, CTRL_ALU(1)          ; P_lo a2
    S_F32_TO_F16_PACK   R19, R23, R22, CTRL_ALU(1)          ; P_lo a3
    S_F32_TO_F16_PACK   R20, R25, R24, CTRL_ALU(1)          ; P_hi a0
    S_F32_TO_F16_PACK   R21, R27, R26, CTRL_ALU(1)          ; P_hi a1
    S_F32_TO_F16_PACK   R22, R29, R28, CTRL_ALU(1)          ; P_hi a2
    S_F32_TO_F16_PACK   R23, R31, R30, CTRL_ALU(4)          ; P_hi a3

    ; --- 4. Commit V[t] -> smem_V (0x2000..0x3FFF), advance t_base += 32, issue K[t+1] ---
    HMMA4W_COMMIT_KV    150, 0x2000, vt

    S_IADD3_I           155, 155, 32, RZ, CTRL_ALU(6)       ; t_base += 32
    S_IADD3_R           R0, 155, 159, RZ, CTRL_ALU(1)       ; t_next + row16
    S_IADD3_I           R2, 155, 31, RZ, CTRL_ALU(5)        ; t_next + 31 (1+5=6c before P5/P0)
    S_IADD3_I           R1, R0, 16, RZ, CTRL_ALU(3)         ; t_next + row16 + 16 (3+1+1+1=6c before P6)
    S_ISETP_U32_R       CMP_LE, P1, 155, 156, CTRL_ALU(1)   ; P1 = more tiles?
    S_ISETP_U32_R       CMP_LE, P0, R2, 156, CTRL_ALU(1)    ; P0 = CTA-uniform full interior tile?
    S_ISETP_U32_R       CMP_LE, P5, R0, 156, CTRL_ALU(1)    ; P5 = lo valid
    S_ISETP_U32_R       CMP_LE, P6, R1, 156, CTRL_YLD(13)   ; P6 = hi valid
    HMMA4W_ISSUE_KV     148                                 ; K[t+1] overlaps O += P @ V[t]!

    ; --- 5. O += P @ V[t] ([16,32] @ [32,128] -> R64..R127): 16x LDSM.MT88.4 + 32x HMMA! ---
    ; Precompute all 4 XOR-swizzled V bases once (never mutated -> 0 rd_bar needed!)
    S_LOP3_I            R24, 154, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R25, 154, 0x40, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R26, 154, 0x60, LOP3_XOR, CTRL_ALU(6)

    ; Prime first 2 V_lo fragments (R0..R3 on bar 1, R4..R7 on bar 2)
    S_LDSM_16_MT88_4    R0, 154, 0x0000, CTRL_WR(1, 1)      ; V_lo[0]
    S_LDSM_16_MT88_4    R4, R24, 0x0000, CTRL_WR(2, 1)      ; V_lo[1]

    ; Unroll all 16 steps (0..7 = V_lo with P_lo=R16, 8..15 = V_hi with P_hi=R20) seamlessly!
    ; stall=4 per HMMA keeps 4-way rotating V buffers hazard-free (even under --strict-mem)
    ; and gives a 72-cycle gap between Pass 0 and Pass 1 updates of each O tile (0 advisories).
    %assign _s 0
    %rep 16
        %assign _ps (_s + 2)                                ; prefetch step s+2
        %if _ps < 16
            %assign _pb ((_ps & 3) * 4)                     ; dst reg: R0, R4, R8, R12
            %assign _pbar (1 + (_ps & 3))                   ; wr_bar: 1, 2, 3, 4
            %assign _pcol (_ps & 7)
            %assign _poff (((_ps >= 8) * 0x1000) + ((_pcol >= 4) * 0x80))
            %if (_pcol & 3) == 0
                S_LDSM_16_MT88_4 _pb, 154, _poff, CTRL_WR(_pbar, 1)
            %elif (_pcol & 3) == 1
                S_LDSM_16_MT88_4 _pb, R24, _poff, CTRL_WR(_pbar, 1)
            %elif (_pcol & 3) == 2
                S_LDSM_16_MT88_4 _pb, R25, _poff, CTRL_WR(_pbar, 1)
            %else
                S_LDSM_16_MT88_4 _pb, R26, _poff, CTRL_WR(_pbar, 1)
            %endif
        %endif
        %assign _cb ((_s & 3) * 4)
        %assign _cwt (1 << (1 + (_s & 3)))
        %assign _pa (16 + ((_s >= 8) * 4))                  ; P_lo=R16, P_hi=R20
        %assign _oc (64 + ((_s & 7) * 8))                   ; O tile pair in R64..R127
        S_HMMA_16816_F32 (_oc + 0), _pa, (_cb + 0), (_oc + 0), CTRL_WAIT(_cwt, 4)
        S_HMMA_16816_F32 (_oc + 4), _pa, (_cb + 2), (_oc + 4), CTRL_ALU(4)
        %assign _s _s+1
    %endrep

    ; Exit loop cleanly when no more KV tiles (P1 is CTA-uniform!)
    S_BRA               .hmma4w_epilogue, PRED_NP1, CTRL_ALU(5)

    ; Commit K[t+1] -> smem_K, BAR.SYNC, issue V[t+1] (P0, P5 & P6 already match t_base!)
    HMMA4W_COMMIT_KV    148, 0x0000, knext
    HMMA4W_ISSUE_KV     150
    S_BRA               .hmma4w_kv_lp, PRED_PT, CTRL_ALU(5)

    ; ========================================================================
    ; EPILOGUE: Normalize O (R64..R127) + Fused Q8_0 or Packed-FP16 Store
    ; ========================================================================
.hmma4w_epilogue:
    S_NOP               CTRL_YLD(12)                        ; ensure R124..R127 ready (>24c)
    S_BAR_SYNC          CTRL_WAIT(1, 6)                     ; drain bar 0 & free smem_out

    ; Normalize O by inv_l0 = 1/l0 (146), inv_l1 = 1/l1 (147)
    S_MUFU              MUFU_RCP, 146, 146, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, 147, 147, CTRL_WR(1, 4)
    S_FMUL_R            R64, R64, 146, CTRL_WAIT(3, 1)
    S_FMUL_R            R65, R65, 146, CTRL_ALU(1)
    S_FMUL_R            R66, R66, 147, CTRL_ALU(1)
    S_FMUL_R            R67, R67, 147, CTRL_ALU(1)
    %assign _ni 68
    %rep 15
        S_FMUL_R        (_ni + 0), (_ni + 0), 146, CTRL_ALU(1)
        S_FMUL_R        (_ni + 1), (_ni + 1), 146, CTRL_ALU(1)
        S_FMUL_R        (_ni + 2), (_ni + 2), 147, CTRL_ALU(1)
        S_FMUL_R        (_ni + 3), (_ni + 3), 147, CTRL_ALU(1)
        %assign _ni _ni+4
    %endrep

    ; Re-read tid, ctaid_x, ctaid_y, lane & batch_B for epilogue indexing
    S_S2R               R12, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R13, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R14, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R               R15, SR_LANEID, CTRL_WR(3, 1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)
    S_MOV_C0            R17, 0x18c, CTRL_ALU(6)
    S_LDG_E             R18, R16, 16, CTRL_WR(4, 2)         ; batch_B

    ; Recompute w (R19), q_h (R20), b_warp (R21), g (R22), t (R23) from h_per_cta (c0[0x1a8])
    S_SHF_R_U32_I       R19, R12, 5, CTRL_WAIT(15, 1)       ; w = 0..3
    S_MOV_C0            R24, 0x1a8, CTRL_ALU(6)             ; h_per_cta
    S_ISETP_U32_I       CMP_EQ, P1, R24, 4, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R24, 2, CTRL_YLD(13)

    S_SHF_R_U32_I       R25, R19, 1, CTRL_ALU(6)            ; w >> 1
    S_SEL_R             R20, R25, RZ, P2, CTRL_ALU(6)
    S_SEL_R             R20, R19, R20, P1, CTRL_ALU(6)      ; w_head_off
    S_IMAD_R            R20, R13, R24, R20, CTRL_ALU(1)     ; q_h

    S_LOP3_I            R25, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R25, R25, 4, CTRL_ALU(1)            ; (w&1)*16
    S_SHL_I             R26, R19, 4, CTRL_ALU(6)            ; w*16
    S_SEL_R             R21, R25, R26, P2, CTRL_ALU(6)
    S_SEL_R             R21, RZ, R21, P1, CTRL_ALU(6)       ; w_row_off

    S_MOV_I             R25, 32, CTRL_ALU(1)
    S_MOV_I             R26, 64, CTRL_ALU(1)
    S_MOV_I             R27, 16, CTRL_ALU(6)
    S_SEL_R             R25, R25, R26, P2, CTRL_ALU(6)
    S_SEL_R             R25, R27, R25, P1, CTRL_ALU(6)      ; b_cta_step
    S_IMAD_R            R21, R14, R25, R21, CTRL_ALU(1)     ; b_warp
    S_SHF_R_U32_I       R22, R15, 2, CTRL_ALU(1)            ; g = lane >> 2 (0..7)
    S_LOP3_I            R23, R15, 3, LOP3_AND, CTRL_ALU(6)  ; t = lane & 3 (0..3)

%if OUT_HALF
    ; Packed FP16 output in HMMA B-operand layout
    S_IADD3_R           R30, R21, R22, RZ, CTRL_WAIT(16, 6)
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R32, 0x194, CTRL_ALU(1)
    S_SHL_I             R24, R23, 1, CTRL_ALU(6)
    S_IMAD_I            R24, R20, 128, R24, CTRL_ALU(6)
    HMMA_B_ADDRESS      R6, R4, R30, R24, R32, R34
    %assign _tile 0
    %rep 2
        %assign _j 0
        %rep 8
            S_F32_TO_F16_PACK (R40+_j), (R65+_tile*32+_j*4), (R64+_tile*32+_j*4), CTRL_WAIT(32, 1)
            S_F32_TO_F16_PACK (R48+_j), (R67+_tile*32+_j*4), (R66+_tile*32+_j*4), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_STG_E     R6, (_tile*2048+(_j>>1)*512+(_j&1)*4),   (R40+_j), CTRL_RD(5, 1), PRED_P5
            S_STG_E     R6, (_tile*2048+(_j>>1)*512+(_j&1)*4+8), (R48+_j), CTRL_RD(5, 1+(_j==7)), PRED_P6
            %assign _j _j+1
        %endrep
        %assign _tile _tile+1
    %endrep
    S_NOP               CTRL_WAIT(32, 1)
%else
    ; smem_out_row0 (R24) = w*2048 + g*128 + t*2; smem_out_row1 (R25) = R24 + 1024 (8 KB total!)
    S_SHL_I             R24, R19, 11, CTRL_ALU(6)           ; w * 2048
    S_IMAD_I            R24, R22, 128, R24, CTRL_ALU(6)     ; + g * 128
    S_IMAD_I            R24, R23, 2, R24, CTRL_ALU(6)       ; + t * 2
    S_IADD3_I           R25, R24, 1024, RZ, CTRL_ALU(4)     ; + 8 * 128

    ; PX_SC base ptrs: R26:R27 for b_row0, R28:R29 for b_row1; P5=(t==0 && b0<B), P6=(t==0 && b1<B)
    S_IADD3_R           R30, R21, R22, RZ, CTRL_WAIT(16, 6) ; b_row0 = b_warp + g
    S_IADD3_I           R31, R30, 8, RZ, CTRL_ALU(6)        ; b_row1 = b_warp + g + 8
    S_ISETP_U32_I       CMP_EQ, P1, R23, 0, CTRL_ALU(1)     ; P1 = (t == 0)
    S_ISETP_U32_I       CMP_NE, P5, RZ, 0, CTRL_ALU(1)      ; P5 = false
    S_ISETP_U32_I       CMP_NE, P6, RZ, 0, CTRL_YLD(13)     ; P6 = false
    S_ISETP_U32_R       CMP_LT, P5, R30, R18, CTRL_ALU(1), PRED_P1
    S_ISETP_U32_R       CMP_LT, P6, R31, R18, CTRL_YLD(13), PRED_P1

    S_MOV_C0            R26, 0x168, CTRL_ALU(1)             ; px_sc_va
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R32, 0x194, CTRL_ALU(6)             ; q_dim
    S_SHF_R_U32_I       R33, R32, 5, CTRL_ALU(6)            ; n_q_blks = q_dim >> 5
    S_IMAD_R            R34, R30, R33, RZ, CTRL_ALU(6)      ; b_row0 * n_q_blks
    S_IMAD_I            R34, R20, 4, R34, CTRL_ALU(6)       ; + q_h * 4
    S_IMAD_WIDE_U32_I   R26, R34, 4, R26, CTRL_ALU(6)       ; &PX_SC[b_row0, q_h*4]
    S_SHL_I             R35, R33, 5, CTRL_ALU(1)            ; 8 * n_q_blks * 4 bytes
    S_MOV_R             R28, R26, CTRL_ALU(1)
    S_MOV_R             R29, R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R35, 1, R28, CTRL_ALU(6)       ; &PX_SC[b_row1, q_h*4]

    ; Quantize all 4 Q8_0 blocks for Row 0 and Row 1 into smem_out[0..3][0..15][128B]!
    HMMA_QUANT_BLK      64,  R24, 0, R26, PRED_P5
    HMMA_QUANT_BLK      80,  R24, 1, R26, PRED_P5
    HMMA_QUANT_BLK      96,  R24, 2, R26, PRED_P5
    HMMA_QUANT_BLK      112, R24, 3, R26, PRED_P5

    HMMA_QUANT_BLK      66,  R25, 0, R28, PRED_P6
    HMMA_QUANT_BLK      82,  R25, 1, R28, PRED_P6
    HMMA_QUANT_BLK      98,  R25, 2, R28, PRED_P6
    HMMA_QUANT_BLK      114, R25, 3, R28, PRED_P6

    S_BAR_SYNC          CTRL_WAIT(32, 6)                    ; publish smem_out (8 KB int8)

    ; Coalesced 128-bit STG.E.128 blast -> PX_Q8[b, q_h*128 + vec*16]
    S_SHF_R_U32_I       R0, R15, 3, CTRL_ALU(1)             ; sub_tok = lane >> 3 (0..3)
    S_LOP3_I            R1, R15, 7, LOP3_AND, CTRL_ALU(6)   ; vec = lane & 7 (0..7)
    S_SHL_I             R2, R19, 11, CTRL_ALU(6)            ; w * 2048
    S_IMAD_I            R2, R0, 128, R2, CTRL_ALU(6)
    S_IMAD_I            R2, R1, 16, R2, CTRL_ALU(1)         ; s_rd

    S_MOV_C0            R4, 0x160, CTRL_ALU(1)              ; px_q8_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_IADD3_R           R3, R21, R0, RZ, CTRL_ALU(6)        ; b_cur = b_warp + sub_tok
    S_IMAD_R            R6, R3, R32, RZ, CTRL_ALU(6)        ; b_cur * q_dim
    S_IMAD_I            R6, R20, 128, R6, CTRL_ALU(6)       ; + q_h * 128
    S_IMAD_I            R6, R1, 16, R6, CTRL_ALU(6)         ; + vec * 16
    S_IMAD_WIDE_U32_I   R4, R6, 1, R4, CTRL_ALU(1)
    S_SHL_I             R7, R32, 2, CTRL_ALU(1)             ; 4 * q_dim bytes stride
    S_MOV_I             R8, 0, CTRL_ALU(6)                  ; iter = 0..3

.hmma4w_ep_st_lp:
    S_ISETP_U32_R       CMP_LT, P0, R3, R18, CTRL_YLD(13)   ; P0 = (b_cur < B)
    S_LDS_128           R40, R2, 0, CTRL_WR(0, 4), PRED_P0
    S_STG_E_128         R4, 0, R40, CTRL_RD_WAIT(1, 1, 2), PRED_P0
    S_IMAD_WIDE_U32_I   R4, R7, 1, R4, CTRL_WAIT(2, 1)
    S_IADD3_I           R2, R2, 512, RZ, CTRL_ALU(1)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R8, R8, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R8, 4, CTRL_YLD(13)
    S_BRA               .hmma4w_ep_st_lp, PRED_P1, CTRL_ALU(5)
%endif

    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
    S_PAD_256
%assign CACHE_HALF 1
%endrep
%assign OUT_HALF 1
%endrep
