; Direct GGML importance-quantized expert GEMV, four warps per CTA.
; One warp per row, one packed 256-element block per iteration. Each lane
; expands eight consecutive weights in registers. R4 = W, R6 = X + lane*32,
; R38 = fixed tables (tests/iq_tables.py), R20 = running FP32 dot product.
; No unaligned dword loads: all but IQ1_M have a two-byte scale prefix.
%ifdef GSQ_MMQ
; CUDA roundf for finite Q8 coordinates in [-127,127]. Adding 0.5f would
; incorrectly round the float immediately below 0.5. Use its predecessor,
; with the sign of the coordinate, then F2I.TRUNC.NTZ (rounding field 3).
; Arguments: first register, scratch vector, constant register, count (1..4).
%macro GSQ_ROUNDF 4
    S_MOV_I %3,0x3effffff,ALU
    %assign ri 0
    %rep %4
        S_LOP3_3I (%2+ri),(%1+ri),0x80000000,%3,LOP3_AB_OR_C,ALU
        S_FADD_R (%1+ri),(%1+ri),(%2+ri),ALU
        %assign ri ri+1
    %endrep
    %assign ri 0
    %rep %4
        S_F2I_S32_RN (%1+ri),(%1+ri),(CTRL_WR(ri,2) | 0xc000)
        %assign ri ri+1
    %endrep
    S_NOP CTRL_WAIT((1<<%4)-1,1)
%endmacro

; CUDA -use_fast_math: MMQ stores rcp(127*rcp(amax)), MMVQ instead
; quantizes via rcp(amax/127) and rounds d only *after* computing q.
; P1 selects MMVQ. Keep a zero group zero, even though rcp(0) is infinite.
%macro GSQ_FACTORS 4
    S_FSETP_R CMP_GT,P0,%1,RZ,CTRL_YLD(13)
    XU MUFU_RCP,%2,%1
    S_FMUL_I %3,%1,0x3c010204,ALU
    S_FMUL_I %2,%2,0x42fe0000,ALU
    XU MUFU_RCP,%4,%2
    XU MUFU_RCP,%1,%3
    S_FSEL_R %3,%3,%4,P1,ALU
    S_FSEL_R %2,%1,%2,P1,ALU
    S_FSEL_R %2,%2,RZ,P0,ALU
%endmacro

; Q8_1-style input for indexed and direct FP32 dot products. Each
; warp owns one group of 32. Keep the original float view for the router.
KERNEL k_gsq_qact
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_IMAD_I R2,R1,256,R0,ALU
    ADDR R4,R4,R2,4
    ADDR R6,R6,R2,4
    LOAD R8,R4,0
    S_FMAX_ABS_R R9,RZ,R8,ALU
    REDUCE R9,R10,S_FMAX_R
    ARG32 R11,2
    S_ISETP_U32_I CMP_EQ,P1,R11,1,CTRL_YLD(13)
    GSQ_FACTORS R9,R10,R13,R14
    S_FMUL_R R8,R8,R10,ALU
    GSQ_ROUNDF R8,R11,R12,1
    TOFLOAT R8,R8
    S_F32_TO_F16_PACK R12,RZ,R13,ALU
    S_F16_TO_F32_H0 R13,R12,ALU,PRED_P1
    S_FMUL_R R8,R8,R13,ALU
    PUT R6,0,R8
    FINISH

; BF16 projection inputs, rounded to nearest with ties to even.
KERNEL k_gsq_bf16
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_IMAD_I R2,R1,256,R0,ALU
    ADDR R4,R4,R2,4
    ADDR R6,R6,R2,4
    LOAD R8,R4,0
    S_SHF_R_U32_I R9,R8,16,ALU
    S_LOP3_I R9,R9,1,LOP3_AND,ALU
    S_IADD3_I R8,R8,32767,R9,ALU
    S_LOP3_I R8,R8,0xffff0000,LOP3_AND,ALU
    PUT R6,0,R8
    FINISH

; Native HMMA.16816.F32.BF16 (type bit 18), with the same register
; alignment and scoreboard rules as S_HMMA_16816_F32.
%macro GSQ_BF_MMA 4
    S_HMMA_16816_F32 %1,%2,%3,%4,(CTRL_ALU(10) | 0x40000)
%endmacro
%macro GSQ_TF_MMA 4
    dq (0x723c | ((%1) << 16) | ((%2) << 24) | ((%3) << 32))
    dq (0x81000 | (%1) | (%4))
%endmacro

; K=2048, B=16. Eight warps split K in groups of 32 words.
; Each warp computes a 16x16 tile; warp zero folds them in rank order.
; W is raw BF16 or F32. Only the former uses the rounded X view.
%macro GSQ_MMF 2
KERNEL %1
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    S_SHF_R_U32_I R2,R0,5,CTRL_ALU(1)
    S_SHF_R_U32_I R3,R0,2,CTRL_ALU(1)
    S_LOP3_I R11,R0,3,LOP3_AND,CTRL_ALU(4)
    S_LOP3_I R3,R3,7,LOP3_AND,CTRL_ALU(1)
    S_IMAD_I R12,R2,32,R11,CTRL_ALU(4)
    S_IMAD_I R1,R1,16,R3,CTRL_ALU(1)
    S_SHL_I R11,R11,1,CTRL_ALU(4)
    ADDR R4,R4,R1,2048*%2
    ADDR R4,R4,R12,4
    ADDR R6,R6,R3,8192
    ADDR R6,R6,R12,16/%2
    S_IMAD_R R12,R11,R10,R1,ALU
    ADDR R8,R8,R12,4
    S_SHL_I R16,R0,4,CTRL_ALU(1)
    S_MOV_I R17,2*%2,CTRL_ALU(1)
    S_MOV_I R18,1,CTRL_ALU(1)
    S_ISETP_U32_I CMP_NE,P5,R2,0,CTRL_YLD(13)
    %assign i 0
    %rep 8
        S_MOV_I (R80+i),0,CTRL_ALU(1)
        %assign i i+1
    %endrep
%%k32:
    %assign i 0
    %rep 4
        %assign u (R32+12*i)
        S_LDG_E u,R4,32*i,CTRL_WR(i,1)
        S_LDG_E (u+1),R4,16384*%2+32*i,CTRL_WR(i,1)
        S_LDG_E (u+2),R4,16+32*i,CTRL_WR(i,1)
        S_LDG_E (u+3),R4,16384*%2+16+32*i,CTRL_WR(i,1)
%if %2 = 4
        S_LDG_E (u+4),R6,32*i,CTRL_WR(i,1)
        S_LDG_E (u+5),R6,16+32*i,CTRL_WR(i,1)
        S_LDG_E (u+6),R6,65536+32*i,CTRL_WR(i,1)
        S_LDG_E (u+7),R6,65552+32*i,CTRL_WR(i,2)
%else
        S_LDG_E_64 (u+4),R6,64*i,CTRL_WR(i,1)
        S_LDG_E_64 (u+6),R6,32+64*i,CTRL_WR(i,1)
        S_LDG_E_64 (u+8),R6,65536+64*i,CTRL_WR(i,1)
        S_LDG_E_64 (u+10),R6,65568+64*i,CTRL_WR(i,2)
%endif
        %assign i i+1
    %endrep
    S_IADD3_I R17,R17,-1,RZ,CTRL_ALU(4)
    S_ISETP_U32_I CMP_NE,P0,R17,0,CTRL_YLD(13)
    %assign i 0
    %rep 4
        %assign u (R32+12*i)
%if %2 = 4
        ; F32 router in the batched reference is an HMMA.1688.TF32
        ; product, not a scalar FP32 dot or a conversion to FP16.
        GSQ_TF_MMA R80,u,(u+4),CTRL_WAIT(1<<i,10)
        GSQ_TF_MMA R84,u,(u+6),CTRL_ALU(10)
%else
        S_PRMT_I R20,(u+4),0x7632,(u+5),CTRL_WAIT(1<<i,1)
        S_PRMT_I R21,(u+6),0x7632,(u+7),CTRL_ALU(1)
        S_PRMT_I R22,(u+8),0x7632,(u+9),CTRL_ALU(1)
        S_PRMT_I R23,(u+10),0x7632,(u+11),CTRL_ALU(4)
        GSQ_BF_MMA R80,u,R20,R80
        GSQ_BF_MMA R84,u,R22,R84
%endif
        S_NOP CTRL_ALU(6)
        %assign i i+1
    %endrep
    ADDR R4,R4,R18,1024
    ADDR R6,R6,R18,4096/%2
    S_BRA %%k32,PRED_P0
    S_STS_128 R16,0,R80,CTRL_RD(0,1)
    S_STS_128 R16,4096,R84,CTRL_RD(0,2)
    S_BAR_SYNC CTRL_WAIT(1,6)
    S_EXIT PRED_P5,ALU
    ; Seven 8-float partials occupy R24..R79; R80..R87 still hold warp 0.
    %assign i 1
    %rep 7
        S_LDS_128 (R16+8*i),R16,i*512,CTRL_WR(i/2,1)
        S_LDS_128 (R20+8*i),R16,i*512+4096,CTRL_WR(i/2,2)
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(15,1)
    %assign i 1
    %rep 7
        %assign j 0
        %rep 8
            S_FADD_R (R80+j),(R80+j),(R16+8*i+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign i i+1
    %endrep
    ADDR R12,R8,R10,4
    ADDR R14,R8,R10,32
    ADDR R16,R12,R10,32
    %assign i 0
    %rep 4
        %assign u (R10+2*i)
        %if i = 0
            %assign u R8
        %endif
        S_STG_E u,0,(R80+(i&1)+4*(i/2)),CTRL_RD(0,1)
        S_STG_E u,32,(R82+(i&1)+4*(i/2)),CTRL_RD(0,2)
        %assign i i+1
    %endrep
    S_NOP READY
    FINISH
%endmacro
GSQ_MMF k_gsq_bf16_tile,2
GSQ_MMF k_gsq_tf32_tile,4

; One warp packs 256 contiguous values. Four adjacent lanes share the
; Q8 scale, replicated so an indexed warp needs one LDG.128 per lane.
%macro GSQ_PACK8 2
KERNEL %1
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_IMAD_I R2,R1,32,R0,ALU
    ADDR R4,R4,R2,32
%if %2
    ADDR R6,R6,R2,8
    PTR R24,2
    S_SHF_R_U32_I R26,R2,2,ALU
    ADDR R24,R24,R26,4
    S_LOP3_I R26,R0,3,LOP3_AND,ALU
    S_ISETP_U32_I CMP_EQ,P1,R26,0,CTRL_YLD(13)
%else
    ADDR R6,R6,R2,16
%endif
    S_LDG_E_128 R8,R4,0,CTRL_WR(0,1)
    S_LDG_E_128 R12,R4,16,CTRL_WR(0,2)
    S_NOP CTRL_WAIT(1,1)
    %assign h 0
    %rep 8
        S_FMAX_ABS_R (R16+h),RZ,(R8+h),CTRL_ALU(1)
        %assign h h+1
    %endrep
    %assign n 4
    %rep 3
        %assign h 0
        %rep n
            S_FMAX_R (R16+h),(R16+h),(R16+n+h),CTRL_ALU(4)
            %assign h h+1
        %endrep
        %assign n n/2
    %endrep
    S_SHFL_BFLY R17,R16,2,WRITE0
    S_FMAX_R R16,R16,R17,READY
    S_SHFL_BFLY R17,R16,1,WRITE0
    S_FMAX_R R16,R16,R17,READY
%if %2
    XU MUFU_RCP,R17,R16
    S_FSETP_R CMP_GT,P0,R16,RZ,CTRL_YLD(13)
    S_FMUL_I R17,R17,0x42fe0000,ALU
    XU MUFU_RCP,R18,R17
    S_FSEL_R R17,R17,RZ,P0,ALU
%else
    ARG32 R19,2
    S_ISETP_U32_I CMP_EQ,P1,R19,1,CTRL_YLD(13)
    GSQ_FACTORS R16,R17,R18,R19
%endif
    %assign h 0
    %rep 8
        S_FMUL_R (R8+h),(R8+h),R17,CTRL_ALU(1)
        %assign h h+1
    %endrep
    GSQ_ROUNDF R8,R20,R19,4
    GSQ_ROUNDF R12,R20,R19,4
    S_PRMT_I R8,R8,0x0040,R9,CTRL_ALU(1)
    S_PRMT_I R10,R10,0x0040,R11,CTRL_ALU(1)
    S_PRMT_I R12,R12,0x0040,R13,CTRL_ALU(1)
    S_PRMT_I R14,R14,0x0040,R15,CTRL_ALU(1)
%if !%2
    S_F32_TO_F16_PACK R19,RZ,R18,CTRL_ALU(4)
%endif
    S_PRMT_I R16,R8,0x5410,R10,CTRL_ALU(1)
    S_PRMT_I R17,R12,0x5410,R14,CTRL_ALU(1)
%if %2 = 2
    ; MMQ DS4 stores half2(d, d * sum(q)). Use the unrounded reciprocal
    ; for both halves; summing the FP32 input or using half(d) is not exact.
    S_MOV_I R20,0x01010101,ALU
    S_IDP4A_S8 R21,R16,R20,RZ,ALU
    S_IDP4A_S8 R21,R17,R20,R21,ALU
    S_SHFL_BFLY R22,R21,2,WRITE0
    S_IADD3_R R21,R21,R22,RZ,READY
    S_SHFL_BFLY R22,R21,1,WRITE0
    S_IADD3_R R21,R21,R22,RZ,READY
    TOFLOAT R21,R21
    S_FMUL_R R21,R21,R18,ALU
    S_F32_TO_F16_PACK R18,R21,R18,ALU
%endif
%if %2
    S_STG_E R24,0,R18,CTRL_RD(0,5),PRED_P1
    S_STG_E_64 R6,0,R16,CTRL_RD(0,2)
%else
    S_F16_TO_F32_H0 R18,R19,ALU,PRED_P1
    S_STG_E_128 R6,0,R16,CTRL_RD(0,2)
%endif
    S_NOP READY
    FINISH
%endmacro
GSQ_PACK8 k_gsq_pack,0
GSQ_PACK8 k_gsq_dense,1
GSQ_PACK8 k_gsq_ds4,2

; One warp owns 16 outputs by 16 tokens. Read the planar Q8 rows in
; IMMA fragment order, with no shared-memory transpose or split-K rounding.
; A fragment: row = lane / 4, row+8, then the same two at k+16.
; B fragment: token = lane / 4, k and k+16. Output scale columns are
; 2*(lane % 4) + {0,1,8,9}. Registers: R0..R97, launch with 104.
%macro GSQ_HC_LD 2
    %assign b (64+8*(%1 & 1))
    S_LDG_E b,R6,(%1*32),CTRL_WR(%2,1)
    S_LDG_E (b+1),R6,(%1*32+8*wpitch),CTRL_WR(%2,1)
    S_LDG_E (b+2),R6,(%1*32+16),CTRL_WR(%2,1)
    S_LDG_E (b+3),R6,(%1*32+16+8*wpitch),CTRL_WR(%2,1)
    S_LDG_E (b+4),R8,(%1*32),CTRL_WR(%2,1)
    S_LDG_E (b+5),R8,(%1*32+16),CTRL_WR(%2,1)
    S_LDG_E (b+6),R8,(%1*32+8*hk),CTRL_WR(%2,1)
    S_LDG_E (b+7),R8,(%1*32+16+8*hk),CTRL_WR(%2,2)
%endmacro

%macro GSQ_HC_TILE 2
    %assign hk %2
    %assign wpitch (hk*34/32)
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    PTR R4,0                       ; output
    PTR R6,1                       ; W
    PTR R8,2                       ; X
    PTR R10,3                      ; X scales
    S_SHF_R_U32_I R2,R0,2,CTRL_ALU(1)
    S_LOP3_I R3,R0,3,LOP3_AND,CTRL_ALU(4)
    S_IMAD_I R12,R1,16,R2,CTRL_ALU(1)
    S_SHL_I R3,R3,1,CTRL_ALU(4)
%if hk = 8192
    ; Four lanes of work in grid Y. Each accumulates two adjacent
    ; 256-element blocks, then advances by 8 blocks (the few-row layout).
    SPECIAL R13,SR_CTAID_Y
    S_ISETP_U32_I CMP_EQ,P5,R1,16,CTRL_YLD(13)
    S_SHL_I R20,R13,1,ALU
    S_MOV_I R19,0,ALU
    ADDR R4,R4,R13,4160*4
    S_BRA %%inject,PRED_P5
    ADDR R4,R4,R12,4
    ADDR R4,R4,R3,256*4
    S_BRA %%mapped,PRED_PT
%%inject:
    ; Only the upper half of A is needed: read rows 248..251 and
    ; 256..259 twice, never extending the four-row view into its neighbour.
    S_LOP3_I R12,R2,3,LOP3_AND,ALU
    ADDR R4,R4,R12,4
    ADDR R4,R4,R3,4*4
    S_IADD3_I R12,R12,248,RZ,ALU
    S_ISETP_U32_I CMP_LT,P6,R0,16,CTRL_YLD(13)
%%mapped:
%elif hk = 2048
    SPECIAL R13,SR_CTAID_Y
    SPECIAL R18,SR_CTAID_Z
    PTR R16,4
    S_ISETP_U32_I CMP_NE,P5,R18,0,CTRL_YLD(13)
    S_MOV_R R6,R16,CTRL_ALU(1),PRED_P5
    S_MOV_R R7,R17,ALU,PRED_P5
    S_SHL_I R20,R13,1,ALU
    S_MOV_I R19,0,ALU
    ADDR R4,R4,R18,131072
    ADDR R4,R4,R13,32768
    ADDR R4,R4,R12,4
    ADDR R4,R4,R3,512*4
%elif hk = 512
    SPECIAL R13,SR_CTAID_Y
    ADDR R4,R4,R13,131072
    ADDR R4,R4,R12,4
    ADDR R4,R4,R3,2048*4
%else
    ADDR R4,R4,R12,4
    ADDR R4,R4,R3,8192*4
%endif
    ADDR R6,R6,R12,wpitch
    ADDR R8,R8,R2,hk
    ADDR R10,R10,R3,hk/8
    ADDR R14,R6,RZ,1
    ADDR R6,R6,R3,2
    ADDR R8,R8,R3,2
%if hk = 512
    ADDR R14,R14,R13,16
    ADDR R10,R10,R13,32
    ADDR R6,R6,R13,256
    ADDR R8,R8,R13,256
%endif
    %assign h 0
    %rep 8
        S_MOV_I (R80+h),0,CTRL_ALU(1)
        %assign h h+1
    %endrep
%if hk = 8192 || hk = 2048
    ADDR R14,R14,R20,16
    ADDR R10,R10,R20,32
    ADDR R6,R6,R20,256
    ADDR R8,R8,R20,256
%%chunk:
%endif
    S_LDG_E_128 R24,R14,hk,CTRL_WR(2,1)
    S_LDG_E_128 R28,R14,hk+8*wpitch,CTRL_WR(2,1)
    %assign h 0
    %rep 4
        S_LDG_E_128 (R32+h*8),R10,((h&1)+8*(h/2))*hk/8,CTRL_WR(2,1)
        S_LDG_E_128 (R36+h*8),R10,((h&1)+8*(h/2))*hk/8+16,CTRL_WR(2,2)
        %assign h h+1
    %endrep
    GSQ_HC_LD 0,0
    GSQ_HC_LD 1,1
    S_NOP CTRL_WAIT(4,1)
    %assign h 0
    %rep 8
        %assign b (64+8*(h & 1))
        %if h & 1
            S_F16_TO_F32_H1 R96,(R24+h/2),CTRL_ALU(1)
            S_F16_TO_F32_H1 R97,(R28+h/2),CTRL_ALU(1)
        %else
            S_F16_TO_F32_H0 R96,(R24+h/2),CTRL_ALU(1)
            S_F16_TO_F32_H0 R97,(R28+h/2),CTRL_ALU(1)
        %endif
        S_IMMA_16832_S8 R88,b,(b+4),RZ,CTRL_WAIT(1<<(h&1),10)
        S_IMMA_16832_S8 R92,b,(b+6),RZ,CTRL_ALU(10)
        %if h < 6
            GSQ_HC_LD (h+2),(h&1)
        %else
            S_NOP CTRL_ALU(6)
        %endif
        %assign j 0
        %rep 8
            S_I2F_S32 (R88+j),(R88+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 8
            S_FMUL_R (R88+j),(R88+j),(R96+((j/2)&1)),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 8
            S_FFMA_R (R80+j),(R88+j),(R32+8*((j&1)+2*(j/4))+h),(R80+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign h h+1
    %endrep
%if hk = 8192
    S_LOP3_I R20,R19,1,LOP3_AND,CTRL_ALU(1)
    S_IADD3_I R19,R19,1,RZ,CTRL_ALU(4)
    S_ISETP_U32_I CMP_LT,P0,R19,8,CTRL_YLD(13)
    S_MOV_I R21,1,ALU
    S_IMAD_I R20,R20,6,R21,ALU
    ADDR R14,R14,R20,16
    ADDR R10,R10,R20,32
    ADDR R6,R6,R20,256
    ADDR R8,R8,R20,256
    S_BRA %%chunk,PRED_P0
    S_BRA %%tail,PRED_P5
    %assign pitch 256
%elif hk = 2048
    S_IADD3_I R19,R19,1,RZ,CTRL_ALU(4)
    S_ISETP_U32_I CMP_LT,P0,R19,2,CTRL_YLD(13)
    S_MOV_I R20,1,ALU
    ADDR R14,R14,R20,16
    ADDR R10,R10,R20,32
    ADDR R6,R6,R20,256
    ADDR R8,R8,R20,256
    S_BRA %%chunk,PRED_P0
    %assign pitch 512
%elif hk = 512
    %assign pitch 2048
%else
    %assign pitch 8192
%endif
    %assign j 0
    %rep 8
        S_STG_E R4,4*(pitch*((j&1)+8*(j/4))+8*((j/2)&1)),(R80+j),CTRL_RD(0,2)
        %assign j j+1
    %endrep
%if hk = 8192
    S_BRA %%done,PRED_PT
%%tail:
    S_STG_E R4,16384,R82,CTRL_RD(0,2),PRED_P6
    S_STG_E R4,16400,R83,CTRL_RD(0,2),PRED_P6
    S_STG_E R4,16512,R86,CTRL_RD(0,2),PRED_P6
    S_STG_E R4,16528,R87,CTRL_RD(0,2),PRED_P6
%%done:
%endif
    S_NOP READY
    FINISH
%endmacro
GSQ_HC_TILE k_gsq_hc_up,256
GSQ_HC_TILE k_gsq_hc_joint,8192
GSQ_HC_TILE k_gsq_shared512,512
GSQ_HC_TILE k_gsq_shared_gu2048,2048

; Shared gate+up: four sequential Split-K partials for both gate and up,
; followed by exact k_swiglu (up * silu(gate)) into sgate[16, 512].
KERNEL k_gsq_shared_gu_swiglu
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_IMAD_I R2,R1,128,R0,ALU
    ADDR R4,R4,R2,4
    ADDR R6,R6,R2,4
    S_LDG_E R8,R4,0,CTRL_WR(0,1)
    S_LDG_E R9,R4,32768,CTRL_WR(0,1)
    S_LDG_E R10,R4,65536,CTRL_WR(0,1)
    S_LDG_E R11,R4,98304,CTRL_WR(0,1)
    S_LDG_E R12,R4,131072,CTRL_WR(1,1)
    S_LDG_E R13,R4,163840,CTRL_WR(1,1)
    S_LDG_E R14,R4,196608,CTRL_WR(1,1)
    S_LDG_E R15,R4,229376,CTRL_WR(1,2)
    S_FADD_R R8,R8,R9,CTRL_WAIT(1,4)
    S_FADD_R R12,R12,R13,CTRL_WAIT(2,4)
    S_FADD_R R8,R8,R10,CTRL_ALU(4)
    S_FADD_R R12,R12,R14,CTRL_ALU(4)
    S_FADD_R R8,R8,R11,CTRL_ALU(4)
    S_FADD_R R12,R12,R15,CTRL_ALU(6)
    SIGMOID R8,R16
    S_FMUL_R R16,R8,R16,ALU
    S_FMUL_R R12,R12,R16,ALU
    PUT R6,0,R12
    FINISH

; Shared down: two independent 256-wide partials, sigmoid scaling and
; addition of the routed result. Scale and addition are separate ops.
KERNEL k_gsq_shared_add
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    PTR R8,2
    S_IMAD_I R2,R1,128,R0,ALU
    S_SHF_R_U32_I R3,R2,11,ALU
    ADDR R8,R8,R3,4
    ADDR R4,R4,R2,4
    ADDR R6,R6,R2,4
    S_LDG_E R12,R8,0,CTRL_WR(0,1)
    S_LDG_E R13,R4,0,CTRL_WR(1,1)
    S_LDG_E R14,R4,131072,CTRL_WR(1,1)
    S_LDG_E R15,R6,0,CTRL_WR(1,2)
    S_NOP READY
    SIGMOID R12,R16
    S_FADD_R R13,R13,R14,CTRL_WAIT(2,4)
    S_FMUL_R R13,R13,R16,CTRL_ALU(4)
    S_FADD_R R13,R13,R15,ALU
    PUT R6,0,R13
    FINISH

; Match the sequential warp 0,1,2,3 reduction (not a balanced tree).
; The last half CTA writes the four injection scalars for each token.
KERNEL k_gsq_hc_join
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_IMAD_I R2,R1,128,R0,ALU
    S_ISETP_U32_I CMP_GE,P0,R2,4160,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    ADDR R4,R4,R2,4
    ADDR R6,R6,R2,4
    S_ISETP_U32_I CMP_NE,P1,R1,32,CTRL_YLD(13)
    S_BRA .acc,PRED_P1
    PTR R6,2
    ADDR R6,R6,R0,4
.acc:
    S_LDG_E R8,R4,0,CTRL_WR(0,1)
    S_LDG_E R9,R4,16640,CTRL_WR(0,1)
    S_LDG_E R10,R4,33280,CTRL_WR(0,1)
    S_LDG_E R11,R4,49920,CTRL_WR(0,2)
    S_FADD_R R8,R8,R9,READY
    S_FADD_R R8,R8,R10,CTRL_ALU(4)
    S_FADD_R R8,R8,R11,ALU
    PUT R6,0,R8
    FINISH

; Short top-8 batches: one warp per expert, four ballots over at most
; 16*8 input slots. Each slot has one writer. The first matching slot
; carries (count << 8) | expert, all other descriptors are zero. The
; router emits distinct IDs per token, so an expert has at most 16 uses.
; No host readback, atomics, or extra allocation: sorted_slot has 512*8
; dwords and sorted_tok holds the (at most 128) launch descriptors.
KERNEL k_gsq_bucket16
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_TID_X
    SPECIAL R2,SR_CTAID_X
    PTR R4,0                       ; ids
    PTR R6,1                       ; descriptors
    PTR R8,2                       ; slots[256][16]
    ARG32 R10,3                    ; number of routes
    S_SHF_R_U32_I R1,R1,5,ALU
    S_IMAD_I R2,R2,4,R1,ALU
    ADDR R4,R4,R0,4
    ADDR R6,R6,R0,4
    ADDR R8,R8,R2,64
    S_MOV_I R11,1,ALU
    S_SHF_L_U32_R R11,R11,R0,RZ,ALU
    S_IADD3_I R11,R11,-1,RZ,ALU
    S_MOV_I R12,0,ALU
    %assign i 0
    %rep 4
        S_IADD3_I R13,R0,i*32,RZ,ALU
        S_ISETP_U32_R CMP_LT,P0,R13,R10,CTRL_YLD(13)
        S_MOV_I (R16+i),-1,ALU
        S_LDG_E (R16+i),R4,i*128,CTRL_WR(0,2),PRED_P0
        %assign i i+1
    %endrep
    S_NOP READY
    %assign i 0
    %rep 4
        S_ISETP_U32_R CMP_EQ,P1,(R16+i),R2,CTRL_YLD(13)
        S_VOTE_ANY R13,P2,P1,CTRL_YLD(13)
        S_LOP3_R R14,R13,R11,LOP3_AND,ALU
        S_POPC R15,R13,CTRL_WR(0,2)
        S_POPC (R20+i),R14,CTRL_WR(1,2)
        S_IADD3_R (R20+i),(R20+i),R12,RZ,CTRL_WAIT(3,4)
        S_IADD3_R R12,R12,R15,RZ,ALU
        %assign i i+1
    %endrep
    S_IMAD_I R12,R12,256,R2,ALU
    %assign i 0
    %rep 4
        S_ISETP_U32_R CMP_EQ,P1,(R16+i),R2,CTRL_YLD(13)
        S_ISETP_U32_I CMP_EQ,P2,(R20+i),0,CTRL_YLD(13)
        S_SEL_R R14,R12,RZ,P2,ALU
        S_IADD3_I R13,R0,i*32,RZ,ALU
        ADDR R24,R8,(R20+i),4
        S_STG_E R6,i*128,R14,CTRL_RD(0,1),PRED_P1
        S_STG_E R24,0,R13,CTRL_RD(0,2),PRED_P1
        S_NOP READY
        %assign i i+1
    %endrep
    FINISH

; IQ3_S grouped GEMV. Each warp expands one row once and keeps it in
; registers for all the token/slot positions that selected this expert.
; Grid X covers four rows per CTA, Y is the leader slot, Z selects
; gate/up. K=2048 for GU, K=512 for down. No reads from inactive rows.
; W, packed X, Y, descriptor, slot list, table, optional Wup, optional Yup.
%macro GSQ_GROUP 4-5 0
%if %3 = 21
    %assign stride 110
    %assign grid 15488
    %assign masks 34432
%elif %3 = 18
    %assign stride 98
    %assign grid 14464
    %assign masks 36480
%elif %3 = 16
    %assign stride 66
    %assign grid 128
    %assign masks 36480
%elif %3 = 17
    %assign stride 74
    %assign grid 2176
    %assign masks 36480
%elif %3 = 22
    %assign stride 82
    %assign grid 6272
    %assign masks 34432
%else
    %error "unsupported grouped IQ layout"
%endif
KERNEL %1
    SPECIAL R2,SR_CTAID_Y
    PTR R10,3
    ADDR R10,R10,R2,4
    LOAD R3,R10,0
    S_ISETP_U32_I CMP_EQ,P0,R3,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_TID_X
    SPECIAL R14,SR_CTAID_X
%if %4 = 1
    S_SHF_R_U32_I R1,R1,5,CTRL_ALU(6)
    S_SHL_I R15,R1,2,CTRL_ALU(6)
    S_IMAD_I R1,R14,16,R15,ALU
%else
    S_SHF_R_U32_I R1,R1,5,ALU
    S_IMAD_I R1,R14,4,R1,ALU
%endif
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R12,4
    PTR R24,5
%if %4 = 0
    SPECIAL R15,SR_CTAID_Z
    PTR R16,6
    PTR R18,7
    S_ISETP_U32_I CMP_NE,P0,R15,0,CTRL_YLD(13)
    S_MOV_R R4,R16,CTRL_ALU(1),PRED_P0
    S_MOV_R R5,R17,CTRL_ALU(1),PRED_P0
    S_MOV_R R8,R18,CTRL_ALU(1),PRED_P0
    S_MOV_R R9,R19,ALU,PRED_P0
%endif
    S_LOP3_I R14,R3,255,LOP3_AND,ALU
    S_SHF_R_U32_I R3,R3,8,ALU
    ARG32 R15,9
    S_IMAD_WIDE_U32_R R12,R14,R15,R12,ALU
    ; In the wide grid CTAID_Y is the expert, not its first route slot.
    ; Overlap the slot lookup with weight address generation.
    S_LDG_E R2,R12,0,CTRL_WR(5,2)
    ADDR R4,R4,R14,4096*stride
%if %4 = 1
    ADDR R4,R4,R1,2*stride
%else
    ADDR R4,R4,R1,%2*stride
%endif
    ADDR R6,R6,R0,16
    ADDR R8,R8,R1,4
    S_SHF_R_U32_I R14,R0,2,CTRL_ALU(1)
    S_SHF_R_U32_I R15,R0,3,CTRL_ALU(1)
    S_LOP3_I R26,R0,3,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I R27,R0,4,LOP3_AND,CTRL_ALU(4)
%if %3 = 21
    S_SHL_I R26,R26,1,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16,R0,2,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R18,R0,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R20,R14,1,R4,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R22,R15,1,R4,ALU
%elif %3 = 18 || %3 = 16
    ; Separate the two aligned halfwords of the sign/scale word.
    %if %3 = 18
        ADDR R16,R4,R0,2
        ADDR R18,R4,R14,4
    %else
        ADDR R18,R4,R14,8
        ADDR R16,R18,R26,1
    %endif
    S_IMAD_I R26,R26,7,RZ,ALU
%else
    ADDR R16,R4,R0,(%3 = 17)+1
    ADDR R18,R4,R14,1
    S_LOP3_I R27,R0,2,LOP3_AND,ALU
    S_SHL_I R27,R27,1,CTRL_ALU(1)
    S_SHL_I R26,R26,1,ALU
%endif
    ; Five aligned fields per block, issued together before the LUT reads.
    S_NOP CTRL_WAIT(32,1)
    %assign i 0
    %rep %2
        %assign u (32+5*i)
        S_LDG_E_U16 u,R4,stride*i,CTRL_WR(i/2,1)
        %if %3 = 16 || %3 = 22
            S_LDG_E_U8 (u+1),R16,stride*i+2,CTRL_WR(i/2,1)
        %else
            S_LDG_E_U16 (u+1),R16,stride*i+2,CTRL_WR(i/2,1)
        %endif
        %if %3 = 21
            S_LDG_E_U8 (u+2),R20,110*i+66,CTRL_WR(i/2,1)
            S_LDG_E_U8 (u+3),R18,110*i+74,CTRL_WR(i/2,1)
            S_LDG_E_U8 (u+4),R22,110*i+106,CTRL_WR(i/2,2)
        %elif %3 = 18 || %3 = 16
            S_LDG_E_U16 (u+3),R18,stride*i+6+60*(%3 = 18),CTRL_WR(i/2,1)
            S_LDG_E_U16 (u+4),R18,stride*i+8+60*(%3 = 18),CTRL_WR(i/2,2)
        %elif %3 = 17
            S_LDG_E_U8 (u+4),R18,74*i+66,CTRL_WR(i/2,2)
        %else
            S_LDG_E_U8 (u+2),R18,82*i+66,CTRL_WR(i/2,1)
            S_LDG_E_U8 (u+3),R16,82*i+34,CTRL_WR(i/2,1)
            S_LDG_E_U8 (u+4),R18,82*i+74,CTRL_WR(i/2,2)
        %endif
        %assign i i+1
    %endrep
    S_MOV_I R28,1,ALU
    %assign t (32+5*%2)
    %assign i 0
    %rep %2/2
        S_NOP CTRL_WAIT(1<<i,1)
        %if %4 = 1 && i = 3 && %5 != 2
            ; All 8 weight blocks have retired. Reuse their address registers
            ; for the first X row while the pair-3 LUT lookups are in flight.
            ADDR R30,R6,R2,1024
            ADDR R10,R8,R2,8192
            S_LDG_E_128 R16,R30,0,CTRL_WR(5,1)
            S_LDG_E_128 R20,R30,512,CTRL_WR(5,2)
            S_ISETP_U32_I CMP_GT,P4,R3,1,CTRL_YLD(13)
            S_LDG_E R2,R12,4,CTRL_WR(2,2),PRED_P4
        %endif
        %assign j 0
        %rep 2
            %assign u (32+5*(i*2+j))
            %assign v (t+10*j)
        %if %3 = 21
            S_SHF_R_U32_R (u+2),(u+2),R26,CTRL_ALU(1)
            S_SHF_R_U32_R (u+4),(u+4),R27,CTRL_ALU(1)
            S_SHF_R_U32_I (v+6),(u+1),8,CTRL_ALU(1)
            S_LOP3_I (u+1),(u+1),255,LOP3_AND,CTRL_ALU(2)
            S_LOP3_I (v+7),(u+2),1,LOP3_AND,CTRL_ALU(1)
            S_LOP3_I (v+8),(u+2),2,LOP3_AND,CTRL_ALU(1)
            S_LOP3_I (u+4),(u+4),15,LOP3_AND,CTRL_ALU(1)
            %if %5 != 2
                S_F16_TO_F32_H0 u,u,CTRL_ALU(4)
            %else
                S_NOP CTRL_ALU(4)
            %endif
            S_IMAD_I (u+1),(v+7),256,(u+1),CTRL_ALU(1)
            S_IMAD_I (u+2),(v+8),128,(v+6),CTRL_ALU(1)
        %else
            %if %5 != 2
                S_F16_TO_F32_H0 u,u,CTRL_ALU(1)
            %endif
            %if %3 = 18 || %3 = 16
                S_IMAD_I (u+3),(u+4),65536,(u+3),CTRL_ALU(1)
                S_SHF_R_U32_I (u+4),(u+4),12,ALU
                S_SHF_R_U32_R (u+3),(u+3),R26,ALU
                S_LOP3_I (u+3),(u+3),127,LOP3_AND,ALU
                %if %3 = 18
                    S_SHF_R_U32_I (u+2),(u+1),8,CTRL_ALU(1)
                    S_LOP3_I (u+1),(u+1),255,LOP3_AND,ALU
                %endif
            %else
                S_SHF_R_U32_R (u+4),(u+4),R27,ALU
                S_LOP3_I (u+4),(u+4),15,LOP3_AND,CTRL_ALU(1)
                %if %3 = 17
                    S_SHF_R_U32_I (u+3),(u+1),9,CTRL_ALU(1)
                    S_LOP3_I (u+1),(u+1),511,LOP3_AND,ALU
                %else
                    S_SHF_R_U32_R (u+2),(u+2),R26,ALU
                    S_LOP3_I (u+2),(u+2),3,LOP3_AND,ALU
                    S_IMAD_I (u+1),(u+2),256,(u+1),ALU
                %endif
            %endif
        %endif
            %if %5 != 2
                S_IMAD_I (u+4),(u+4),2,R28,CTRL_ALU(1)
            %endif
            S_IMAD_WIDE_U32_I v,(u+3),8,R24,CTRL_ALU(4)
        %if %3 = 21 || %3 = 18
            S_IMAD_WIDE_U32_I (v+2),(u+1),4,R24,CTRL_ALU(1)
            S_IMAD_WIDE_U32_I (v+4),(u+2),4,R24,CTRL_ALU(1)
        %else
            S_IMAD_WIDE_U32_I (v+2),(u+1),8,R24,CTRL_ALU(2)
        %endif
            %if %5 = 2
                S_PRMT_I u,u,0x5410,(u+4),CTRL_ALU(6)
            %else
                S_I2F_S32 (u+4),(u+4),CTRL_ALU(6)
            %endif
            S_LDG_E_64 (v+6),v,masks,CTRL_WR(4,1)
        %if %3 = 21 || %3 = 18
            S_LDG_E (u+1),(v+2),grid,CTRL_WR(4,1)
            S_LDG_E (u+2),(v+4),grid,CTRL_WR(4,2)
        %else
            S_LDG_E_64 (v+8),(v+2),grid,CTRL_WR(4,2)
        %endif
        %if %5 = 2
            ; Keep d and ls separate for MMVQ, including IQ2 half-scales.
        %elif %3 = 21 && !%5
            ; Preserve the separate FP16 block d (H1) and odd integer ls (H0).
            S_F32_TO_F16_PACK u,u,(u+4),ALU
        %else
            S_FMUL_R u,u,(u+4),CTRL_ALU(4)
        %endif
        %if %5 = 2
            ; Integer division happens after the dot product.
        %elif %3 = 18
            S_FMUL_I u,u,0x3e800000,ALU
        %elif %3 != 21
            S_FMUL_I u,u,0x3e000000,ALU
        %endif
            %assign j j+1
        %endrep
        S_NOP CTRL_WAIT(16,1)
        %assign j 0
        %rep 2
            %assign u (32+5*(i*2+j))
            %assign v (t+10*j)
            %assign w (32+3*(i*2+j))
        %if %3 = 21 || %3 = 18
            S_LOP3_R (u+1),(u+1),(v+6),LOP3_XOR,CTRL_ALU(1)
            S_LOP3_R (u+2),(u+2),(v+7),LOP3_XOR,CTRL_ALU(1)
        %else
            S_LOP3_R (u+1),(v+8),(v+6),LOP3_XOR,CTRL_ALU(1)
            S_LOP3_R (u+2),(v+9),(v+7),LOP3_XOR,CTRL_ALU(1)
        %endif
            S_LOP3_I (v+6),(v+6),0x01010101,LOP3_AND,CTRL_ALU(1)
            S_LOP3_I (v+7),(v+7),0x01010101,LOP3_AND,CTRL_ALU(1)
            S_MOV_R w,u,CTRL_ALU(4)
            S_IADD3_R (w+1),(u+1),(v+6),RZ,CTRL_ALU(1)
            S_IADD3_R (w+2),(u+2),(v+7),RZ,CTRL_ALU(6)
            %assign j j+1
        %endrep
        %assign i i+1
    %endrep
    S_ISETP_U32_I CMP_EQ,P5,R0,0,CTRL_YLD(13)
    ; Precompute per-warp zero-bank-conflict SMEM offsets (80 B/block = 20 banks).
%if %5 = 2
    VERIFY_IQ_ROWS %3,%4
%elif %4 = 1
    S_SHF_R_U32_I R1,R1,2,CTRL_ALU(1)
    S_LOP3_I R24,R0,3,LOP3_AND,CTRL_ALU(1)
    S_SHL_I R25,R0,1,CTRL_ALU(4)
    S_LOP3_I R1,R1,3,LOP3_AND,CTRL_ALU(6)
    S_ISETP_U32_I CMP_EQ,P1,R24,0,CTRL_YLD(13)
    S_IMAD_I R89,R1,640,RZ,CTRL_ALU(1)
    S_IMAD_I R88,R1,640,R25,CTRL_ALU(6)
    %if %3 = 21 && !%5
        S_IMAD_I R89,R0,80,R89,CTRL_ALU(6)
        S_ISETP_U32_I CMP_LT,P2,R0,8,CTRL_YLD(13)
        S_SHL_I R27,R1,5,CTRL_ALU(1)
        %assign i 0
        %rep %2
            S_F16_TO_F32_H1 (56+i),(32+3*i),CTRL_ALU(1)
            %assign i i+1
        %endrep
        S_NOP CTRL_ALU(5)
        S_STS_128 R27,2560,R56,CTRL_RD(3,1),PRED_P5
        S_STS_128 R27,2576,R60,CTRL_RD(3,2),PRED_P5
        %assign i 0
        %rep %2
            S_F16_TO_F32_H0 (32+3*i),(32+3*i),CTRL_ALU(1)
            %assign i i+1
        %endrep
        S_SHL_I R26,R0,2,CTRL_ALU(6)
        S_IADD3_R R27,R27,R26,RZ,CTRL_WAIT(8,6)
        S_LDS R26,R27,2560,CTRL_WR(3,2),PRED_P2
        S_MOV_I R29,1,CTRL_WAIT(8,6)
    %else
        S_IMAD_I R89,R0,160,R89,CTRL_ALU(6)
        S_ISETP_U32_I CMP_LT,P2,R0,4,CTRL_YLD(13)
        S_MOV_I R29,1,CTRL_ALU(6)
    %endif
    ; 4 rows/warp (8 blocks): X[0] and (if present) slot[1] are already pending.
    ; Consume X[t] into all 4 rows before prefetching X[t+1] into R16..R23.
    %assign xbase 56
%%down:
    S_IADD3_I R29,R29,1,RZ,CTRL_ALU(4)
    S_ISETP_U32_R CMP_LT,P3,R29,R3,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R30,R2,1024,R6,CTRL_WAIT(36,1)
    S_IMAD_WIDE_U32_I R4,R2,8192,R8,CTRL_ALU(1)
    ADDR R14,R12,R29,4
    %assign bi 0
    %rep 8
        %assign xq (16 + 4*(bi & 1))
        S_IDP4A_S8 (xbase+4*bi),(33+3*bi),xq,RZ,CTRL_ALU(1)
        %assign bi bi+1
    %endrep
    %assign bi 0
    %rep 8
        %assign xq (17 + 4*(bi & 1))
        S_IDP4A_S8 (xbase+4*bi),(34+3*bi),xq,(xbase+4*bi),CTRL_ALU(1)
        %assign bi bi+1
    %endrep
    S_MOV_R R58,R18,CTRL_ALU(1)
    S_MOV_R R62,R22,CTRL_ALU(1)
    S_MOV_R R66,R18,CTRL_ALU(1)
    S_MOV_R R70,R22,CTRL_ALU(1)
    S_MOV_R R74,R18,CTRL_ALU(1)
    S_MOV_R R78,R22,CTRL_ALU(1)
    S_MOV_R R82,R18,CTRL_ALU(1)
    S_MOV_R R86,R22,CTRL_ALU(3)
    S_LDG_E R2,R14,0,CTRL_WR(2,1),PRED_P3
    S_LDG_E_128 R16,R30,0,CTRL_WR(5,1),PRED_P4
    S_LDG_E_128 R20,R30,512,CTRL_WR(5,2),PRED_P4
%if %3 = 21 || %3 = 18
    ; Pipelined 8-block INT32 4-lane combine + SMEM exact s=0..7 FFMA.
    %assign i 0
    %rep 8
        %if i = 7
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep 8
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        %if i = 7
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep 8
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        %if i = 7
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_WR(3,4)
        %else
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        %if i = 0
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_WAIT(8,1)
        %elif i = 7
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(6)
        %else
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
%else
    ; IQ2_S (22) down: Q8_0_16 scale per 16 elements (2 lanes), NVCC order.
    %assign i 0
    %rep 8
        %if i = 7
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep 8
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        %if i = 7
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_WR(3,4)
        %else
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep 8
        S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,1)
        %if i = 7
            S_SHFL_BFLY (xbase+4*i+3),(32+3*i),2,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+3),(32+3*i),2,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep 8
        S_FMUL_R (xbase+4*i+1),(xbase+4*i+1),(xbase+4*i+3),CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        %if i = 7
            S_FFMA_R (xbase+4*i+3),(xbase+4*i),(32+3*i),(xbase+4*i+1),CTRL_ALU(6)
        %else
            S_FFMA_R (xbase+4*i+3),(xbase+4*i),(32+3*i),(xbase+4*i+1),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
%endif
    %assign i 0
    %rep 8
        %if i = 7
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,2),PRED_P1
        %else
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,1),PRED_P1
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
%if %3 = 21 && !%5
    S_LDS_128 R56,R89,0,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R60,R89,16,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R64,R89,32,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R68,R89,48,CTRL_WR(3,2),PRED_P2
    S_FFMA_R R24,R56,R57,RZ,CTRL_WAIT(8,4),PRED_P2
    %assign si 1
    %rep 6
        S_FFMA_R R24,(56+2*si),(56+2*si+1),R24,CTRL_ALU(4),PRED_P2
        %assign si si+1
    %endrep
    S_FFMA_R R24,R70,R71,R24,CTRL_ALU(6),PRED_P2
    S_SHFL_BFLY R90,R24,1,CTRL_WR(3,1)
    S_SHFL_BFLY R91,R26,1,CTRL_WR(3,2)
    S_FFMA_R R56,R24,R26,RZ,CTRL_WAIT(8,4)
    S_FFMA_R R56,R90,R91,R56,CTRL_ALU(6)
    S_SHFL_IDX R57,R56,2,CTRL_WR(3,1)
    S_SHFL_IDX R58,R56,4,CTRL_WR(3,1)
    S_SHFL_IDX R59,R56,6,CTRL_WR(3,2)
    S_NOP CTRL_WAIT(8,1)
%else
    %assign bi 0
    %rep 2
        S_LDS_128 R56,R89,(80*bi+0),CTRL_WR(3,1),PRED_P2
        S_LDS_128 R60,R89,(80*bi+16),CTRL_WR(3,1),PRED_P2
        S_LDS_128 R64,R89,(80*bi+32),CTRL_WR(3,1),PRED_P2
        S_LDS_128 R68,R89,(80*bi+48),CTRL_WR(3,2),PRED_P2
        %if bi = 0
            S_FFMA_R R24,R56,R57,RZ,CTRL_WAIT(8,4),PRED_P2
        %else
            S_FFMA_R R24,R56,R57,R24,CTRL_WAIT(8,4),PRED_P2
        %endif
        %assign si 1
        %rep 6
            S_FFMA_R R24,(56+2*si),(56+2*si+1),R24,CTRL_ALU(4),PRED_P2
            %assign si si+1
        %endrep
        %if bi = 0
            S_FFMA_R R24,R70,R71,R24,CTRL_ALU(4),PRED_P2
        %else
            S_FFMA_R R56,R70,R71,R24,CTRL_ALU(6),PRED_P2
        %endif
        %assign bi bi+1
    %endrep
    S_SHFL_IDX R57,R56,1,CTRL_WR(3,1)
    S_SHFL_IDX R58,R56,2,CTRL_WR(3,1)
    S_SHFL_IDX R59,R56,3,CTRL_WR(3,2)
    S_NOP CTRL_WAIT(8,1)
%endif
    S_STG_E_128 R10,0,R56,CTRL_RD(1,2),PRED_P5
    S_EXIT PRED_NP4,CTRL_ALU(5)
    S_MOV_R R10,R4,CTRL_WAIT(2,1)
    S_MOV_R R11,R5,CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT,P4,R29,R3,CTRL_ALU(1)
    S_BRA %%down,PRED_PT
%else
    S_LOP3_I R1,R1,3,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I R24,R0,3,LOP3_AND,CTRL_ALU(1)
    S_SHL_I R25,R0,1,CTRL_ALU(4)
    S_ISETP_U32_I CMP_EQ,P1,R24,0,CTRL_YLD(13)
    S_IMAD_I R89,R1,640,RZ,CTRL_ALU(1)
    S_IMAD_I R88,R1,640,R25,CTRL_ALU(6)
    ; Preload X[0] and slot[1] immediately so DRAM latency overlaps prologue setup.
    S_SHF_R_U32_I R14,R2,3,CTRL_ALU(6)
    ADDR R10,R8,R2,2048
    ADDR R30,R6,R14,4096
    %assign xbase (32+3*%2+2) & ~3
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_LDG_E_128 (xbase+4*i),R30,512*i,CTRL_WR(0,2)
        %else
            S_LDG_E_128 (xbase+4*i),R30,512*i,CTRL_WR(0,1)
        %endif
        %assign i i+1
    %endrep
    S_ISETP_U32_I CMP_GT,P4,R3,1,CTRL_YLD(13)
    S_LDG_E R2,R12,4,CTRL_WR(1,2),PRED_P4
%if %3 = 21 && !%5
    S_IMAD_I R89,R0,80,R89,CTRL_ALU(6)
    S_ISETP_U32_I CMP_LT,P2,R0,8,CTRL_YLD(13)
    ; Batch-hoist d_w[0..7] via 2x STS_128 (overlapped with X[0] LDG_E_128).
    S_SHL_I R27,R1,5,CTRL_ALU(1)
    %assign i 0
    %rep %2
        S_F16_TO_F32_H1 (16+i),(32+3*i),CTRL_ALU(1)
        %assign i i+1
    %endrep
    S_NOP CTRL_ALU(5)
    S_STS_128 R27,2560,R16,CTRL_RD(3,1),PRED_P5
    S_STS_128 R27,2576,R20,CTRL_RD(3,2),PRED_P5
    %assign i 0
    %rep %2
        S_F16_TO_F32_H0 (32+3*i),(32+3*i),CTRL_ALU(1)
        %assign i i+1
    %endrep
    S_SHL_I R26,R0,2,CTRL_ALU(6)
    S_IADD3_R R27,R27,R26,RZ,CTRL_WAIT(8,6)
    S_LDS R26,R27,2560,CTRL_WR(3,2),PRED_P2
    S_MOV_I R29,1,CTRL_WAIT(8,6)
%%use:
    %assign i 0
    %rep %2
        %if i = 0
            S_IDP4A_S8 (xbase+4*i),(33+3*i),(xbase+4*i),RZ,CTRL_WAIT(1,1)
        %else
            S_IDP4A_S8 (xbase+4*i),(33+3*i),(xbase+4*i),RZ,CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        S_IDP4A_S8 (xbase+4*i),(34+3*i),(xbase+4*i+1),(xbase+4*i),CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_WR(3,4)
        %else
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = 0
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_WAIT(8,1)
        %elif i = (%2 - 1)
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(6)
        %else
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,2),PRED_P1
        %else
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,1),PRED_P1
        %endif
        %assign i i+1
    %endrep
    ; Wait STS read bar 3; skip X[t+1] prefetch on uniform last token (!P4).
    S_NOP CTRL_WAIT(8,1)
    S_BRA %%gu_lds,PRED_NP4
    S_SHF_R_U32_I R14,R2,3,CTRL_WAIT(2,6)
    ADDR R22,R8,R2,2048
    ADDR R30,R6,R14,4096
    S_LDG_E_128 R72,R30,2048,CTRL_WR(0,1)
    S_LDG_E_128 R76,R30,2560,CTRL_WR(0,1)
    S_LDG_E_128 R80,R30,3072,CTRL_WR(0,1)
    S_LDG_E_128 R84,R30,3584,CTRL_WR(0,2)
    S_IADD3_I R29,R29,1,RZ,CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT,P3,R29,R3,CTRL_ALU(1)
    ADDR R16,R12,R29,4
%%gu_lds:
    ; 8-way parallel block reduction on lanes 0..7.
    S_LDS_128 R56,R89,0,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R60,R89,16,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R64,R89,32,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R68,R89,48,CTRL_WR(3,2),PRED_P2
    S_FFMA_R R20,R56,R57,RZ,CTRL_WAIT(8,4),PRED_P2
    %assign s 1
    %rep 6
        S_FFMA_R R20,(56+2*s),(56+2*s+1),R20,CTRL_ALU(4),PRED_P2
        %assign s s+1
    %endrep
    S_FFMA_R R20,R70,R71,R20,CTRL_ALU(6),PRED_P2
    S_BRA %%gu_comb,PRED_NP4
    S_LDG_E_128 R56,R30,0,CTRL_WR(0,1)
    S_LDG_E_128 R60,R30,512,CTRL_WR(0,1)
    S_LDG_E_128 R64,R30,1024,CTRL_WR(0,1)
    S_LDG_E_128 R68,R30,1536,CTRL_WR(0,2)
%%gu_comb:
    S_SHFL_BFLY R90,R20,1,CTRL_WR(3,1)
    S_SHFL_BFLY R91,R26,1,CTRL_WR(3,2)
    S_FFMA_R R20,R20,R26,RZ,CTRL_WAIT(8,4)
    S_FFMA_R R20,R90,R91,R20,CTRL_ALU(6)
    S_SHFL_IDX R90,R20,2,CTRL_WR(3,1)
    S_SHFL_IDX R91,R20,4,CTRL_WR(3,1)
    S_SHFL_IDX R92,R20,6,CTRL_WR(3,2)
    S_FADD_R R20,RZ,R20,CTRL_WAIT(8,4)
    S_FADD_R R20,R20,R90,CTRL_ALU(4)
    S_FADD_R R20,R20,R91,CTRL_ALU(4)
    S_FADD_R R20,R20,R92,CTRL_ALU(6)
    S_STG_E R10,0,R20,CTRL_RD(2,2),PRED_P5
    S_EXIT PRED_NP4,CTRL_ALU(5)
    S_LDG_E R2,R16,0,CTRL_WR(1,2),PRED_P3
    S_MOV_R R10,R22,CTRL_WAIT(4,1)
    S_MOV_R R11,R23,CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT,P4,R29,R3,CTRL_ALU(1)
    S_BRA %%use,PRED_PT
%else
    S_MOV_I R29,1,CTRL_ALU(6)
%%use:
    %assign i 0
    %rep %2
        %if i = 0
            S_IDP4A_S8 (xbase+4*i),(33+3*i),(xbase+4*i),RZ,CTRL_WAIT(1,1)
        %else
            S_IDP4A_S8 (xbase+4*i),(33+3*i),(xbase+4*i),RZ,CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        S_IDP4A_S8 (xbase+4*i),(34+3*i),(xbase+4*i+1),(xbase+4*i),CTRL_ALU(1)
        %assign i i+1
    %endrep
%if %3 = 16 || %3 = 18 || %5
    ; 8-block pipelined INT32 4-lane combine.
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_WR(3,4)
        %else
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = 0
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_WAIT(8,1)
        %elif i = (%2 - 1)
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(6)
        %else
            S_FMUL_R (xbase+4*i+3),(xbase+4*i),(32+3*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
%else
    ; IQ2_XS (17) / IQ2_S (22): Q8_0_16 scale per 16 elements (2 lanes), NVCC order.
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),1,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_IADD3_R (xbase+4*i),(xbase+4*i),(xbase+4*i+1),RZ,CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_WR(3,4)
        %else
            S_I2F_S32 (xbase+4*i),(xbase+4*i),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_SHFL_BFLY (xbase+4*i+1),(xbase+4*i),2,CTRL_WR(3,1)
        %if i = (%2 - 1)
            S_SHFL_BFLY (xbase+4*i+3),(32+3*i),2,CTRL_WR(3,2)
        %else
            S_SHFL_BFLY (xbase+4*i+3),(32+3*i),2,CTRL_WR(3,1)
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign i 0
    %rep %2
        S_FMUL_R (xbase+4*i+1),(xbase+4*i+1),(xbase+4*i+3),CTRL_ALU(1)
        %assign i i+1
    %endrep
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_FFMA_R (xbase+4*i+3),(xbase+4*i),(32+3*i),(xbase+4*i+1),CTRL_ALU(6)
        %else
            S_FFMA_R (xbase+4*i+3),(xbase+4*i),(32+3*i),(xbase+4*i+1),CTRL_ALU(1)
        %endif
        %assign i i+1
    %endrep
%endif
    ; Store 8 sub-blocks of all 8 blocks to SMEM (zero bank conflicts, stride=80 B).
    %assign i 0
    %rep %2
        %if i = (%2 - 1)
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,2),PRED_P1
        %else
            S_STS_64 R88,(80*i),(xbase+4*i+2),CTRL_RD(3,1),PRED_P1
        %endif
        %assign i i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    S_BRA %%o_red,PRED_NP4
    S_SHF_R_U32_I R14,R2,3,CTRL_WAIT(2,6)
    ADDR R22,R8,R2,2048
    ADDR R30,R6,R14,4096
    S_LDG_E_128 R72,R30,2048,CTRL_WR(0,1)
    S_LDG_E_128 R76,R30,2560,CTRL_WR(0,1)
    S_LDG_E_128 R80,R30,3072,CTRL_WR(0,1)
    S_LDG_E_128 R84,R30,3584,CTRL_WR(0,2)
    S_IADD3_I R29,R29,1,RZ,CTRL_ALU(6)
    S_ISETP_U32_R CMP_LT,P3,R29,R3,CTRL_ALU(1)
    ADDR R16,R12,R29,4
%%o_red:
    ; Compact double-buffered 8-block exact i=0..7, s=0..7 FFMA loop on lane 0.
    S_MOV_R R18,R89,CTRL_ALU(1)
    S_MOV_I R19,8,CTRL_ALU(1)
    S_MOV_I R20,0,CTRL_ALU(6)
    S_LDS_128 R56,R18,0,CTRL_WR(3,1),PRED_P5
    S_LDS_128 R60,R18,16,CTRL_WR(3,2),PRED_P5
%%o_blk:
    S_LDS_128 R64,R18,32,CTRL_WR(4,1),PRED_P5
    S_LDS_128 R68,R18,48,CTRL_WR(4,2),PRED_P5
    S_IADD3_I R19,R19,-1,RZ,CTRL_ALU(6)
    S_ISETP_U32_I CMP_GT,P2,R19,0,CTRL_ALU(1)
    S_FFMA_R R20,R56,R57,R20,CTRL_WAIT(8,4),PRED_P5
    S_IADD3_I R24,R18,80,RZ,CTRL_ALU(1)
    S_FFMA_R R20,R58,R59,R20,CTRL_ALU(4),PRED_P5
    S_FFMA_R R20,R60,R61,R20,CTRL_ALU(4),PRED_P5
    S_FFMA_R R20,R62,R63,R20,CTRL_ALU(4),PRED_P5
    S_LDS_128 R56,R24,0,CTRL_WR(3,1),PRED_P2
    S_LDS_128 R60,R24,16,CTRL_WR(3,2),PRED_P2
    S_FFMA_R R20,R64,R65,R20,CTRL_WAIT(16,4),PRED_P5
    S_MOV_R R18,R24,CTRL_ALU(1)
    S_FFMA_R R20,R66,R67,R20,CTRL_ALU(4),PRED_P5
    S_FFMA_R R20,R68,R69,R20,CTRL_ALU(4),PRED_P5
    S_FFMA_R R20,R70,R71,R20,CTRL_ALU(6),PRED_P5
    S_BRA %%o_blk,PRED_P2
    S_STG_E R10,0,R20,CTRL_RD(2,2),PRED_P5
    S_EXIT PRED_NP4,CTRL_ALU(5)
    S_LDG_E_128 R56,R30,0,CTRL_WR(0,1)
    S_LDG_E_128 R60,R30,512,CTRL_WR(0,1)
    S_LDG_E_128 R64,R30,1024,CTRL_WR(0,1)
    S_LDG_E_128 R68,R30,1536,CTRL_WR(0,2)
    S_LDG_E R2,R16,0,CTRL_WR(1,2),PRED_P3
    S_MOV_R R10,R22,CTRL_WAIT(4,1)
    S_MOV_R R11,R23,CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT,P4,R29,R3,CTRL_ALU(1)
    S_BRA %%use,PRED_PT
%endif
%endif
    FINISH
%endmacro
GSQ_GROUP k_gsq_gu16,8,21,0
GSQ_GROUP k_gsq_down16,8,21,1
GSQ_GROUP k_gsq_down16_iq3xxs,8,18,1
GSQ_GROUP k_gsq_down16_iq2s,8,22,1
GSQ_GROUP k_gsq_gu16_iq3xxs,8,18,0
GSQ_GROUP k_gsq_gu16_iq2xxs,8,16,0
GSQ_GROUP k_gsq_gu16_iq2xs,8,17,0
GSQ_GROUP k_gsq_gu16_iq2s,8,22,0
; Wide MMQ folds the odd IQ3_S scale into d before each 32-value
; dot. Few-row MMQ instead multiplies by d after the block sum.
GSQ_GROUP k_gsq_gu_wide_iq3s,8,21,0,1
GSQ_GROUP k_gsq_down_wide_iq3s,8,21,1,1

; Exact match for llama.cpp mul_mat_vec_f<float, float, 1, 256> on SROUTER
; (F32 1x2048xB): 1 CTA per token, 256 threads (8 warps), float2 stride 256.
; Grid: (N, batch, 1), Block: 256, Regs: 32, SMEM: 1024 (>= 128 B).
; arg0 = W (N x 2048 f32), arg1 = X (B x 2048 f32), arg2 = Y (B x N f32), arg3 = N.
KERNEL k_gsq_srouter2048
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X               ; row (0..N-1)
    SPECIAL R2,SR_LANEID
    SPECIAL R28,SR_CTAID_Y              ; b (0..batch-1)
    PTR R4,0                            ; W (N x 2048 f32)
    PTR R6,1                            ; X (B x 2048 f32)
    PTR R8,2                            ; Y (B x N f32)
    ARG32 R29,3                         ; N
    S_SHF_R_U32_I R3,R0,5,CTRL_ALU(1)   ; warp_id = 0..7
    S_SHL_I R10,R0,2,CTRL_ALU(1)        ; tid * 4
    S_ISETP_U32_I CMP_LT,P0,R0,32,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P1,R2,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P2,R0,0,CTRL_YLD(13)
    S_STS R10,0,RZ,CTRL_RD(1,2),PRED_P0
    S_IMAD_R R29,R28,R29,R1,CTRL_ALU(6) ; b * N + row
    ADDR R4,R4,R1,8192
    ADDR R6,R6,R28,8192
    ADDR R4,R4,R0,8
    ADDR R6,R6,R0,8
    ADDR R8,R8,R29,4
    %assign k 0
    %rep 4
        S_LDG_E_64 (12+2*k),R4,(2048*k),CTRL_WR(0,1)
        %if k = 3
            S_LDG_E_64 (20+2*k),R6,(2048*k),CTRL_WR(0,2)
        %else
            S_LDG_E_64 (20+2*k),R6,(2048*k),CTRL_WR(0,1)
        %endif
        %assign k k+1
    %endrep
    S_BAR_SYNC CTRL_WAIT(2,6)
    S_MOV_I R11,0,READY
    %assign k 0
    %rep 4
        S_FFMA_R R11,(12+2*k),(20+2*k),R11,CTRL_ALU(4)
        %if k = 3
            S_FFMA_R R11,(12+2*k+1),(20+2*k+1),R11,CTRL_ALU(6)
        %else
            S_FFMA_R R11,(12+2*k+1),(20+2*k+1),R11,CTRL_ALU(4)
        %endif
        %assign k k+1
    %endrep
    REDUCE R11,R12,S_FADD_R
    S_SHL_I R13,R3,2,CTRL_ALU(6)
    S_STS R13,0,R11,CTRL_RD(1,2),PRED_P1
    S_BAR_SYNC CTRL_WAIT(2,6)
    S_EXIT PRED_NP0,ALU
    S_LDS R11,R10,0,CTRL_WR(0,2)
    S_NOP READY
    REDUCE R11,R12,S_FADD_R
    S_STG_E R8,0,R11,CTRL_RD(0,2),PRED_P2
    S_NOP READY
    FINISH

; Exact SM86 cuBLAS 12.8 algoId=14 SGEMM (M=1, N=4..8, K=2048, F32) for SROUTER:
; 8 splits of 256 (1 warp/split), each lane computes 4 float2 dot pairs via
; FMUL+FMUL+FADD (no FMA), binary-tree reduced st=64,32,16,8,4,2,1, then outer
; split reduction (((p0+p4)+(p1+p5))+(p2+p6))+(p3+p7).
; arg0 = W (1 x 2048 f32), arg1 = X (B x 2048 f32), arg2 = Y (B x 1 f32).
; Grid: (B, 1, 1), Block: 256, Regs: 32, SMEM: 1024 (32 B used).
KERNEL k_gsq_srouter2048_cublas
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X               ; b (0..batch-1)
    SPECIAL R2,SR_LANEID                ; lane (0..31)
    PTR R4,0                            ; W (1 x 2048 f32)
    PTR R6,1                            ; X (B x 2048 f32)
    PTR R8,2                            ; Y (B x 1 f32)
    S_SHF_R_U32_I R3,R0,5,CTRL_ALU(1)   ; sp = warp_id (0..7)
    S_ISETP_U32_I CMP_EQ,P1,R2,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P2,R0,0,CTRL_YLD(13)
    ADDR R4,R4,R3,1024                  ; W + sp*256*4
    ADDR R4,R4,R2,8                     ; + lane*2*4
    ADDR R6,R6,R1,8192                  ; X + b*2048*4
    ADDR R6,R6,R3,1024                  ; + sp*256*4
    ADDR R6,R6,R2,8                     ; + lane*2*4
    ADDR R8,R8,R1,4                     ; Y + b*4
    %assign k 0
    %rep 4
        S_LDG_E_64 (12+2*k),R4,(256*k),CTRL_WR(0,1)
        %if k = 3
            S_LDG_E_64 (20+2*k),R6,(256*k),CTRL_WR(0,2)
        %else
            S_LDG_E_64 (20+2*k),R6,(256*k),CTRL_WR(0,1)
        %endif
        %assign k k+1
    %endrep
    S_FMUL_R R12,R12,R20,CTRL_WAIT(1,1)
    S_FMUL_R R13,R13,R21,CTRL_ALU(1)
    S_FMUL_R R14,R14,R22,CTRL_ALU(1)
    S_FMUL_R R15,R15,R23,CTRL_ALU(1)
    S_FMUL_R R16,R16,R24,CTRL_ALU(1)
    S_FMUL_R R17,R17,R25,CTRL_ALU(1)
    S_FMUL_R R18,R18,R26,CTRL_ALU(1)
    S_FMUL_R R19,R19,R27,CTRL_ALU(4)
    S_FADD_R R12,R12,R13,CTRL_ALU(1)    ; v[l]
    S_FADD_R R14,R14,R15,CTRL_ALU(1)    ; v[l+32]
    S_FADD_R R16,R16,R17,CTRL_ALU(1)    ; v[l+64]
    S_FADD_R R18,R18,R19,CTRL_ALU(4)    ; v[l+96]
    S_FADD_R R12,R12,R16,CTRL_ALU(1)    ; st=64: v[l]+v[l+64]
    S_FADD_R R14,R14,R18,CTRL_ALU(4)    ; st=64: v[l+32]+v[l+96]
    S_FADD_R R11,R12,R14,CTRL_ALU(4)    ; st=32
    REDUCE R11,R12,S_FADD_R             ; st=16,8,4,2,1 -> p[sp]
    S_SHL_I R13,R3,2,CTRL_ALU(6)
    S_STS R13,0,R11,CTRL_RD(1,2),PRED_P1
    S_BAR_SYNC CTRL_WAIT(2,6)
    S_EXIT PRED_NP2,ALU
    S_LDS_128 R12,RZ,0,CTRL_WR(0,1)
    S_LDS_128 R16,RZ,16,CTRL_WR(0,2)
    S_FADD_R R12,R12,R16,CTRL_WAIT(1,1) ; s0 = p0 + p4
    S_FADD_R R13,R13,R17,CTRL_ALU(1)    ; s1 = p1 + p5
    S_FADD_R R14,R14,R18,CTRL_ALU(1)    ; s2 = p2 + p6
    S_FADD_R R15,R15,R19,CTRL_ALU(4)    ; s3 = p3 + p7
    S_FADD_R R12,R12,R13,CTRL_ALU(4)    ; s0 + s1
    S_FADD_R R12,R12,R14,CTRL_ALU(4)    ; (s0 + s1) + s2
    S_FADD_R R12,R12,R15,CTRL_ALU(6)    ; ((s0 + s1) + s2) + s3
    S_STG_E R8,0,R12,CTRL_RD(0,2)
    S_NOP READY
    FINISH

; Grouped IQ1_M Gate/Up GEMV for B in [2..16], count <= 8.
; Exact DP4A match for llama.cpp vec_dot_iq1_m_q8_1 (MMVQ, arg1 = k_gsq_pack(1)).
; Grid: (128, batch*8, 2), Block: 128, Regs: 96 (max reg R73), SMEM: 1024 (512 B used).
KERNEL k_gsq_gu16_iq1m
    SPECIAL R2,SR_CTAID_Y
    PTR R10,3
    ADDR R10,R10,R2,4
    LOAD R3,R10,0
    S_ISETP_U32_I CMP_EQ,P0,R3,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_TID_X
    SPECIAL R14,SR_CTAID_X
    S_SHF_R_U32_I R1,R1,5,ALU
    S_IMAD_I R1,R14,4,R1,ALU
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R12,4
    PTR R24,5
    SPECIAL R15,SR_CTAID_Z
    PTR R16,6
    PTR R18,7
    S_ISETP_U32_I CMP_NE,P0,R15,0,CTRL_YLD(13)
    S_MOV_R R4,R16,CTRL_ALU(1),PRED_P0
    S_MOV_R R5,R17,CTRL_ALU(1),PRED_P0
    S_MOV_R R8,R18,CTRL_ALU(1),PRED_P0
    S_MOV_R R9,R19,ALU,PRED_P0
    S_LOP3_I R14,R3,255,LOP3_AND,ALU
    S_SHF_R_U32_I R3,R3,8,ALU
    S_ISETP_U32_I CMP_GT,P6,R3,8,CTRL_YLD(13)
    S_EXIT PRED_P6,ALU
    ARG32 R15,9
    S_IMAD_WIDE_U32_R R12,R14,R15,R12,ALU
    ADDR R4,R4,R14,4096*56
    ADDR R4,R4,R1,8*56
    ADDR R6,R6,R0,16
    ADDR R8,R8,R1,4
    S_SHF_R_U32_I R14,R0,3,CTRL_ALU(1)
    S_SHF_R_U32_I R15,R0,1,CTRL_ALU(6)
    S_ISETP_U32_I CMP_GE,P2,R14,2,CTRL_YLD(13)
    S_LOP3_I R20,R14,1,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I R26,R15,3,LOP3_AND,CTRL_ALU(4)
    S_SHL_I R20,R20,4,CTRL_ALU(6)
    S_IMAD_I R26,R26,3,R20,CTRL_ALU(1)
    S_LOP3_I R27,R0,1,LOP3_AND,CTRL_ALU(6)
    S_SHL_I R27,R27,2,CTRL_ALU(1)
    S_MOV_I R28,1,CTRL_ALU(1)
    S_MOV_I R31,0xbf600000,CTRL_ALU(1)
    ADDR R80,R4,R15,1
    ADDR R82,R4,R0,1
    ; Wave 0: issue scales (LDG.64), qh (LDG.U8), qs (LDG.U8) for blocks 0..3.
    %assign k 0
    %rep 4
        S_LDG_E_64 (64+2*k),R4,(56*k+48),CTRL_WR(0,1)
        S_LDG_E_U8 (72+k),R80,(56*k+32),CTRL_WR(0,1)
        %if k = 3
            S_LDG_E_U8 (76+k),R82,(56*k),CTRL_WR(0,2)
        %else
            S_LDG_E_U8 (76+k),R82,(56*k),CTRL_WR(0,1)
        %endif
        %assign k k+1
    %endrep
    S_NOP CTRL_WAIT(1,1)
    ; Decode blocks 0..3 and issue their 4 grid LUT loads on bar 1.
    %assign k 0
    %rep 4
        %assign u (32+4*k)
        S_SHF_R_U32_I R18,(64+2*k),12,CTRL_ALU(1)
        S_SHF_R_U32_I R19,(64+2*k),28,CTRL_ALU(1)
        S_SHF_R_U32_I R20,(65+2*k),12,CTRL_ALU(1)
        S_SHF_R_U32_I R21,(65+2*k),28,CTRL_ALU(6)
        S_LOP3_I R18,R18,15,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R20,R20,15,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R18,R19,16,R18,CTRL_ALU(1)
        S_IMAD_I R20,R21,16,R20,CTRL_ALU(6)
        S_IMAD_I R18,R20,256,R18,CTRL_ALU(1)
        S_MOV_R R19,(64+2*k),CTRL_ALU(1)
        S_MOV_R R19,(65+2*k),CTRL_ALU(6),PRED_P2
        S_SHF_R_U32_R R19,R19,R26,CTRL_ALU(6)
        S_LOP3_I R19,R19,7,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R19,R19,2,R28,CTRL_ALU(6)
        S_I2F_S32 R19,R19,CTRL_WR(3,4)
        S_F16_TO_F32_H0 R18,R18,CTRL_ALU(6)
        S_F32_TO_F16_PACK u,R18,R19,CTRL_WAIT(8,1)
        S_SHF_R_U32_R R17,(72+k),R27,CTRL_ALU(6)
        S_LOP3_I R20,R17,7,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I (u+1),R17,8,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R16,R20,256,(76+k),CTRL_ALU(1)
        S_IMAD_I (u+1),(u+1),0x60000,R31,CTRL_ALU(6)
        S_IMAD_WIDE_U32_I (84+2*k),R16,8,R24,CTRL_ALU(6)
        %if k = 3
            S_LDG_E_64 (u+2),(84+2*k),17536,CTRL_WR(1,2)
        %else
            S_LDG_E_64 (u+2),(84+2*k),17536,CTRL_WR(1,1)
        %endif
        %assign k k+1
    %endrep
    ; Wave 1: issue scales/qh/qs for blocks 4..7 while grid[0..3] are in flight.
    %assign k 0
    %rep 4
        %assign b (4+k)
        S_LDG_E_64 (64+2*k),R4,(56*b+48),CTRL_WR(0,1)
        S_LDG_E_U8 (72+k),R80,(56*b+32),CTRL_WR(0,1)
        %if k = 3
            S_LDG_E_U8 (76+k),R82,(56*b),CTRL_WR(0,2)
        %else
            S_LDG_E_U8 (76+k),R82,(56*b),CTRL_WR(0,1)
        %endif
        %assign k k+1
    %endrep
    ; Wait grid[0..3] and SWAR bytewise +1: {-1,0,+1} -> {0,1,2}.
    S_NOP CTRL_WAIT(2,1)
    %assign b 0
    %rep 4
        %assign u (32+4*b)
        S_LOP3_I R16,(u+2),0x7f7f7f7f,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R17,(u+2),0x80808080,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R18,(u+3),0x7f7f7f7f,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R19,(u+3),0x80808080,LOP3_AND,CTRL_ALU(6)
        S_IADD3_I R16,R16,0x01010101,RZ,CTRL_ALU(1)
        S_IADD3_I R18,R18,0x01010101,RZ,CTRL_ALU(6)
        S_LOP3_R (u+2),R16,R17,LOP3_XOR,CTRL_ALU(1)
        S_LOP3_R (u+3),R18,R19,LOP3_XOR,CTRL_ALU(1)
        %assign b b+1
    %endrep
    ; Wait wave 1 weights, decode blocks 4..7 and issue grid[4..7] on bar 1.
    S_NOP CTRL_WAIT(1,1)
    %assign k 0
    %rep 4
        %assign b (4+k)
        %assign u (32+4*b)
        S_SHF_R_U32_I R18,(64+2*k),12,CTRL_ALU(1)
        S_SHF_R_U32_I R19,(64+2*k),28,CTRL_ALU(1)
        S_SHF_R_U32_I R20,(65+2*k),12,CTRL_ALU(1)
        S_SHF_R_U32_I R21,(65+2*k),28,CTRL_ALU(6)
        S_LOP3_I R18,R18,15,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R20,R20,15,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R18,R19,16,R18,CTRL_ALU(1)
        S_IMAD_I R20,R21,16,R20,CTRL_ALU(6)
        S_IMAD_I R18,R20,256,R18,CTRL_ALU(1)
        S_MOV_R R19,(64+2*k),CTRL_ALU(1)
        S_MOV_R R19,(65+2*k),CTRL_ALU(6),PRED_P2
        S_SHF_R_U32_R R19,R19,R26,CTRL_ALU(6)
        S_LOP3_I R19,R19,7,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R19,R19,2,R28,CTRL_ALU(6)
        S_I2F_S32 R19,R19,CTRL_WR(3,4)
        S_F16_TO_F32_H0 R18,R18,CTRL_ALU(6)
        S_F32_TO_F16_PACK u,R18,R19,CTRL_WAIT(8,1)
        S_SHF_R_U32_R R17,(72+k),R27,CTRL_ALU(6)
        S_LOP3_I R20,R17,7,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I (u+1),R17,8,LOP3_AND,CTRL_ALU(6)
        S_IMAD_I R16,R20,256,(76+k),CTRL_ALU(1)
        S_IMAD_I (u+1),(u+1),0x60000,R31,CTRL_ALU(6)
        S_IMAD_WIDE_U32_I (84+2*k),R16,8,R24,CTRL_ALU(6)
        %if k = 3
            S_LDG_E_64 (u+2),(84+2*k),17536,CTRL_WR(1,2)
        %else
            S_LDG_E_64 (u+2),(84+2*k),17536,CTRL_WR(1,1)
        %endif
        %assign k k+1
    %endrep
    ; Overlap lane-0 predicate + slot[0] load with grid[4..7].
    ; P3 = 1 iff B in [2..8] (mul_mat_vec_q_moe 1-warp FFMA for b=4..7).
    ARG32 R16,10
    S_ISETP_U32_I CMP_NE,P3,R16,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P5,R0,0,CTRL_YLD(13)
    S_MOV_I R25,0x01010101,CTRL_ALU(1)
    S_LDG_E R2,R12,0,CTRL_WR(2,2)
    S_MOV_I R29,0,CTRL_WAIT(2,1)
    %assign b 4
    %rep 4
        %assign u (32+4*b)
        S_LOP3_I R16,(u+2),0x7f7f7f7f,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R17,(u+2),0x80808080,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R18,(u+3),0x7f7f7f7f,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R19,(u+3),0x80808080,LOP3_AND,CTRL_ALU(6)
        S_IADD3_I R16,R16,0x01010101,RZ,CTRL_ALU(1)
        S_IADD3_I R18,R18,0x01010101,RZ,CTRL_ALU(6)
        S_LOP3_R (u+2),R16,R17,LOP3_XOR,CTRL_ALU(1)
        S_LOP3_R (u+3),R18,R19,LOP3_XOR,CTRL_ALU(1)
        %assign b b+1
    %endrep
    S_NOP CTRL_WAIT(4,6)
.iq1m_tok:
    S_SHF_R_U32_I R14,R2,3,ALU
    ADDR R30,R6,R14,4096
    ADDR R10,R8,R2,2048
    S_LDG_E_128 R64,R30,0,CTRL_WR(4,1)
    S_IADD3_I R29,R29,1,RZ,ALU
    S_ISETP_U32_R CMP_LT,P4,R29,R3,CTRL_YLD(13)
    ADDR R16,R12,R29,4
    S_LDG_E R2,R16,0,CTRL_WR(1,2),PRED_P4
    %assign b 0
    %rep 8
        %assign u (32+4*b)
        %if (b & 1) = 0
            %assign xreg 64
            %assign xwait 16
            %assign nxreg 76
            %assign nxbar 5
        %else
            %assign xreg 76
            %assign xwait 32
            %assign nxreg 64
            %assign nxbar 4
        %endif
        %if b < 7
            S_LDG_E_128 nxreg,R30,(512*(b+1)),CTRL_WR(nxbar,1)
        %endif
        S_IDP4A_S8 R68,(u+2),xreg,RZ,CTRL_WAIT(xwait,1)
        S_IDP4A_S8 R69,R25,xreg,RZ,CTRL_ALU(4)
        S_IDP4A_S8 R68,(u+3),(xreg+1),R68,CTRL_ALU(1)
        S_IDP4A_S8 R69,R25,(xreg+1),R69,CTRL_ALU(5)
        TOFLOAT R69,R69
        S_FMUL_R R69,R69,(u+1),ALU
        S_SHFL_BFLY R70,R68,1,CTRL_WR(3,1)
        S_SHFL_BFLY R71,R69,1,CTRL_WR(3,2)
        S_IADD3_R R68,R68,R70,RZ,CTRL_WAIT(8,1)
        S_FADD_R R69,R69,R71,CTRL_ALU(4)
        TOFLOAT R68,R68
        S_F16_TO_F32_H0 R70,u,CTRL_ALU(1)
        S_F16_TO_F32_H1 R72,u,CTRL_ALU(4)
        S_FADD_R R68,R68,R69,CTRL_ALU(4)
        S_FMUL_R R68,R68,R70,CTRL_ALU(1)
        S_FMUL_R R72,R72,(xreg+2),CTRL_ALU(5)
        S_SHFL_BFLY R71,R68,2,CTRL_WR(3,2)
        S_FADD_R R68,R68,R71,CTRL_WAIT(8,4)
        %if b < 4
            S_FMUL_R (80+b),R68,R72,CTRL_ALU(4)
        %else
            S_FMUL_R R68,R68,R72,CTRL_ALU(4),PRED_NP3
            S_FADD_R (80+b-4),(80+b-4),R68,CTRL_ALU(4),PRED_NP3
            S_FFMA_R (80+b-4),R68,R72,(80+b-4),CTRL_ALU(4),PRED_P3
        %endif
        %assign b b+1
    %endrep
    ; Zero-SMEM bit-exact reduction matching the 32-lane SMEM REDUCE tree.
    S_FADD_R R80,R80,R82,CTRL_ALU(1)
    S_FADD_R R81,R81,R83,CTRL_ALU(4)
    S_FADD_R R20,R80,R81,CTRL_ALU(6)
    S_SHFL_BFLY R21,R20,16,CTRL_WR(0,2)
    S_FADD_R R20,R20,R21,CTRL_WAIT(1,6)
    S_SHFL_BFLY R21,R20,8,CTRL_WR(0,2)
    S_FADD_R R20,R20,R21,CTRL_WAIT(1,6)
    S_SHFL_BFLY R21,R20,4,CTRL_WR(0,2)
    S_FADD_R R20,R20,R21,CTRL_WAIT(1,6)
    S_STG_E R10,0,R20,CTRL_RD(2,2),PRED_P5
    S_NOP CTRL_WAIT(6,1)
    S_BRA .iq1m_tok,PRED_P4
    FINISH

; Helper for k_gsq_gu16_iq1m_hmma: dequantize even (2s) and odd (2s+1) 8-elem
; IQ1_M groups at lane columns (t, t+1) into two FP16 pairs %1 and %2.
; Inputs: %3 = W_blk ptr (64b), %4 = lsv (f32), R24 = s (0..15), R16:17 = iq_va + t.
; Clobbers R27..R36.
%macro IQ1M_HMMA_PAIR 4
    ADDR R30,%3,R24,2
    LOAD R27,R30,0,S_LDG_E_U16
    ADDR R30,%3,R24,1
    LOAD R28,R30,32,S_LDG_E_U8
    ; Even group 2*s -> %1
    S_LOP3_I R29,R27,255,LOP3_AND,ALU
    S_LOP3_I R32,R28,7,LOP3_AND,ALU
    S_IMAD_I R29,R32,256,R29,ALU
    S_LOP3_I R33,R28,8,LOP3_AND,ALU
    S_SHL_I R33,R33,28,ALU
    S_LOP3_I R33,R33,0x3e000000,LOP3_OR,ALU
    ADDR R30,R16,R29,8
    LOAD R34,R30,17536,S_LDG_E_U16
    S_IADD3_I R35,R34,1,RZ,ALU
    S_LOP3_I R35,R35,255,LOP3_AND,ALU
    S_IADD3_I R35,R35,-1,RZ,ALU
    S_SHF_R_U32_I R36,R34,8,ALU
    S_IADD3_I R36,R36,1,RZ,ALU
    S_LOP3_I R36,R36,255,LOP3_AND,ALU
    S_IADD3_I R36,R36,-1,RZ,ALU
    TOFLOAT R35,R35
    TOFLOAT R36,R36
    S_FADD_R R35,R35,R33,ALU
    S_FADD_R R36,R36,R33,ALU
    S_FMUL_R R35,R35,%4,ALU
    S_FMUL_R R36,R36,%4,ALU
    S_F32_TO_F16_PACK %1,R36,R35,WRITE0
    S_NOP READY
    ; Odd group 2*s+1 -> %2
    S_SHF_R_U32_I R29,R27,8,ALU
    S_SHF_R_U32_I R28,R28,4,ALU
    S_LOP3_I R32,R28,7,LOP3_AND,ALU
    S_IMAD_I R29,R32,256,R29,ALU
    S_LOP3_I R33,R28,8,LOP3_AND,ALU
    S_SHL_I R33,R33,28,ALU
    S_LOP3_I R33,R33,0x3e000000,LOP3_OR,ALU
    ADDR R30,R16,R29,8
    LOAD R34,R30,17536,S_LDG_E_U16
    S_IADD3_I R35,R34,1,RZ,ALU
    S_LOP3_I R35,R35,255,LOP3_AND,ALU
    S_IADD3_I R35,R35,-1,RZ,ALU
    S_SHF_R_U32_I R36,R34,8,ALU
    S_IADD3_I R36,R36,1,RZ,ALU
    S_LOP3_I R36,R36,255,LOP3_AND,ALU
    S_IADD3_I R36,R36,-1,RZ,ALU
    TOFLOAT R35,R35
    TOFLOAT R36,R36
    S_FADD_R R35,R35,R33,ALU
    S_FADD_R R36,R36,R33,ALU
    S_FMUL_R R35,R35,%4,ALU
    S_FMUL_R R36,R36,%4,ALU
    S_F32_TO_F16_PACK %2,R36,R35,WRITE0
    S_NOP READY
%endmacro

; Grouped IQ1_M Gate/Up GEMM for count > 8 (B in [9..16]):
; Exact HMMA.16816.F16 matching cuBLASLt CUBLAS_COMPUTE_16F:
;   9 <= count <= 12 -> 4 K-splits of 512 (32 steps of 16)
;  13 <= count <= 16 -> 5 K-splits of 448,448,448,448,256 (28 steps of 16)
; Grid: (8, batch*8, 2), Block: 128 (4 warps), Regs: 64 (max reg R55), Shmem: 1024.
KERNEL k_gsq_gu16_iq1m_hmma
    SPECIAL R2,SR_CTAID_Y
    PTR R10,3
    ADDR R10,R10,R2,4
    LOAD R3,R10,0
    S_LOP3_I R14,R3,255,LOP3_AND,ALU
    S_SHF_R_U32_I R3,R3,8,ALU
    S_ISETP_U32_I CMP_LE,P0,R3,8,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_TID_X
    SPECIAL R15,SR_CTAID_X
    S_SHF_R_U32_I R1,R1,5,ALU
    S_IMAD_I R15,R15,4,R1,ALU           ; tile = 4*CTAID_X + warp_id (0..31)
    S_SHF_R_U32_I R1,R0,2,ALU           ; g = 0..7
    S_LOP3_I R2,R0,3,LOP3_AND,ALU
    S_SHL_I R2,R2,1,ALU                 ; t = 0, 2, 4, 6
    S_SHL_I R15,R15,4,ALU               ; m0 = 16 * tile
    S_IADD3_R R18,R15,R1,RZ,ALU         ; m0 + g
    PTR R4,0                            ; W_gate
    PTR R8,2                            ; Y_gate
    SPECIAL R12,SR_CTAID_Z
    ; One 16-column tile per pair of z slices. Keep the full count
    ; for the split-K choice, not the number of slots in this tile.
    S_MOV_R R56,R3,ALU
    S_SHF_R_U32_I R57,R12,1,ALU
    S_LOP3_I R12,R12,1,LOP3_AND,ALU
    S_SHL_I R57,R57,4,ALU
    S_ISETP_U32_R CMP_GE,P0,R57,R3,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    S_IMAD_I R3,R57,-1,R3,ALU
    PTR R16,6                           ; W_up
    PTR R24,7                           ; Y_up
    S_ISETP_U32_I CMP_NE,P0,R12,0,CTRL_YLD(13)
    S_MOV_R R4,R16,CTRL_ALU(1),PRED_P0
    S_MOV_R R5,R17,CTRL_ALU(1),PRED_P0
    S_MOV_R R8,R24,CTRL_ALU(1),PRED_P0
    S_MOV_R R9,R25,ALU,PRED_P0
    ; W_row0 (R4:5) = W + exp*4096*56 + (m0+g)*8*56; W_row1 (R6:7) = W_row0 + 8*8*56
    ADDR R4,R4,R14,4096*56
    ADDR R4,R4,R18,8*56
    S_MOV_I R29,1,ALU
    S_IMAD_WIDE_U32_I R6,R29,3584,R4,ALU
    ; Y_base (R8:9) = Y + (m0+g)*4
    ADDR R8,R8,R18,4
    ; grid_base (R16:17) = iq_va + t
    PTR R16,5
    ADDR R16,R16,R2,1
    ; slot_ptr = slots + exp*pitch + first_column*4.
    PTR R24,4
    ARG32 R26,9
    S_IMAD_WIDE_U32_R R14,R14,R26,R24,ALU
    ADDR R14,R14,R57,4
    ; Guard both halves: a final tile can have only one real column.
    ADDR R24,R14,R1,4
    S_ISETP_U32_R CMP_LT,P4,R1,R3,CTRL_YLD(13)
    S_MOV_I R26,0,ALU
    S_LDG_E R26,R24,0,CTRL_WR(0,2),PRED_P4
    S_NOP READY
    S_IADD3_I R27,R1,8,RZ,ALU
    S_ISETP_U32_R CMP_LT,P5,R27,R3,CTRL_YLD(13)
    S_MOV_I R28,0,ALU
    S_LDG_E R28,R24,32,CTRL_WR(0,2),PRED_P5
    S_NOP READY
    S_SHF_R_U32_I R26,R26,3,ALU         ; tok_lo
    S_SHF_R_U32_I R28,R28,3,ALU         ; tok_hi
    PTR R10,8                           ; sx_norm
    PTR R12,8
    ADDR R10,R10,R26,8192
    ADDR R10,R10,R2,4
    ADDR R12,R12,R28,8192
    ADDR R12,R12,R2,4
    ; SM86 CUBLAS_COMPUTE_16F TN partitions for 512 x count x 2048.
    S_ISETP_U32_I CMP_GT,P0,R56,12,CTRL_YLD(13)
    S_MOV_I R20,32,ALU
    S_MOV_I R20,28,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,17,CTRL_YLD(13)
    S_MOV_I R20,16,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,62,CTRL_YLD(13)
    S_MOV_I R20,20,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,74,CTRL_YLD(13)
    S_MOV_I R20,32,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,113,CTRL_YLD(13)
    S_MOV_I R20,16,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,127,CTRL_YLD(13)
    S_MOV_I R20,24,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,143,CTRL_YLD(13)
    S_MOV_I R20,28,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,144,CTRL_YLD(13)
    S_MOV_I R20,44,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,293,CTRL_YLD(13)
    S_MOV_I R20,64,ALU,PRED_P0
    S_ISETP_U32_I CMP_GE,P0,R56,450,CTRL_YLD(13)
    S_MOV_I R20,32,ALU,PRED_P0
    S_MOV_R R19,R20,ALU                 ; rem
    S_MOV_I R21,1,ALU                   ; first_split
    S_MOV_I R18,0,ALU                   ; step = 0..127
    S_MOV_I R48,0,ALU
    S_MOV_I R49,0,ALU
    S_MOV_I R50,0,ALU
    S_MOV_I R51,0,ALU
    S_MOV_I R52,0,ALU
    S_MOV_I R53,0,ALU
    S_MOV_I R54,0,ALU
    S_MOV_I R55,0,ALU
.hmma_step:
    S_LOP3_I R24,R18,15,LOP3_AND,ALU    ; s = step & 15
    S_ISETP_U32_I CMP_NE,P0,R24,0,CTRL_YLD(13)
    S_BRA .hmma_have_d,PRED_P0
    ; Assemble block FP16 d for row0 (R22) and row1 (R23) once every 16 steps
    S_MOV_I R22,0,ALU
    S_MOV_I R23,0,ALU
    %assign k 0
    %rep 4
        LOAD R25,R4,(48+2*k),S_LDG_E_U16
        LOAD R26,R6,(48+2*k),S_LDG_E_U16
        S_SHF_R_U32_I R25,R25,12,ALU
        S_SHF_R_U32_I R26,R26,12,ALU
        S_IMAD_I R22,R25,(1 << (4*k)),R22,ALU
        S_IMAD_I R23,R26,(1 << (4*k)),R23,ALU
        %assign k k+1
    %endrep
    HALF R22,R22
    HALF R23,R23
.hmma_have_d:
    ; Compute lsv0 (R25) and lsv1 (R26) for pair s
    S_SHF_R_U32_I R27,R24,2,ALU         ; s >> 2 (0..3)
    S_LOP3_I R28,R24,3,LOP3_AND,ALU
    S_IMAD_I R28,R28,3,RZ,ALU           ; 3 * (s & 3)
    ADDR R30,R4,R27,2
    LOAD R25,R30,48,S_LDG_E_U16
    ADDR R30,R6,R27,2
    LOAD R26,R30,48,S_LDG_E_U16
    S_SHF_R_U32_R R25,R25,R28,ALU
    S_SHF_R_U32_R R26,R26,R28,ALU
    S_LOP3_I R25,R25,7,LOP3_AND,ALU
    S_LOP3_I R26,R26,7,LOP3_AND,ALU
    S_MOV_I R29,1,ALU
    S_IMAD_I R25,R25,2,R29,ALU
    S_IMAD_I R26,R26,2,R29,ALU
    TOFLOAT R25,R25
    TOFLOAT R26,R26
    S_FMUL_R R25,R22,R25,ALU
    S_FMUL_R R26,R23,R26,ALU
    ; Dequant A[0..3] = R40..R43
    IQ1M_HMMA_PAIR R40,R42,R4,R25
    IQ1M_HMMA_PAIR R41,R43,R6,R26
    ; Load X for B_lo (R44:45) and B_hi (R46:47)
    S_LDG_E_64 R32,R10,0,CTRL_WR(0,1)
    S_LDG_E_64 R34,R10,32,CTRL_WR(0,2)
    S_MOV_I R36,0,CTRL_ALU(1)
    S_MOV_I R37,0,CTRL_ALU(1)
    S_MOV_I R38,0,CTRL_ALU(1)
    S_MOV_I R39,0,CTRL_ALU(1)
    S_LDG_E_64 R36,R12,0,CTRL_WR(1,1),PRED_P5
    S_LDG_E_64 R38,R12,32,CTRL_WR(1,2),PRED_P5
    S_F32_TO_F16_PACK R44,R33,R32,CTRL_WR_WAIT(2,1,1)
    S_F32_TO_F16_PACK R45,R35,R34,CTRL_WR(3,1)
    S_F32_TO_F16_PACK R46,R37,R36,CTRL_WR_WAIT(4,2,1)
    S_F32_TO_F16_PACK R47,R39,R38,CTRL_WR(5,2)
    S_MOV_I R29,1,CTRL_WAIT(60,6)
    ADDR R10,R10,R29,64
    ADDR R12,R12,R29,64
    S_HMMA_16816_F16 R48,R40,R44,R48,CTRL_ALU(6)
    S_HMMA_16816_F16 R50,R40,R46,R50,CTRL_ALU(6)
    ; Advance W block pointers at s == 15
    S_ISETP_U32_I CMP_EQ,P0,R24,15,CTRL_YLD(13)
    S_IMAD_WIDE_U32_I R4,R29,56,R4,ALU,PRED_P0
    S_IMAD_WIDE_U32_I R6,R29,56,R6,ALU,PRED_P0
    ; Step & split-K check
    S_IADD3_I R18,R18,1,RZ,ALU
    S_IADD3_I R19,R19,-1,RZ,ALU
    S_ISETP_U32_I CMP_EQ,P0,R19,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P1,R18,128,CTRL_YLD(13)
    S_MOV_I R27,0,ALU
    S_MOV_I R27,1,ALU,PRED_P0
    S_MOV_I R27,1,ALU,PRED_P1
    S_ISETP_U32_I CMP_EQ,P0,R27,0,CTRL_YLD(13)
    S_BRA .hmma_step,PRED_P0
    ; Flush split into tot (R52..R55)
    S_NOP CTRL_ALU(6)
    S_ISETP_U32_I CMP_NE,P0,R21,0,CTRL_YLD(13)
    S_BRA .hmma_add_sp,PRED_NP0
    S_MOV_R R52,R48,ALU
    S_MOV_R R53,R49,ALU
    S_MOV_R R54,R50,ALU
    S_MOV_R R55,R51,ALU
    S_MOV_I R21,0,ALU
    S_BRA .hmma_clr_acc,PRED_PT
.hmma_add_sp:
    S_HADD2_R R52,R52,R48,CTRL_ALU(4)
    S_HADD2_R R53,R53,R49,CTRL_ALU(4)
    S_HADD2_R R54,R54,R50,CTRL_ALU(4)
    S_HADD2_R R55,R55,R51,CTRL_ALU(4)
.hmma_clr_acc:
    S_MOV_I R48,0,ALU
    S_MOV_I R49,0,ALU
    S_MOV_I R50,0,ALU
    S_MOV_I R51,0,ALU
    S_MOV_R R19,R20,ALU
    S_ISETP_U32_I CMP_LT,P0,R18,128,CTRL_YLD(13)
    S_BRA .hmma_step,PRED_P0
    ; Epilogue: store FP16->FP32 results for n = t, t+1 if present.
    ADDR R30,R14,R2,4
    S_IADD3_I R26,R2,1,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R2,R3,CTRL_YLD(13)
    S_ISETP_U32_R CMP_LT,P1,R26,R3,CTRL_YLD(13)
    S_MOV_I R24,0,ALU
    S_MOV_I R25,0,ALU
    S_LDG_E R24,R30,0,CTRL_WR(0,1),PRED_P0
    S_LDG_E R25,R30,4,CTRL_WR(0,2),PRED_P1
    S_NOP READY
    ADDR R30,R8,R24,2048
    ADDR R32,R8,R25,2048
    S_F16_TO_F32_H0 R34,R52,ALU
    S_F16_TO_F32_H1 R35,R52,ALU
    S_F16_TO_F32_H0 R36,R53,ALU
    S_F16_TO_F32_H1 R37,R53,ALU
    S_STG_E R30,0,R34,CTRL_RD(0,1),PRED_P0
    S_STG_E R30,32,R36,CTRL_RD(0,1),PRED_P0
    S_STG_E R32,0,R35,CTRL_RD(0,1),PRED_P1
    S_STG_E R32,32,R37,CTRL_RD(0,2),PRED_P1
    S_NOP READY
    ; n = 8 + t (predicated, zero divergence)
    S_IADD3_I R26,R2,8,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R26,R3,CTRL_YLD(13)
    ADDR R30,R14,R26,4
    S_MOV_I R24,0,ALU
    S_LDG_E R24,R30,0,CTRL_WR(0,2),PRED_P0
    S_NOP READY
    ADDR R30,R8,R24,2048
    S_F16_TO_F32_H0 R34,R54,ALU
    S_F16_TO_F32_H0 R36,R55,ALU
    S_STG_E R30,0,R34,CTRL_RD(1,2),PRED_P0
    S_STG_E R30,32,R36,CTRL_RD(1,2),PRED_P0
    S_NOP CTRL_WAIT(2,1)
    ; n = 8 + t + 1 (predicated, zero divergence)
    S_IADD3_I R26,R2,9,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R26,R3,CTRL_YLD(13)
    ADDR R30,R14,R26,4
    S_MOV_I R24,0,ALU
    S_LDG_E R24,R30,0,CTRL_WR(0,2),PRED_P0
    S_NOP READY
    ADDR R30,R8,R24,2048
    S_F16_TO_F32_H1 R35,R54,ALU
    S_F16_TO_F32_H1 R37,R55,ALU
    S_STG_E R30,0,R35,CTRL_RD(1,2),PRED_P0
    S_STG_E R30,32,R37,CTRL_RD(1,2),PRED_P0
    S_NOP CTRL_WAIT(2,1)
    FINISH

; Preserve the indexed kernel's increasing-rank FFMA order, rather than
; racing weighted partial sums through atomics.
KERNEL k_gsq_sum8
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    S_IMAD_I R1,R1,256,R0,ALU
    ADDR R4,R4,R2,65536
    ADDR R4,R4,R1,4
    ADDR R6,R6,R2,32
    ADDR R8,R8,R2,8192
    ADDR R8,R8,R1,4
    S_LDG_E_128 R12,R6,0,CTRL_WR(0,1)
    S_LDG_E_128 R16,R6,16,CTRL_WR(0,1)
    %assign i 0
    %rep 8
        S_LDG_E (R20+i),R4,i*8192,CTRL_WR(0,2)
        %assign i i+1
    %endrep
    S_NOP READY
    ; The fused production graph starts with a product, then uses FFMA.
    ; A graph callback between the multiply and sum disables this fusion.
    S_FMUL_R R10,R20,R12,CTRL_ALU(4)
    %assign i 1
    %rep 7
        S_FFMA_R R10,(R20+i),(R12+i),R10,CTRL_ALU(4)
        %assign i i+1
    %endrep
    PUT R8,0,R10
    FINISH

; Four 256-weight blocks per CTA. Expand a single projection into the
; reusable scatter buffer once per prefill, independent of token count.
; Each row is K int8 bytes followed by K/32 float scales. Preserve the
; signed six-bit multiplier and block d separate: both fit exactly in
; FP16. The outer scale belongs after the eight subblock dot products.
KERNEL k_gsq_xs_planar
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R11,4
    ARG32 R12,5
    S_IMAD_WIDE_U32_R R4,R2,R10,R4,ALU
    S_IMAD_WIDE_U32_R R6,R2,R11,R6,ALU
    S_IMAD_I R1,R1,128,R0,ALU
    S_SHF_R_U32_I R3,R1,5,ALU
    ADDR R4,R4,R3,136
    S_LOP3_I R13,R0,31,LOP3_AND,ALU
    ADDR R14,R4,R13,4
    S_LDG_E_64 R16,R4,0,CTRL_WR(0,1)
    S_LDG_E R18,R14,8,CTRL_WR(0,2)
    S_SHF_R_U32_I R19,R1,2,CTRL_ALU(1)
    S_LOP3_I R20,R0,3,LOP3_AND,CTRL_ALU(4)
    S_ISETP_U32_I CMP_EQ,P0,R20,0,CTRL_YLD(13)
    S_IMAD_I R21,R19,8,R20,CTRL_ALU(1)
    S_LOP3_I R22,R19,7,LOP3_AND,CTRL_ALU(4)
    ADDR R24,R6,R21,4
    ADDR R26,R6,R12,1
    ADDR R26,R26,R19,4
    S_NOP CTRL_WAIT(1,1)
    %assign h 0
    %rep 4
        S_SHF_R_U32_I (R28+h),R18,8*h,CTRL_ALU(1)
        %assign h h+1
    %endrep
    %assign h 0
    %rep 4
        S_LOP3_I (R28+h),(R28+h),255,LOP3_AND,CTRL_ALU(1)
        %assign h h+1
    %endrep
    %assign h 0
    %rep 4
        S_IMAD_WIDE_U32_I (R32+2*h),(R28+h),2,R8,CTRL_ALU(2)
        %assign h h+1
    %endrep
    S_LDG_E_U16 R40,R32,33920,CTRL_WR(1,1)
    S_LDG_E_U16 R41,R34,33920,CTRL_WR(1,1)
    S_LDG_E_U16 R42,R36,33920,CTRL_WR(1,1)
    S_LDG_E_U16 R43,R38,33920,CTRL_WR(1,2)
    S_SHL_I R28,R22,2,CTRL_ALU(1)
    S_SHL_I R29,R22,1,CTRL_ALU(1)
    S_F16_TO_F32_H0 R30,R16,CTRL_ALU(4)
    S_IADD3_I R29,R29,12,RZ,CTRL_ALU(1)
    S_SHF_R_U32_R R28,R17,R28,CTRL_ALU(4)
    S_SHF_R_U32_R R29,R16,R29,CTRL_ALU(4)
    S_LOP3_I R28,R28,15,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I R29,R29,48,LOP3_AND,CTRL_ALU(4)
    S_IADD3_I R28,R28,-32,R29,ALU
    TOFLOAT R28,R28
    S_F32_TO_F16_PACK R30,R30,R28,ALU
    S_STG_E R26,0,R30,CTRL_RD(2,1),PRED_P0
    S_PRMT_I R32,R40,0x5410,R41,CTRL_WAIT(2,1)
    S_PRMT_I R33,R42,0x5410,R43,CTRL_ALU(4)
    S_PRMT_I R34,R32,0x6420,R33,CTRL_ALU(1)
    S_PRMT_I R35,R32,0x7531,R33,CTRL_ALU(5)
    S_STG_E R24,0,R34,CTRL_RD(2,1)
    S_STG_E R24,16,R35,CTRL_RD(2,2)
    S_NOP CTRL_WAIT(4,1)
    FINISH
%endif

%macro IQ_DOT 2
    %assign %%gb_read 0
    %ifmacro GB_IQ_HEADER 1
        %assign %%gb_read (!%2 && (%1 = 16 || %1 = 17 || %1 = 18 || %1 = 22))
    %endif
    %if %1 = 21
        ; IQ3_S: eight values per lane, two adjacent low grid indices.
        ; Keep the five scale/index/sign addresses live until barrier 1.
        %define PACK_SIZE 110
        S_LDG_E_128 R40,R6,0,CTRL_WR(0,1)
        %if !%2
            S_LDG_E_128 R44,R6,16,CTRL_WR(0,1)
        %endif
        S_IMAD_WIDE_U32_I R22,R0,2,R4,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R32,R0,1,R4,CTRL_ALU(1)
        S_SHF_R_U32_I R30,R0,2,CTRL_ALU(1)
        S_SHF_R_U32_I R31,R0,3,CTRL_ALU(1)
        S_LDG_E_U16 R24,R4,0,CTRL_WR(1,2)
        S_LDG_E_U16 R27,R22,2,CTRL_WR(1,1)
        S_LDG_E_U8 R26,R32,74,CTRL_WR(1,1)
        S_IMAD_WIDE_U32_I R48,R30,1,R4,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R36,R31,1,R4,CTRL_ALU(1)
        S_LOP3_I R31,R0,3,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R30,R0,4,LOP3_AND,CTRL_ALU(4)
        S_LDG_E_U8 R29,R48,66,CTRL_WR(1,1)
        S_LDG_E_U8 R25,R36,106,CTRL_WR(1,1)
        S_SHL_I R31,R31,1,CTRL_ALU(4)
        S_MOV_I R37,1,CTRL_WAIT(2,1) ; R36:R37 address consumed
        S_SHF_R_U32_R R29,R29,R31,CTRL_ALU(1)
        S_SHF_R_U32_R R25,R25,R30,CTRL_ALU(1)
        S_SHF_R_U32_I R28,R27,8,CTRL_ALU(1)
        S_LOP3_I R27,R27,255,LOP3_AND,CTRL_ALU(3)
        S_LOP3_I R32,R29,1,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R33,R29,2,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R25,R25,15,LOP3_AND,CTRL_ALU(1)
        S_F16_TO_F32_H0 R24,R24,CTRL_ALU(3)
        S_IMAD_I R27,R32,256,R27,CTRL_ALU(1)
        S_IMAD_I R28,R33,128,R28,CTRL_ALU(1)
        S_MOV_I R36,0x4b000000,CTRL_ALU(4)
        S_IMAD_WIDE_U32_I R22,R27,4,R38,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R32,R28,4,R38,CTRL_ALU(1)
        %if %2
            S_IMAD_WIDE_U32_I R48,R26,8,R38,CTRL_ALU(6)
            S_LDG_E_64 R44,R48,34432,CTRL_WR(2,1)
        %endif
        S_IMAD_I R25,R25,2,R37,CTRL_ALU(4)
        S_LDG_E R34,R22,15488,CTRL_WR(2,1)
        S_LDG_E R35,R32,15488,CTRL_WR(2,1)
        %if %2
            S_I2F_S32 R25,R25,CTRL_WR(3,2)
            S_NOP CTRL_WAIT(13,1)
        %else
            S_I2F_S32 R25,R25,CTRL_ALU(6)
            S_FMUL_R R24,R24,R25,CTRL_ALU(6)
            S_NOP CTRL_WAIT(5,1)
        %endif
    %elif %%gb_read
        GB_IQ_HEADER %1
    %else
    LOAD R40,R6,0,S_LDG_E_128
    %if !%2
        LOAD R44,R6,16,S_LDG_E_128
    %endif
    S_SHF_R_U32_I R30,R0,2,ALU      ; 32-weight subblock
    S_LOP3_I R31,R0,3,LOP3_AND,ALU  ; group of eight within subblock
    %if %1 != 29
        LOAD R24,R4,0,S_LDG_E_U16
    %endif
    %if %1 = 16 || %1 = 18
        ; XXS: four sign codes and a four-bit scale packed into a u32.
        %if %1 = 16
            %define PACK_SIZE 66
            ADDR R22,R4,R30,8
            ADDR R32,R22,R31,1
            LOAD R27,R32,2,S_LDG_E_U8
            LOAD R26,R22,6,S_LDG_E_U16
            LOAD R25,R22,8,S_LDG_E_U16
        %else
            %define PACK_SIZE 98
            ADDR R22,R4,R30,4
            ADDR R32,R4,R0,2
            LOAD R27,R32,2,S_LDG_E_U8
            LOAD R28,R32,3,S_LDG_E_U8
            LOAD R26,R22,66,S_LDG_E_U16
            LOAD R25,R22,68,S_LDG_E_U16
        %endif
        S_IMAD_I R26,R25,65536,R26,ALU
        S_SHF_R_U32_I R25,R25,12,ALU
        S_IMAD_I R32,R31,7,RZ,ALU
        S_SHF_R_U32_R R26,R26,R32,ALU
        S_LOP3_I R26,R26,127,LOP3_AND,ALU
        ADDR R22,R38,R26,1
        LOAD R26,R22,0,S_LDG_E_U8
    %elif %1 = 17 || %1 = 22
        ; IQ2_XS/S share a scale per sixteen elements.
        ADDR R22,R4,R30,1
        %if %1 = 17
            %define PACK_SIZE 74
            LOAD R25,R22,66,S_LDG_E_U8
            ADDR R32,R4,R0,2
            LOAD R27,R32,2,S_LDG_E_U16
            S_SHF_R_U32_I R26,R27,9,ALU
            S_LOP3_I R27,R27,511,LOP3_AND,ALU
            ADDR R32,R38,R26,1
            LOAD R26,R32,0,S_LDG_E_U8
        %else
            %define PACK_SIZE 82
            LOAD R25,R22,74,S_LDG_E_U8
            LOAD R28,R22,66,S_LDG_E_U8
            ADDR R32,R4,R0,1
            LOAD R27,R32,2,S_LDG_E_U8
            LOAD R26,R32,34,S_LDG_E_U8
            S_SHL_I R32,R31,1,ALU
            S_SHF_R_U32_R R28,R28,R32,ALU
            S_LOP3_I R28,R28,3,LOP3_AND,ALU
            S_IMAD_I R27,R28,256,R27,ALU
        %endif
        S_LOP3_I R32,R31,2,LOP3_AND,ALU
        S_SHL_I R32,R32,1,ALU
        S_SHF_R_U32_R R25,R25,R32,ALU
        S_LOP3_I R25,R25,15,LOP3_AND,ALU
    %elif %1 = 29
        %define PACK_SIZE 56
        ; IQ1_M: top nibbles of the four scale words form d (fp16).
        S_MOV_I R24,0,ALU
        %assign i 0
        %rep 4
            LOAD R29,R4,48+2*i,S_LDG_E_U16
            S_SHF_R_U32_I R29,R29,12,ALU
            S_IMAD_I R24,R29,(1 << (4*i)),R24,ALU
            %assign i i+1
        %endrep
        S_SHF_R_U32_I R32,R0,3,ALU
        ADDR R22,R4,R32,2
        LOAD R25,R22,48,S_LDG_E_U16
        S_SHF_R_U32_I R32,R0,1,ALU
        S_LOP3_I R33,R32,3,LOP3_AND,ALU
        S_IMAD_I R33,R33,3,RZ,ALU
        S_SHF_R_U32_R R25,R25,R33,ALU
        S_LOP3_I R25,R25,7,LOP3_AND,ALU
        ADDR R22,R4,R32,1
        LOAD R29,R22,32,S_LDG_E_U8
        ADDR R22,R4,R0,1
        LOAD R27,R22,0,S_LDG_E_U8
        S_LOP3_I R32,R0,1,LOP3_AND,ALU
        S_SHL_I R32,R32,2,ALU
        S_SHF_R_U32_R R29,R29,R32,ALU
        S_LOP3_I R32,R29,7,LOP3_AND,ALU
        S_IMAD_I R27,R32,256,R27,ALU
        S_LOP3_I R26,R29,8,LOP3_AND,ALU
        S_SHL_I R26,R26,28,ALU
        S_LOP3_I R26,R26,0x3e000000,LOP3_OR,ALU ; signed 0.125
    %endif
    HALF R24,R24
    %if !%2
        S_MOV_I R32,1,ALU
        S_IMAD_I R25,R25,2,R32,ALU
        TOFLOAT R25,R25
        S_FMUL_R R24,R24,R25,ALU
        %if %1 = 16 || %1 = 17 || %1 = 22
            S_FMUL_I R24,R24,0x3e000000,ALU  ; (2s+1)/8
        %elif %1 = 18
            S_FMUL_I R24,R24,0x3e800000,ALU  ; (2s+1)/4
        %endif
    %endif
    %if %1 = 18
        ADDR R22,R38,R27,4
        ADDR R32,R38,R28,4
        LOAD R34,R22,14464
        LOAD R35,R32,14464
    %else
        ADDR R22,R38,R27,8
        %if %1 = 16
            LOAD R34,R22,128,S_LDG_E_64
        %elif %1 = 17
            LOAD R34,R22,2176,S_LDG_E_64
        %elif %1 = 22
            LOAD R34,R22,6272,S_LDG_E_64
        %else
            LOAD R34,R22,17536,S_LDG_E_64
        %endif
    %endif
    %if %2
        S_IMAD_WIDE_U32_I R48,R26,8,R38,CTRL_ALU(6)
        LOAD R44,R48,34432,S_LDG_E_64
    %else
        S_MOV_I R36,0x4b000000,ALU
    %endif
    %endif
    %if %2
        ; Match llama.cpp vecdotq.cuh MMVQ (exact DP4A + truncating signed int div).
        S_LOP3_R R34,R34,R44,LOP3_XOR,CTRL_ALU(1)
        S_LOP3_R R35,R35,R45,LOP3_XOR,CTRL_ALU(1)
        S_LOP3_I R44,R44,0x01010101,LOP3_AND,CTRL_ALU(1)
        S_LOP3_I R45,R45,0x01010101,LOP3_AND,CTRL_ALU(6)
        S_IADD3_R R34,R34,R44,RZ,CTRL_ALU(1)
        S_IADD3_R R35,R35,R45,RZ,CTRL_ALU(6)
        S_IDP4A_S8 R27,R34,R40,RZ,CTRL_ALU(6)
        S_IDP4A_S8 R27,R35,R41,R27,CTRL_ALU(6)
        %if %1 = 16
            ; IQ2_XXS: sumi = (sumi * (2*ls + 1)) / 8
            S_SHFL_BFLY R28,R27,2,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_SHFL_BFLY R28,R27,1,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_MOV_I R32,1,CTRL_ALU(6)
            S_IMAD_I R25,R25,2,R32,CTRL_ALU(6)
            S_IMAD_R R27,R27,R25,RZ,CTRL_ALU(6)
            S_I2F_S32 R28,R27,CTRL_ALU(6)
            S_FMUL_I R28,R28,0x3e000000,CTRL_ALU(6)
            S_F2I_S32_RN R28,R28,(CTRL_WR(3,2) | 0xc000)
            S_I2F_S32 R28,R28,CTRL_WAIT(8,6)
        %elif %1 = 18
            ; IQ3_XXS: sumi = (ls*sumi + sumi/2) / 2
            S_SHFL_BFLY R28,R27,2,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_SHFL_BFLY R28,R27,1,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_I2F_S32 R28,R27,CTRL_ALU(6)
            S_FMUL_I R28,R28,0x3f000000,CTRL_ALU(6)
            S_F2I_S32_RN R28,R28,(CTRL_WR(3,2) | 0xc000)
            S_IMAD_R R27,R27,R25,R28,CTRL_WAIT(8,6)
            S_I2F_S32 R28,R27,CTRL_ALU(6)
            S_FMUL_I R28,R28,0x3f000000,CTRL_ALU(6)
            S_F2I_S32_RN R28,R28,(CTRL_WR(3,2) | 0xc000)
            S_I2F_S32 R28,R28,CTRL_WAIT(8,6)
        %elif %1 = 17 || %1 = 22
            ; IQ2_XS / IQ2_S: sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2) / 4
            S_SHFL_BFLY R28,R27,1,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_IMAD_R R32,R27,R25,RZ,CTRL_ALU(6)
            S_SHFL_BFLY R28,R27,2,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,6)
            S_SHFL_BFLY R28,R32,2,CTRL_WR(3,2)
            S_IADD3_R R32,R32,R28,RZ,CTRL_WAIT(8,6)
            S_I2F_S32 R28,R27,CTRL_ALU(6)
            S_FMUL_I R28,R28,0x3f000000,CTRL_ALU(6)
            S_F2I_S32_RN R28,R28,(CTRL_WR(3,2) | 0xc000)
            S_IADD3_R R27,R32,R28,RZ,CTRL_WAIT(8,6)
            S_I2F_S32 R28,R27,CTRL_ALU(6)
            S_FMUL_I R28,R28,0x3e800000,CTRL_ALU(6)
            S_F2I_S32_RN R28,R28,(CTRL_WR(3,2) | 0xc000)
            S_I2F_S32 R28,R28,CTRL_WAIT(8,6)
        %else
            S_SHFL_BFLY R28,R27,2,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,4)
            S_SHFL_BFLY R28,R27,1,CTRL_WR(3,2)
            S_IADD3_R R27,R27,R28,RZ,CTRL_WAIT(8,4)
            S_I2F_S32 R28,R27,CTRL_WR(3,2)
            S_FMUL_R R28,R28,R25,CTRL_WAIT(8,6)
        %endif
        ; Stage (val_s, d_x_s) at 80 B/block and d_w[b] at +640 B (matches %%sum!).
        S_SHF_R_U32_I R30,R19,8,CTRL_ALU(6)
        S_SHF_R_U32_I R31,R19,6,CTRL_ALU(6)
        S_IMAD_I R30,R30,80,R60,CTRL_ALU(6)
        S_IADD3_R R26,R59,R31,RZ,CTRL_ALU(6)
        S_MOV_R R29,R42,CTRL_ALU(6)
        S_STS_64 R30,0,R28,CTRL_RD(3,1),PRED_P1
        S_STS R26,640,R24,CTRL_RD(3,2),PRED_P2
        S_NOP CTRL_WAIT(8,1)
    %elif %1 = 29
        %assign i 0
        %rep 8
            S_SHF_R_U32_I R27,(R34+i/4),8*(i&3),ALU
            ; Sign-extend the ternary code (-1,0,+1) before adding delta.
            S_IADD3_I R27,R27,1,RZ,ALU
            S_LOP3_I R27,R27,255,LOP3_AND,ALU
            S_IADD3_I R27,R27,-1,RZ,ALU
            TOFLOAT R27,R27
            S_FADD_R R27,R27,R26,ALU
            S_FMUL_R R27,R27,R24,ALU
            S_FFMA_R R20,R27,(R40+i),R20,ALU
            %assign i i+1
        %endrep
    %else
        ; PRMT drops an unsigned code into the low byte of 2^23. Subtraction
        ; is exact. Fold the sign bit with (A & B) XOR C. Keep the eight
        ; FFMAs in original order, including across 256-value boundaries.
        %assign j 0
        %rep 2
            %assign i 0
            %rep 4
                S_PRMT_I (R27+i),(R34+j),0x7650+i,R36,CTRL_ALU(1)
                ; Reuse address registers R21:22 and R48:49 (R24 is d).
                S_SHL_I (R21+i+25*(i/2)),R26,31-4*j-i,CTRL_ALU(1)
                %assign i i+1
            %endrep
            %assign i 0
            %rep 4
                S_FADD_I (R27+i),(R27+i),0xcb000000,CTRL_ALU(2)
                %assign i i+1
            %endrep
            %assign i 0
            %rep 4
                S_LOP3_3I (R27+i),(R21+i+25*(i/2)),0x80000000,(R27+i),0x6a,CTRL_ALU(2)
                %assign i i+1
            %endrep
            %assign i 0
            %rep 4
                S_FMUL_R (R27+i),(R27+i),R24,CTRL_ALU(2)
                %assign i i+1
            %endrep
            %assign i 0
            %rep 4
                S_FFMA_R R20,(R27+i),(R40+4*j+i),R20,CTRL_ALU(4)
                %assign i i+1
            %endrep
            %assign j j+1
        %endrep
    %endif
%endmacro
