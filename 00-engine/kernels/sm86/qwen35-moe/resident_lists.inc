; Split 262144 possible IDs across 512 warps, 16 candidates per lane.
; Complement of the host total-order key: smaller wins, then lower ID.
KERNEL k_rank_lists
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    S_MOV_C0 R8,0x170,ALU
    S_MOV_C0 R9,0x174,ALU
    S_IMAD_I R2,R1,32,R0,ALU
    ADDR R6,R6,R1,8
    ; The 16 planes are 64 KiB apart. Keep the lane address live while
    ; four independent loads fly, then wait once before consuming the keys.
    S_IMAD_WIDE_U32_I R12,R2,4,R4,ALU
    S_MOV_I R3,16384,ALU
    %assign i 0
    %rep 4
        %rep 4
            S_IMAD_I R10,R3,i,R2,ALU
            S_ISETP_U32_R CMP_LT,P0,R10,R8,CTRL_YLD(13)
            S_MOV_I (24+i),-1,ALU
            S_LDG_E (24+i),R12,(i*65536),CTRL_WR(0,4),PRED_P0
            %assign i i+1
        %endrep
        S_NOP CTRL_WAIT(1,1)
        %assign i i-4
        %rep 4
            S_ISETP_U32_I CMP_LT,P1,(24+i),0x80000000,CTRL_YLD(13)
            S_LOP3_I (24+i),(24+i),0x7fffffff,LOP3_XOR,ALU,PRED_P1
            %assign i i+1
        %endrep
    %endrep
    S_MOV_I R15,0,ALU
    S_ISETP_U32_I CMP_EQ,P4,R0,0,CTRL_YLD(13)
.next:
    S_MOV_R R16,R24,ALU
    %assign i 1
    %rep 15
        S_IMIN_U32_R R16,R16,(24+i),ALU
        %assign i i+1
    %endrep
    REDUCE R16,R18,S_IMIN_U32_R
    S_MOV_I R17,-1,ALU
    %assign i 15
    %rep 16
        S_ISETP_U32_R CMP_EQ,P0,R16,(24+i),CTRL_YLD(13)
        S_IMAD_I R17,R3,i,R2,ALU,PRED_P0
        %assign i i-1
    %endrep
    REDUCE R17,R18,S_IMIN_U32_R
    S_IMAD_WIDE_U32_I R20,R15,4096,R6,ALU
    S_STG_E_64 R20,0,R16,CTRL_RD(2,1),PRED_P4
    %assign i 0
    %rep 16
        S_IMAD_I R10,R3,i,R2,ALU
        S_ISETP_U32_R CMP_EQ,P0,R10,R17,CTRL_YLD(13)
        S_MOV_I (24+i),-1,ALU,PRED_P0
        %assign i i+1
    %endrep
    S_IADD3_I R15,R15,1,RZ,CTRL_WAIT(4,6)
    S_ISETP_U32_R CMP_LT,P0,R15,R9,CTRL_YLD(13)
    S_BRA .next,PRED_P0,CTRL_ALU(5)
    FINISH

; Each warp merges 32 sorted lists. The last warp sees 16 lists twice.
; Only lane zero writes. Each lane advances its own input cursor.
%macro MERGE_LISTS 1
    SPECIAL R0,SR_TID_X
    PTR R4,0
    PTR R6,1
    S_MOV_C0 R9,0x174,ALU            ; k
%if %1 = 512
    SPECIAL R1,SR_CTAID_X
    S_IMAD_I R2,R1,32,R0,ALU
    ADDR R6,R6,R1,8
%else
    S_LOP3_I R2,R0,15,LOP3_AND,ALU
%endif
    ADDR R20,R4,R2,8
    S_ISETP_U32_I CMP_EQ,P5,R0,0,CTRL_YLD(13)
    S_MOV_I R11,0,ALU
    S_MOV_I R18,0,ALU
%%merge:
    S_IMAD_WIDE_U32_I R24,R18,(%1*8),R20,ALU
    S_LDG_E_64 R12,R24,0,CTRL_WR(0,4)
    S_MOV_R R14,R12,READY
    REDUCE R14,R16,S_IMIN_U32_R
    S_ISETP_U32_R CMP_EQ,P0,R14,R12,CTRL_YLD(13)
    S_MOV_I R15,-1,ALU
    S_MOV_R R15,R13,ALU,PRED_P0
    REDUCE R15,R16,S_IMIN_U32_R
%if %1 = 512
    S_IMAD_WIDE_U32_I R16,R11,128,R6,ALU
    S_STG_E_64 R16,0,R14,CTRL_RD(2,4),PRED_P5
%else
    S_IMAD_WIDE_U32_I R16,R11,8,R6,ALU
    S_STG_E_64 R16,0,R14,CTRL_RD(2,4),PRED_P5
%endif
    S_ISETP_U32_R CMP_EQ,P0,R15,R13,CTRL_WAIT_YLD(4,13)
    S_IADD3_I R18,R18,1,RZ,ALU,PRED_P0
    S_IADD3_I R11,R11,1,RZ,ALU
    S_ISETP_U32_R CMP_LT,P0,R11,R9,CTRL_YLD(13)
    S_BRA %%merge,PRED_P0,CTRL_ALU(5)
%endmacro

KERNEL k_merge_lists
    MERGE_LISTS 512
    FINISH

KERNEL k_final_list
    MERGE_LISTS 16
    FINISH
