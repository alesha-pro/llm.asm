; Shared GGML Q2_K unpacking for the lab tiles and Qwen3.5 MATVEC.
; A block has sixteen (scale,min) nibbles, two 32-byte code planes
; with four 2-bit slices each, then the FP16 multipliers d and dmin.
%define Q2K_BYTES 84
%macro Q2K_READ 4             ; load op, destination, base, byte offset
    %1 %2,%3,%4,CTRL_WR(0,2)
    S_NOP CTRL_WAIT(1,8)
%endmacro

%macro Q2K_HEADER 4           ; d, dmin, block, row offset
    Q2K_READ S_LDG_E_U16,%1,%3,(%4)+80
    Q2K_READ S_LDG_E_U16,%2,%3,(%4)+82
%endmacro

%macro Q2K_SCALE 4            ; scale, minimum, scale base, group byte offset
    Q2K_READ S_LDG_E_U8,%1,%3,%4
    S_SHF_R_U32_I %2,%1,4,CTRL_ALU(8)
    S_LOP3_I %2,%2,15,LOP3_AND,CTRL_ALU(8)
    S_LOP3_I %1,%1,15,LOP3_AND,CTRL_ALU(8)
%endmacro

; Each lane reads either one byte (MATVEC) or two adjacent bytes (lab).
; The base already includes the lane's offset within the group.
%macro Q2K_CODES 4-5 2        ; dst, base, group of 16, row offset, byte count
    %assign %%offset ((%4)+16+32*((%3)/8)+16*((%3)&1))
    %if %5 = 2
        Q2K_READ S_LDG_E_U16,%1,%2,%%offset
        %assign %%mask 0x0303
    %elif %5 = 1
        Q2K_READ S_LDG_E_U8,%1,%2,%%offset
        %assign %%mask 3
    %else
        %error invalid Q2_K lane width
    %endif
    S_SHF_R_U32_I %1,%1,2*(((%3)/2)&3),CTRL_ALU(8)
    S_LOP3_I %1,%1,%%mask,LOP3_AND,CTRL_ALU(8)
%endmacro
