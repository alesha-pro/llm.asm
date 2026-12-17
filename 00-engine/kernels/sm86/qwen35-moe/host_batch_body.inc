; The paired graph is baked in slot order, independent of scheduler order.
; The first two rows of the existing CHUNK buffers hold the two activations.
extern k_gemm_q5k_decode_b2, k_gemm_q8_dp4a_b2
section .bss
body_enabled: resb 1
body_baking: resb 1
body_stripes: resb 2
body_q5: resd 1
body_q8: resd 1
body_q6: resd 1
%ifdef Q4_BATCH_TRACE
section .rodata
body_msg: db 'Q4_BATCH_BODY completed batch=2 layers=40 q5k=60 q8_dp4a=70 q6k=80',10
body_msg_len equ $-body_msg
%endif
section .text

; Restrict the new path to the 35B-A3B trunk. graph_init has already
; checked projection shapes. Other layouts retain head-only pairing.
body_supported:
    ; The paired Q5 kernel takes FP32, unlike the default solo k_mv_q5kg
    ; which first rounds activations to Q8_1. Never switch arithmetic
    ; when a peer joins. Keep head pairing unless both paths use FP32.
    cmp byte [kq_gemm_off],0
    je .no
    cmp qword [nlayer],40
    jne .no
    cmp qword [nlinear],30
    jne .no
    cmp qword [dim],2048
    jne .no
    cmp qword [hc_lr],256
    jne .no
    cmp qword [valuewidth],4096
    jne .no
    cmp qword [qwidth],4096
    jne .no
    cmp qword [experts],256
    jne .no
    mov rdx,[out_hc_down]
    cmp dword [rdx+tensor.type],8
    jne .no
    mov rdx,[out_hc_up]
    cmp dword [rdx+tensor.type],8
    jne .no
    mov ecx,layers
%macro BODY_WEIGHT 2-3 0
    mov rdx,[rcx+%1]
    cmp dword [rdx+tensor.type],%2
    jne .no
%if %3
    cmp qword [rdx+tensor.imma],0
    je .no
%endif
%endmacro
.layer:
    BODY_WEIGHT HC_AD,8
    BODY_WEIGHT HC_FD,8
    BODY_WEIGHT HC_AU,14
    BODY_WEIGHT HC_FU,14
    cmp qword [rcx+QKV],0
    je .full
    BODY_WEIGHT QKV,13
    BODY_WEIGHT Z,13
    ; Separate planar gates would add two DP4A launches per GDN layer.
    ; Only the non-planar slices fit this graph's launch budget.
    BODY_WEIGHT ALPHA,8
    cmp qword [rdx+tensor.imma],0
    jne .no
    BODY_WEIGHT BETA,8
    cmp qword [rdx+tensor.imma],0
    jne .no
    BODY_WEIGHT SO,8,1
    jmp .next
.full:
    BODY_WEIGHT WQ,8,1
    BODY_WEIGHT WK,8,1
    BODY_WEIGHT WV,8,1
    BODY_WEIGHT WO,8,1
.next:
    add rcx,320
    cmp rcx,layers+40*320
    jb .layer
    mov eax,1
    ret
.no:
    xor eax,eax
    ret
%unmacro BODY_WEIGHT 2-3

; Enter the existing one-token stateful sections twice. Emit slot 1 first:
; after caching V, the long attention path overwrites sv with stripe scratch.
; Slot 0's V must still be intact when slot 1 does this.
%macro BODY_OFFSET 3
    mov rax,[%3]
    shl rax,2
    %1 [%2],rax
%endmacro
%macro BODY_ROWS 2
%ifidni %1,ple
    BODY_OFFSET %2,sR,hc_dim
%elifidni %1,gdn
    BODY_OFFSET %2,sqkv,convwidth
    BODY_OFFSET %2,sa,hvalue
    %2 [sb],rax
    BODY_OFFSET %2,sz,valuewidth
    %2 [snorm],rax
%elifidni %1,attn
    BODY_OFFSET %2,sqkv,qwidth
    %2 [sqkv],rax               ; Q and gate
    %2 [snorm],rax
    BODY_OFFSET %2,sk,kvwidth
    %2 [sv],rax
%elifidni %1,ffn
    BODY_OFFSET %2,sR,hc_dim
    BODY_OFFSET %2,sx_norm,dim
    %2 qword [s_hc_inj],16
%endif
%endmacro

%macro BODY_SPLIT 1
    cmp byte [body_baking],0
    je %%done
    mov qword [batch],1
    mov edi,1
    call slot_select
    BODY_ROWS %1,add
%%done:
%endmacro

%macro BODY_JOIN 2
    cmp byte [body_baking],0
    je %%done
    cmp dword [slot_current],0
    je %%both
    BODY_ROWS %1,sub
    xor edi,edi
    call slot_select
%ifidni %1,ffn
    ; Both rows write sgate at the same address, with different values.
    mov qword [decode_q_input],0
%endif
    jmp %2
%%both:
    mov qword [batch],2
%%done:
%endmacro

body_embed_peer:
    mov edi,1
    call slot_select
    push qword [sx]
    mov rax,[dim]
    shl rax,2
    add [sx],rax
    mov rdi,[state_va]
    call emit_embed
    pop qword [sx]
    mov qword [batch],2
    xor edi,edi
    jmp slot_select

; Same inputs as emit_fast_gemv. These sites are plain Y = X W^T.
; Keep unpacked Q8 (HC down/inject, alpha/beta) on the grid-Y path.
emit_body_projection:
    cmp dword [rdi+tensor.type],13
    je .q5
    cmp dword [rdi+tensor.type],14
    je .quant
    cmp qword [rdi+tensor.imma],0
    je emit_fast_gemv.normal
.quant:
    push rdi
    push rdx
    mov ecx,[rdi+tensor.k]
    add ecx,ecx
    mov rdi,rsi
    call emit_decode_quant
    pop rdx
    pop rdi
    cmp dword [rdi+tensor.type],14
    je .q6
    ARG64_AT 0x00,[rdi+tensor.imma]
    ARG64_AT 0x70,[imma_q]
    ARG64_AT 0x78,[imma_sc]
    mov r8d,k_gemm_q8_dp4a_b2
    inc dword [body_q8]
    jmp .launch
.q5:
    WEIGHT_VA 0x00,rdi
    mov [args+0x08],rsi
    mov r8d,k_gemm_q5k_decode_b2
    inc dword [body_q5]
.launch:
    mov [args+0x10],rdx
    ARG32_AT 0x18,[rdi+tensor.n]
    ARG32_AT 0x1c,[rdi+tensor.k]
    ARG32_AT 0x20,[rdi+tensor.row]
    mov dword [args+0x24],0
    mov dword [grid_y],1
    cmp r8d,k_gemm_q8_dp4a_b2
    jne .one_grid
    mov dword [grid_y],2
.one_grid:
    mov dword [grid_z],1
    mov esi,[rdi+tensor.n]
    add esi,3
    shr esi,2
    ; Paired Q5 reaches R61. Leave the SM86 QMD margin.
    OP_EX r8d,rsi,128,72,1024
    ret
.q6:
    mov [args],rdx
    WEIGHT_VA 0x08,rdi
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[rdi+tensor.n]
    ARG32_AT 0x1c,[rdi+tensor.k]
    ARG32_AT 0x20,[rdi+tensor.row]
    mov dword [args+0x24],0
    ARG64_AT 0x28,[imma_sc]
    mov esi,[rdi+tensor.n]
    add esi,3
    shr esi,2
    OP_EX k_gemm_q6_k_q8_1_b2,rsi,128,56,1024
    inc dword [body_q6]
    ret
