extern k_gemm_q6_k_q8_1_b2

section .bss
alignb 8
batch_cut: resq 2
batch_winner: resq 2
batch_head_pool: resq 1
batch_head_tail: resq 1
%ifdef Q4_BATCH_TRACE
batch_traced: resb 1
section .rodata
batch_msg: db 'Q4_BATCH_HEAD k_gemm_q6_k_q8_1_b2 completed batch=2',10
batch_msg_len equ $-batch_msg
%endif

section .text
; The first 2 MiB of the 4 MiB logits allocation fit two rows at max vocab.
; Keep the two HC outputs above them, outside scratch reused by the peer.
%define BATCH_INPUT (2<<20)
%ifdef Q4_BATCH_BODY
bake_batch_body:
    mov eax,[slot_current]
    push rax
    xor edi,edi
    call slot_select
    mov rax,[batch_head_pool]
    mov [target_pool],rax
    mov qword [pending],0
    mov dword [body_q5],0
    mov dword [body_q8],0
    mov dword [body_q6],0
    mov byte [body_baking],1
    mov qword [batch],1
    mov rdi,[state_va]
    call emit_forward_layers
    mov rdi,[sR]
    mov rsi,[out_hc_norm]
    mov rdx,[out_hc_down]
    mov rcx,[out_hc_up]
    xor r8d,r8d
    mov r9,[logits]
    add r9,BATCH_INPUT
    call emit_hc_read
    mov byte [body_baking],0
    mov qword [batch],1
    pop rdi
    call slot_select
    cmp dword [body_q5],60
    jne bad_shape
    cmp dword [body_q8],70
    jne bad_shape
    cmp dword [body_q6],80
    jne bad_shape
    jmp bake_batch_head.quantize
%endif
emit_slot_head_input:
    mov eax,[slot_current]
    imul rax,[dim]
    mov r9,[logits]
    lea r9,[r9+rax*4+BATCH_INPUT]
    push r9
    call emit_hc_read
    mov ecx,[slot_current]
    mov rax,[pending]
    dec rax
    shl rax,10
    add rax,[dec_pool]
    mov [batch_cut+rcx*8],rax
    mov rax,[state_va]
    add rax,12
    mov [batch_winner+rcx*8],rax
    pop rsi
    ret

; Quantize the two rows together. Q8_1 blocks never straddle a row.
bake_batch_head:
%ifdef Q4_BATCH_BODY
    call body_supported
    test eax,eax
    jz .head_only
    ; Both slots must finish staging (and any geometry rebuild) before
    ; baking this graph. launch_ex caps the host image at 4096 QMDs.
    mov edi,4<<20
    mov esi,2|8|16
    call alloc_checked
    mov [batch_head_pool],rax
    mov byte [body_enabled],1
    ret
.head_only:
%endif
    mov edi,6*1024
    mov esi,2|8|16
    call alloc_checked
    mov [batch_head_pool],rax
    mov [target_pool],rax
    mov qword [pending],0
%ifdef Q4_BATCH_BODY
.quantize:
%endif
    mov qword [decode_q_input],0
    mov rdi,[logits]
    add rdi,BATCH_INPUT
    mov ecx,[dim]
    add ecx,ecx
    call emit_decode_quant
    mov qword [decode_q_input],0
    ARG64_AT 0x00,[logits]
    WEIGHT_VA 0x08,[lm_head]
    ARG64_AT 0x10,[imma_q]
    ARG32_AT 0x18,[vocab]
    ARG32_AT 0x1c,[dim]
    mov rcx,[lm_head]
    ARG32_AT 0x20,[rcx+tensor.row]
    mov dword [args+0x24],0
    ARG64_AT 0x28,[imma_sc]
    mov esi,[vocab]
    add esi,3
    shr esi,2
    OP_EX k_gemm_q6_k_q8_1_b2,rsi,128,56,1024
    mov rdi,[batch_winner]
    call emit_argmax_at
    mov rdi,[batch_winner+8]
    mov rsi,[vocab]
    shl rsi,2
    add rsi,[logits]
    call emit_argmax_from
    mov rdi,[batch_head_pool]
    call bake_static_pool
    dec rax
    shl rax,10
    add rax,[batch_head_pool]
    mov [batch_head_tail],rax
    mov rax,[qmd_pool]
    mov [target_pool],rax
    ret

; Both normal HC tails already have DEP0 enabled. Splice before either
; single-row quantizer, then restore the adjacent successors after the fence.
submit_batch_head:
%ifdef Q4_BATCH_BODY
    cmp byte [body_enabled],0
    je .head_only
    cmp qword [batch_head_tail],0
    jne .ready
    call bake_batch_body
.ready:
    mov rdi,[batch_head_pool]
    jmp .submit
.head_only:
%endif
    mov ecx,[slot_current]
    mov rdx,[batch_cut+rcx*8]
    xor ecx,1
    mov rcx,[batch_cut+rcx*8]
    mov rax,[dec_pool]
    shr rax,8
    mov [rcx+QMD_DEP0_PTR_OFF],eax
    mov rax,[batch_head_pool]
    shr rax,8
    mov [rdx+QMD_DEP0_PTR_OFF],eax
%ifdef Q4_BATCH_BODY
.submit:
%endif
    mov rax,[batch_head_tail]
    mov rsi,[sequence]
    mov [rax+104],rsi
    sfence
    mov byte [dec_inv_all],1
    call submit_decode_and_wait
%ifdef Q4_BATCH_BODY
    cmp byte [body_enabled],0
    jne .completed
%endif
    mov edx,2
.restore:
    mov rcx,[batch_cut+rdx*8-8]
    lea rax,[rcx+1024]
    shr rax,8
    mov [rcx+QMD_DEP0_PTR_OFF],eax
    dec edx
    jnz .restore
%ifdef Q4_BATCH_BODY
.completed:
%endif
%ifdef Q4_BATCH_TRACE
    cmp byte [batch_traced],0
    jne .done
    mov byte [batch_traced],1
%ifdef Q4_BATCH_BODY
    cmp byte [body_enabled],0
    je .trace_head
    mov edi,2
    mov esi,body_msg
    mov edx,body_msg_len
    call sys_write_all
.trace_head:
%endif
    mov edi,2
    mov esi,batch_msg
    mov edx,batch_msg_len
    call sys_write_all
.done:
%endif
    ret
