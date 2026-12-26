%include "main.asm"
section .bss
alignb 16
packed_rope: resd TREE_N*256
solo_rope: resd 256
section .rodata
depths: db 0,1,2,1,2,3,0,1,2,3,4,1,3,4,5
section .text
global check_tree_rope
; Compare each uploaded row to a separate decode at its logical position.
check_tree_rope:
    mov byte [tree_mode],1
    mov byte [is_qwen4],1
    mov byte [q4_has_indexer],1
    mov qword [dim],2048
    mov qword [hdim],256
    mov qword [max_seq],2051
    cmp qword [rsp],1
    je .check
%ifdef GSQ_MMQ
    mov byte [gsq_iq],1
%else
    inc qword [max_seq]
%endif
.check:
    call tree_check_shape
%ifndef SASS_SM120
    call check_tree_projections
%endif
    mov edi,rope_freq
    mov ecx,128
    mov eax,0x3e800000
.freq:
    stosd
    add eax,0x1000
    loop .freq
    xor ecx,ecx
.depth:
    movzx eax,byte [depths+rcx]
    mov edx,ecx
    shl edx,6
    mov [tree_paths+rdx],eax
    inc ecx
    cmp ecx,TREE_N
    jb .depth
    mov qword [rope_dim],64
.width:
    call precompute_rope_cache
    mov r12d,ROPE_CACHE_N-6
.position:
    mov [position],r12
    mov qword [batch],TREE_N
    mov qword [rope_va],packed_rope
    mov byte [tree_live],1
    call compute_rope_angles
    mov byte [tree_live],0
    mov qword [batch],1
    mov qword [rope_va],solo_rope
    xor r13d,r13d
    mov r14d,packed_rope
.row:
    movzx eax,byte [depths+r13]
    add rax,r12
    mov [position],rax
    call compute_rope_angles
    mov rsi,r14
    mov edi,solo_rope
    mov rcx,[rope_dim]
    repe cmpsd
    jne usage_error
    mov r14,rsi
    inc r13d
    cmp r13d,TREE_N
    jb .row
    add r12d,3
    cmp r12d,ROPE_CACHE_N+3
    jbe .position
    cmp qword [rope_dim],256
    mov qword [rope_dim],256
    jne .width
    jmp success

; A tree projection must use the same reduction as a single decode row.
; Compare the actual program addresses in the emitted Ampere QMDs.
%ifndef SASS_SM120
check_tree_projections:
    mov qword [program],sass_begin
    mov byte [use_imma],1
    mov dword [tensor_index+tensor.k],2048
    mov dword [tensor_index+tensor.n],2048
    mov qword [tensor_index+tensor.imma],0x100000
    ; Odd widths use decode rows. Even widths use pairs of verify rows.
    mov ebp,3
.width:
    mov r15d,formats
.format:
    movzx eax,byte [r15]
    mov [tensor_index+tensor.type],eax
    mov byte [tree_live],0
    mov byte [mtp_verify_snap],0
    mov qword [batch],1
    test ebp,1
    jnz .reference
    mov byte [mtp_verify_snap],1
    mov qword [batch],2
.reference:
    call .emit
    mov r14d,eax
    mov byte [tree_live],1
    mov byte [mtp_verify_snap],1
    mov [batch],rbp
    call .emit
    cmp r14d,eax
    jne .fail
    inc r15
    cmp r15,formats_end
    jb .format
    inc ebp
    cmp ebp,TREE_N
    jbe .width
    mov byte [tree_live],0
    mov byte [mtp_verify_snap],0
    ret
.emit:
    mov qword [pending],0
    mov qword [decode_q_input],0
    mov edi,tensor_index
    mov esi,0x200000
    mov edx,0x300000
    xor ecx,ecx
    xor r8d,r8d
    xor r9d,r9d
    call emit_fast_gemv
    mov rax,[pending]
    shl rax,10
    mov eax,[qmd_host+rax-1024+48*4]
    ret
.fail:
    movzx edi,byte [r15]
    mov eax,60
    syscall
section .rodata
formats: db 8,12,13,14,30
formats_end:
%endif
