; Probe the actual indexed expert kernels on every layer of a GSQ or Qwen3.5 IQ2 trunk.
; No attention, learned routing, PLE or language head is exercised here.
%define _start engine_start
%include "main.asm"
%undef _start
section .rodata
probe_ids: dd 0,1,2,3,127,128,254,255
probe_scale: dd 0.015625
section .bss
alignb 8
probe_header: resq 5
section .text
global _start
_start:
    cmp qword [rsp],3
    jne usage_error
    mov qword [max_seq],64
    mov byte [mtp_disabled],1
    mov rdi,[rsp+16]
    call gg_open
    call graph_init
    cmp qword [nlayer],40
    jne bad_shape
    cmp qword [dim],2048
    jne bad_shape
    cmp qword [ffwidth],512
    jne bad_shape
    cmp qword [experts],256
    jne bad_shape
    cmp qword [topk],8
    jne bad_shape
    cmp byte [is_qwen4],1
%ifdef GSQ_GROUP_TEST
    jne bad_shape
%elifdef GSQ_TEST_LAYOUTS
    jne bad_shape
%else
    je .geometry
    ; This probe feeds FP32 activations without PLE. Reject other
    ; layouts before upload (the reference expects these IQ types).
    lea rdx,[layers]
    mov rcx,[nlayer]
.iq2:
    mov rax,[rdx+EG]
    cmp dword [rax+tensor.type],16
    jne bad_shape
    mov rax,[rdx+EU]
    cmp dword [rax+tensor.type],16
    jne bad_shape
    mov rax,[rdx+ED]
    cmp dword [rax+tensor.type],22
    jne bad_shape
    add rdx,320
    loop .iq2
.geometry:
%endif
    mov rdi,[rsp+24]
    call number
    cmp eax,64
    jae usage_error
    mov edi,eax
    call device_init
    mov rax,[qmd_pool]
    mov [target_pool],rax
%ifdef GSQ_GROUP_TEST
%include "tests/gsq_group.inc"
%else
    ; Upload staging is idle. Reuse its BAR window for the input and output.
    mov rdi,[stage]
    mov [sids],rdi
    lea rsi,[probe_ids]
    mov ecx,8
    rep movsd
    mov [sprob],rdi
    mov eax,0x3e000000
    mov ecx,8
    rep stosd
    mov [sx_norm],rdi
    xor ecx,ecx
.input:
    imul eax,ecx,17
    and eax,127
    sub eax,63
    cvtsi2ss xmm0,eax
    mulss xmm0,[probe_scale]
    movss [rdi+rcx*4],xmm0
    inc ecx
    cmp ecx,2048
    jb .input
    sfence
    add rdi,2048*4
    mov [sup],rdi
    add rdi,4096*4
    mov [sx],rdi
%ifdef GSQ_MMQ
    add rdi,2048*4
    mov [s_moe_out],rdi
    mov qword [batch],1
%ifdef GSQ_TEST_LAYOUTS
    ; Force each grouped GU row decoder on the same eight expert IDs
    ; and MMVQ half scales as the independent CPU comparison.
    add rdi,32768
    mov [s_sorted_tok],rdi
    add rdi,1024
    mov [s_sorted_slot],rdi
    add rdi,16384
    mov [sgate],rdi
%endif
%endif
    lea r13,[layers]
    xor r12d,r12d
.layer:
    mov rax,[data_base]
    sub rax,[file_base]
    %assign slot 0
    %rep 3
        mov rdx,[r13+EG+slot*8]
        mov rcx,[rdx+tensor.offset]
        add rcx,rax
        mov [probe_header+slot*8],rcx
        %assign slot slot+1
    %endrep
    mov rdx,[r13+EG]
    mov rcx,[r13+EU]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne bad_shape
    mov [probe_header+24],rax
    mov rdx,[r13+ED]
    mov eax,[rdx+tensor.type]
    mov [probe_header+32],rax
    mov rax,[rcx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
%ifdef GSQ_MMQ
%ifdef GSQ_TEST_LAYOUTS
    mov eax,[probe_header+24]
    sub eax,16
    cmp eax,6
    ja .regular
    cmp dword [gsq_gu_table+rax*4],0
    je .regular
    call gsq_bucket
    call gsq_group_gu
    jmp .down
.regular:
%endif
    mov rdx,[r13+EG]
    mov rsi,[sx_norm]
    mov ecx,2048
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+EG],r10,[sup],[topk],1,1,expert_gate_up_types
.down:
    ARG 10,[sprob]
    mov rdx,[r13+ED]
    mov rsi,[sup]
    mov ecx,4096
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+ED],r10,[sx],[topk],[topk],1,expert_down_types
%else
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
    ARG 10,[sprob]
    GEMV [r13+ED],[sup],[sx],[topk],[topk],1,expert_down_types
%endif
    call flush_graph
    mov edi,1
    lea rsi,[probe_header]
    mov edx,40
    call sys_write_all
    mov edi,1
    mov rsi,[sup]
    mov edx,(4096+2048)*4
    call sys_write_all
    add r13,320
    inc r12
    cmp r12,40
    jb .layer
    jmp success
%endif
