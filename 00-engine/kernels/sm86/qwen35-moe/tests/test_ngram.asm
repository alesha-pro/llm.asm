bits 64
%define SPEC_NGRAM
%imacro call 1
%ifidni %1,run_static_pool
    call fake_pool
%elifidni %1,run_decode_pool
    mov eax,[single_prediction]
    mov [fake_state+12],eax
%elifidni %1,build_mtp_verify_graph
    cmp qword [position],STRIPE_POSITION
    setae byte [mtp_verify_long]
%elifidni %1,gg_open
%elifidni %1,graph_init
    mov qword [nlayer],40
%elifidni %1,tokenizer_init
%elifidni %1,device_init
%elifidni %1,graph_alloc
    mov qword [nlayer],1
%elifidni %1,compute_rope_angles
%elifidni %1,stream_to_gpu
%elifidni %1,emit_forward_layers
%elifidni %1,emit_vram_copy
%elifidni %1,flush_graph
%else
    call %1
%endif
%endmacro
%imacro jmp 1
%ifidni %1,gpu_dma_copy
    ret
%else
    jmp %1
%endif
%endmacro
%include "main.asm"
%unimacro jmp 1
%unimacro call 1

section .bss
fake_state: resd 32
tokens: resd 32
restore_slot: resd 1
section .data
prompt: dd 1,2,3,4,51,52,53,1,2,3,4,41,42,43,1,2,3
prompt_n equ ($-prompt)/4
prediction: dd 41,42,43,44
single_prediction: dd 99
section .text
fake_pool:
    cmp edi,100
    jne .restore
    mov rax,[prediction]
    mov [fake_state+32],rax
    mov rax,[prediction+8]
    mov [fake_state+40],rax
    ret
.restore:
    mov [restore_slot],edi
    ret

%macro expect 2
    cmp %1,%2
    je %%ok
    mov edi,__LINE__
    jmp exit_test
%%ok:
%endmacro
%macro step 2
    mov edi,%1
    call decode_step_and_head
    expect eax,%2
%endmacro

global test_start
test_start:
    mov byte [is_qwen4],1
    mov byte [mtp_graphs_ready],1
    mov qword [vocab],262144
    mov qword [max_seq],65536
    mov qword [ctrl],fake_state-0x3000
    mov qword [state_va],fake_state
    mov qword [token_ids_va],tokens
    mov qword [mtp_verify_pool],100
    mov qword [mtp_rst_pools+8],1
    mov qword [mtp_rst_pools+16],2
    mov qword [mtp_rst_pools+24],3
    mov qword [nlayer],1
    mov qword [ple_table_base],fake_state
    mov edi,ple_vocab
    mov ecx,16
    mov eax,1
    rep stosq

    cmp qword [rsp],1
    ja _start                       ; CLI checks use the real option parser

    mov qword [nlayer],40
    mov byte [mtp_ready],1
    call ngram_init
    expect byte [verify_ready],1
    expect byte [ngram_mode],0
    mov byte [mtp_ready],0
    call ngram_init
    expect byte [verify_ready],0
    mov byte [ngram_mode],1
    call ngram_init
    expect byte [verify_ready],1
    mov qword [nlayer],1

    ; The newest complete prompt continuation wins across prefill chunks.
    mov qword [prefill_limit],5
    mov esi,prompt
    mov edx,prompt_n
    call prefill_ids
    step 4,41
    expect dword [tokens],4
    expect dword [tokens+4],41
    expect dword [restore_slot],MTP_K
    expect qword [position],prompt_n+1
    expect dword [sample_history+4*(prompt_n+1)],0
    step 41,42
%if MTP_K >= 2
    step 42,43
%endif
%if MTP_K >= 3
    step 43,44
%endif
    expect qword [mtp_draft_rounds],1
    expect qword [mtp_draft_acc],MTP_K
    expect qword [position],prompt_n+1+MTP_K
    expect dword [sample_history+4*(prompt_n+MTP_K)],40+MTP_K
    expect qword [mtp_pos],0

    ; Three matching tokens alone must not launch verification.
    step 90,99
    step 1,99
    step 2,99
    step 3,99
    expect qword [ngram_single],4
    step 4,41
    expect dword [mtp_q_tail],MTP_K
    step 80,99
    expect dword [ple_prev],4
    expect dword [ple_prev+4],80
    expect dword [mtp_q_tail],0

    ; Replay a generated-only continuation, partially accepted for K > 1.
    step 91,99
    step 92,99
    step 93,99
    step 94,99
    step 41,99
    step 55,99
    step 56,99
    step 91,99
    step 92,99
    step 93,99
    step 94,41
    expect dword [tokens+4],41
    expect dword [restore_slot],1
    expect dword [mtp_q_tail],1
    expect dword [ple_prev+4],41
    mov esi,prompt
    mov edx,1
    call forward
    expect dword [mtp_q_tail],0
    expect dword [ple_prev],94
    expect dword [ple_prev+4],1

    ; A wrong prediction suppresses even exact matches for eight inputs.
    call clear_state
    expect qword [mtp_draft_rounds],0
    expect qword [ngram_single],0
%rep 3+MTP_K
    step 262143,99
%endrep
    step 262143,41
    expect dword [tokens+4*MTP_K],262143
    expect dword [restore_slot],0
%rep 8
    step 262143,99
%endrep
    expect qword [mtp_draft_rounds],1
    step 262143,41
    expect qword [mtp_draft_rounds],2

    ; A reset discards the old match and cooldown. Test capacity at both edges.
    call clear_state
    mov esi,prompt
    mov edx,prompt_n
    call forward
    mov qword [max_seq],prompt_n+1+MTP_K
    step 4,99
    call clear_state
    mov esi,prompt
    mov edx,prompt_n
    call forward
    mov qword [max_seq],prompt_n+2+MTP_K
    step 4,41

    call clear_state
    mov qword [max_seq],65536
    mov esi,prompt
    mov edx,prompt_n
    call forward
    mov dword [temperature],0x3f800000
    step 4,99
    mov dword [temperature],0
    expect qword [mtp_draft_rounds],0

    ; Sustained repetition through the long-context transition and a reset.
    call clear_state
    mov qword [ple_table_base],0
    mov edi,prediction
    mov ecx,4
    mov eax,41
    rep stosd
    mov r15d,2048
%rep 3+MTP_K
    step 41,99
%endrep
    mov dword [single_prediction],41
.long:
    step 41,41
    cmp [position],r15
    jb .long
    mov dword [single_prediction],99
%ifdef SASS_SM120
%assign singles 3+MTP_K+((STRIPE_POSITION-3-MTP_K) % (MTP_K+1))
%else
%assign singles 3+MTP_K
%endif
    expect qword [ngram_single],singles
    expect qword [mtp_draft_rounds],(2048-singles+MTP_K)/(MTP_K+1)
    call clear_state
    step 10,99
    step 11,99
    step 12,99
    step 41,99
    step 41,99
    step 41,99
    step 41,99

    ; Different four-token suffixes sharing one hash slot still miss.
    call clear_state
    step 0,99
    step 2,99
    step 3,99
    step 4,99
    step 1,99
    step 2,99
    step 131075,99
    step 4,99
    xor edi,edi
exit_test:
    mov eax,60
    syscall
