; Run the host decoder with scripted GPU results.
%undef MTP_K
%ifndef SASS_SM120
%define INDEXED_MTP 1
%endif
%imacro call 1
%ifidni %1,run_static_pool
    call fake_pool
%elifidni %1,run_decode_pool
    call fake_single
%elifidni %1,mtp_run_block40
    call check_bridge
%elifidni %1,emit_vram_copy
    mov [copy_src],rsi
    mov [copy_dst],rdi
%elifidni %1,compute_rope_angles
%elifidni %1,flush_graph
%else
    call %1
%endif
%endmacro
%include "main.asm"
%unimacro call 1

section .bss
state: resd 32
ids: resd 4
copy_src: resq 1
copy_dst: resq 1
proposal: resd 1
prediction: resd 1
drafts: resd 1
verifies: resd 1
singles: resd 1
bridges: resd 1
restored: resd 1
catchups: resd 1

section .text
%macro check 2
    mov edi,__LINE__
    cmp %1,%2
    jne fail
%endmacro

fake_pool:
    cmp edi,20
    je .target
    jb .draft
    mov [restored],edi
    ret
.draft:
    mov eax,[mtp_pos]
    check dword [state+4],eax
    inc dword [drafts]
    mov eax,[proposal]
    mov [state+32],eax
    ret
.target:
    inc dword [verifies]
    check dword [state+8],2
    mov eax,[position]
    check dword [state+4],eax
%ifdef INDEXED_MTP
    inc eax
    check dword [state+0x44],eax
%endif
    mov eax,[proposal]
    check dword [ids+4],eax
    mov eax,[prediction]
    mov [state+32],eax
    mov dword [state+36],11
    ret

fake_single:
    inc dword [singles]
    check dword [state+8],1
    mov eax,[prediction]
    mov [state+12],eax
    ret

check_bridge:
    mov rax,rdi
%ifdef INDEXED_MTP
    cmp rax,[s_mtp_R_snap]
    jne .scalar
    dec rcx
    check rcx,[mtp_pos]
    check edx,1
    mov eax,[proposal]
    check dword [rsi],eax
    check r8d,0
    inc dword [catchups]
    ret
.scalar:
%endif
    check rax,[s_mtp_R_last]
    check rcx,[mtp_pos]
    check edx,1
    check dword [rsi],7
    check r8d,0
    inc dword [bridges]
    ret

%macro step 3
    mov dword [proposal],%1
    mov dword [prediction],%2
    mov edi,7
    call decode_step_and_head
    check eax,%2
    check dword [verifies],%3
    mov rax,[mtp_pos]
    inc rax
    sub eax,[mtp_q_tail]
    add eax,[mtp_q_head]
    check rax,[position]
%endmacro

global test_start
test_start:
    mov byte [is_qwen4],1
    mov byte [mtp_ready],1
%ifdef INDEXED_MTP
    mov byte [q4_has_indexer],1
    mov byte [mtp_requested],1
    mov qword [s_mtp_R_snap],400
%endif
    mov qword [vocab],100
    mov dword [tok_end],99
    mov qword [state_va],state
%ifdef SASS_SM120
    mov qword [ctrl],state+12-0x300c
%endif
    mov qword [token_ids_va],ids
    mov qword [sR],100
    mov qword [s_mtp_R_last],200
    mov qword [s_mtp_R_next],300
    mov qword [hc_dim],1
    mov qword [max_seq],4096
    mov qword [position],1
    mov byte [mtp_has_R],1
    mov qword [mtp_draft_pool0],10
    mov qword [mtp_verify_pool],20
    mov qword [mtp_rst_pools],30
    mov qword [mtp_rst_pools+8],31

    ; Sustained rejection, two pauses and a successful probe.
    %assign round 1
    %rep 16
        step 10,19,round
        %assign round round+1
    %endrep
    check dword [restored],30
    %rep 4
        step 10,19,16
    %endrep
    check dword [drafts],16
    check dword [bridges],4
    check dword [singles],4
    step 10,19,17
    %rep 4
        step 10,19,17
    %endrep
    step 10,10,18
    check dword [restored],31
    mov edi,10
    call decode_step_and_head
    check eax,11
    check dword [drafts],18
    check dword [bridges],8
    step 10,19,19
    step 10,19,20

    ; The draft predicts EOS, but the trunk continues. Never queue a token.
    step 99,23,20
    check dword [drafts],21
    check dword [singles],9
    check dword [bridges],8
    check qword [copy_src],100
    check qword [copy_dst],200
    check qword [head_in],200
    check byte [mtp_has_R],1
    step 10,19,21
    step 10,19,22
    step 10,19,23
    call mtp_sync_before_forward
    step 99,99,23
    check dword [drafts],25
    check dword [singles],10
    check dword [bridges],8
    check qword [mtp_skipped],8
    check qword [mtp_end_checks],2
    check qword [mtp_draft_rounds],23
    check qword [mtp_draft_acc],1
    call mtp_policy_reset
    check qword [mtp_skipped],0
    check qword [mtp_end_checks],0

%ifdef INDEXED_MTP
    check dword [catchups],1
    mov qword [position],2050
    mov qword [mtp_pos],2049
    mov byte [dec_long],1
    mov byte [mtp_draft_long],1
    mov byte [mtp_verify_long],1
    mov byte [mtp_verify_sparse],1
    step 10,19,23
    check dword [singles],11
    step 10,10,24
    check dword [catchups],2
    check dword [mtp_q_tail],1
    call mtp_sync_before_forward
    check qword [position],2052
    check qword [mtp_pos],2051
    check qword [copy_src],400
    check dword [mtp_q_tail],0
    mov byte [mtp_draft_sparse],1
    step 10,19,25
    check dword [restored],30
    check qword [mtp_draft_acc],2

    ; The caller replaces the queued 10 with 7. Roll back before drafting.
    step 10,10,26
    check dword [mtp_q_tail],1
    step 10,19,27
    check qword [position],2055
    check qword [mtp_pos],2054
    check dword [mtp_q_tail],0
    check qword [mtp_draft_acc],3
%endif

    ; A fresh sequence alternates short bursts of rejection and recovery.
    call mtp_sync_before_forward
    mov qword [mtp_draft_acc],0
    mov qword [mtp_draft_rounds],0
    mov dword [verifies],0
    %assign round 1
    %rep 4
        %rep 4
            step 10,19,round
            %assign round round+1
        %endrep
        %rep 4
            step 10,10,round
            mov edi,10
            call decode_step_and_head
            check eax,11
            %assign round round+1
        %endrep
    %endrep
    check qword [mtp_draft_acc],16
    check qword [mtp_draft_rounds],32
    check qword [mtp_skipped],0

    ; At exactly 1/4 acceptance keep drafting. Below it the next miss pauses.
    %rep 33
        step 10,19,round
        %assign round round+1
    %endrep
    step 10,19,65
    check qword [mtp_skipped],1

    call mtp_sync_before_forward
    mov dword [drafts],0
    mov dword [singles],0
    mov byte [mtp_ready],0
    mov edi,7
    call decode_step_and_head
    check eax,19
    check dword [drafts],0
    check dword [singles],1
    xor edi,edi
    mov eax,60
    syscall
fail:
    or edi,1
    mov eax,60
    syscall
