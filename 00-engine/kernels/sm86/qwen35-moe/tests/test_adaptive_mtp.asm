; Exercise host decode, verifier shape, rollback and timing without a GPU.
%imacro call 1
%ifidni %1,run_static_pool
    call fake_pool
%elifidni %1,sys_clock_ns
    mov rax,[ticks]
%elifidni %1,emit_forward_layers
    inc dword [bakes]
%elifidni %1,emit_vram_copy
    mov [copy_src],rsi
%elifidni %1,emit_embed
    call check_bridge
%elifidni %1,emit_rmsnorm
%elifidni %1,emit_hc_norm4
%elifidni %1,launch_ex
    call check_kv
%elifidni %1,emit_hc_read
%elifidni %1,emit_fast_gemv
%elifidni %1,emit_argmax_from
%elifidni %1,bake_static_pool
    mov eax,1
%elifidni %1,build_mtp_draft_graphs
    cmp qword [mtp_pos],STRIPE_POSITION
    setae byte [mtp_draft_long]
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
ticks: resq 1
copy_src: resq 1
cost: resq 1
bakes: resd 1
bridges: resd 1
restored: resd 1
hits: resd 1
section .text
%macro check 2
    mov edi,__LINE__
    cmp %1,%2
    jne fail
%endmacro

check_bridge:
    mov rax,rdi
    check rax,ids+4
    check r12,[s_mtp_R_snap]
    check r14,[batch]
    check r14d,[mtp_width]
    check byte [mtp_kv_only],1
    lea rax,[r14*4+100]
    check rax,[copy_src]
    ret

check_kv:
    cmp edi,k_mtp_pack_eh
    je .done
    mov eax,edi
    check eax,k_qk_norm_rope_kv
    check esi,8
    check dword [args+0x50],0
    check dword [args+0x54],4
    mov eax,[mtp_width]
    check dword [grid_y],eax
    inc dword [bridges]
.done:
    ret

fake_pool:
    cmp edi,20
    je .target
    jb .draft
    mov [restored],edi
    ret
.draft:
    mov [state+32],edi
    ret
.target:
    mov eax,[mtp_width]
    inc eax
    check dword [state+8],eax
    check dword [ids+4],10
    cmp eax,3
    jne .one
    check dword [ids+8],11
.one:
    mov dword [state+32],10
    mov dword [state+36],11
    mov dword [state+40],12
    mov eax,[hits]
    mov dword [state+32+rax*4],19
    mov rax,[cost]
    add [ticks],rax
    ret

; Accepted, expected rollback pool (0 for none), simulated round ns.
%macro round 3
    mov dword [restored],0
    mov dword [hits],%1
    mov qword [cost],%3
    mov edi,7
    call mtp_decode_step_and_head
    check dword [restored],%2
    check dword [mtp_q_tail],%1
    %rep %1
        mov edi,eax
        call mtp_decode_step_and_head
    %endrep
    check eax,19
    mov rax,[mtp_pos]
    inc rax
    check rax,[position]
%endmacro

%macro rounds 4
    mov ebp,%1
%%again:
    round %2,%3,%4
    dec ebp
    jnz %%again
%endmacro
global test_start
test_start:
    mov byte [is_qwen4],1
    mov qword [nhead],16
    mov qword [nkv],4
    mov qword [hdim],256
    mov qword [layers+QN],state
    mov qword [layers+KN],state
    mov qword [state_va],state
    mov qword [token_ids_va],ids
    mov qword [sR],100
    mov qword [s_mtp_R_snap],200
    mov qword [hc_dim],1
    mov qword [max_seq],4096
    mov qword [position],1
    mov byte [mtp_has_R],1
    mov qword [mtp_draft_pool0],10
    mov qword [mtp_draft_pool1],11
    mov qword [mtp_verify_pool],20
    mov qword [mtp_rst_pools],30
    mov qword [mtp_rst_pools+8],31
    call mtp_policy_reset
    mov qword [ple_prev],12345
    call build_mtp_graphs
    check qword [ple_prev],12345
    ; Poor acceptance suppresses probes. Then establish 100 ns/token.
    rounds 16,0,30,100
    check dword [mtp_width],1
    rounds 16,1,0,200
    check dword [mtp_width],2
    ; A perfect hit rate can still be too slow.
    rounds 4,2,0,360
    check dword [mtp_width],1
    check qword [mtp_proposals],40
    check qword [mtp_draft_acc],24
    check dword [bakes],2
    rounds 128,1,0,200
    check dword [mtp_width],1
    rounds 16,1,0,200
    check dword [mtp_width],2
    ; 4% faster is insufficient for entry.
    rounds 8,2,0,288
    check dword [mtp_width],1

    call mtp_policy_reset
    check qword [mtp_proposals],0
    rounds 16,1,0,200
    ; Exactly 5% faster, including misses and partial rollback.
    round 0,30,95
    round 1,31,190
    check dword [ple_prev],7
    check dword [ple_prev+4],10
    rounds 6,2,0,285
    check dword [mtp_width],2
    rounds 8,2,0,306
    check dword [mtp_width],2
    rounds 8,2,0,309
    check dword [mtp_width],1
    check qword [mtp_proposals],64

    ; Cross attention geometry while wide. A new K=1 baseline is needed.
    call mtp_policy_reset
    mov qword [position],STRIPE_POSITION-32
    mov qword [mtp_pos],STRIPE_POSITION-33
    rounds 16,1,0,200
    check dword [mtp_width],2
    round 1,0,200
    check byte [mtp_verify_long],1
    check dword [mtp_width],1
    rounds 15,1,0,200
    check dword [mtp_width],2

    ; A forward after one queued hit rolls back to slot 1. The two
    ; speculative rows must not contribute a completed cost sample.
    mov dword [hits],2
    mov edi,7
    call mtp_decode_step_and_head
    check eax,10
    mov edi,eax
    call mtp_decode_step_and_head
    check eax,11
    check dword [mtp_window_rounds],0
    call mtp_sync_before_forward
    check qword [copy_src],204
    check dword [ple_prev],7
    check dword [ple_prev+4],10
    check dword [mtp_q_tail],0
    check dword [mtp_width],1
    check qword [mtp_proposals],34
    round 1,0,200
    check dword [mtp_baked_width],1

    ; 2048 committed tokens with a persistent K=2 loss: only seven
    ; four-round probes, with 128 K=1 rounds of backoff between probes.
    call mtp_policy_reset
    mov qword [position],1024
    mov qword [mtp_pos],1023
    mov r15d,6
.long:
    rounds 16,1,0,200
    rounds 4,2,0,360
    rounds 128,1,0,200
    dec r15d
    jnz .long
    rounds 16,1,0,200
    rounds 4,2,0,360
    rounds 102,1,0,200
    check qword [position],3072
    check qword [mtp_proposals],1038
    ; Even a consistently winning width must remeasure its baseline.
    call mtp_policy_reset
    rounds 16,1,0,200
    rounds 8,2,0,255
    rounds 127,2,0,255
    check dword [mtp_width],2
    round 2,0,255
    check dword [mtp_width],1

    ; Mismatched input before consuming any queued token restores slot 0.
    mov edi,7
    mov dword [hits],1
    call mtp_decode_step_and_head
    check eax,10
    mov edi,9
    mov dword [hits],0
    call mtp_decode_step_and_head
    check eax,19
    check qword [copy_src],200
    check dword [ple_prev],7
    check dword [ple_prev+4],9
    check dword [mtp_window_rounds],1
    mov eax,[bakes]
    check dword [bridges],eax
    xor edi,edi
    mov eax,60
    syscall
fail:
    or edi,1
    mov eax,60
    syscall
