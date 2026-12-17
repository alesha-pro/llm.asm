; Two private histories share read-only weights and a serialized scratch arena.
%include "../../../runtime/scheduler/scheduler_abi.inc"
section .bss
%ifndef SASS_SM120
pair_root: resq 1
pair_tail: resq 1
pair_hold: resb 1
alignb 8
%endif
slot_arena: resq 1
slot_rows: resb 2*work_size
slot_cursor: resq 1
slot_end: resq 1
slot_idptr: resq 1
slot_prompt: resd 2
%define SLOT_IDS 65536
slot_ids: resd 2*SLOT_IDS
%ifdef SERVE_REPLAY
slot_bytes: resb 2*TEXT_CAP
slot_bytes_len: resd 2
%endif
section .rodata
slots_opt: db '--slot-stream',0
%ifdef Q4_HTTP
%include "host_slot_http.inc"
%endif
section .bss
slots_on: resb 1
alignb 8
slot_req: resd 3
slot_out: resd 2
slot_live: resd 2
slot_token: resd 2
slot_left: resq 2
slot_current: resd 1
slot_peer: resb 2048
section .text
; Swap on a completed step. Sequence numbers and cache invalidation are
; device-wide. The QMD linkage and pointer arguments belong to each slot.
%macro SWAP_SLOT 2
    mov esi,%1
    mov ecx,%2
%%again:
%if %2 = 3
    mov al,[rsi]
    mov dl,[rdi]
    mov [rdi],al
    mov [rsi],dl
    inc rsi
    inc rdi
%else
    mov rax,[rsi]
    mov rdx,[rdi]
    mov [rdi],rax
    mov [rsi],rdx
    add rsi,8
    add rdi,8
    sub ecx,7
%endif
    dec ecx
    jnz %%again
%endmacro

slot_select:
    cmp edi,[slot_current]
    je .done
    mov [slot_current],edi
    mov edi,slot_peer
%ifndef SASS_SM120
    SWAP_SLOT state_va,8
    SWAP_SLOT rope_va,8
    SWAP_SLOT s_ple_emb,8
%endif
    SWAP_SLOT state_ptrs,1024
%ifdef PAGED_KV
    ; Each slot owns a separate reservation, even after a request ends.
    SWAP_SLOT kv_backed,8
%endif
    SWAP_SLOT position,8
    SWAP_SLOT s_ple_hist,8
    SWAP_SLOT ple_prev,8
    SWAP_SLOT dec_pool,8
    SWAP_SLOT dec_long,3
    SWAP_SLOT dec_fwd_cnt,16
%ifdef SASS_SM120
    SWAP_SLOT dec_last_fwd_v3,256
    SWAP_SLOT dec_last_tot_v3,256
%endif
.done:
    ret

slot_loop:
    cmp byte [is_qwen4],1
    jne usage_error
    cmp dword [temperature],0
    jne usage_error
    cmp qword [ids_file],0
    jne usage_error
    cmp qword [gen_count],0
    je usage_error
    mov edi,1
    call slot_select
%ifndef SASS_SM120
    mov rax,[ctrl]
    add rax,0x5000
    mov [state_va],rax
    mov edi,CHUNK*1024
    mov esi,2|16
    call alloc_checked
    mov [rope_va],rax
    mov edi,CHUNK*8192
    mov esi,2|16
    call alloc_checked
    mov [s_ple_emb],rax
%endif
    call allocate_history
    mov rdi,[hc_dim]
    imul rdi,36
    xor esi,esi
    call alloc_checked
    mov [s_ple_hist],rax
    mov edi,2<<20
    mov esi,2|8|16
    call alloc_checked
    mov [dec_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,2<<20
    call qmd5_shadow_alloc
%endif
    call clear_state
    call build_decode_graph
    mov edx,[max_seq]
    lea edi,[rdx+15]
    shr edi,4
    add edi,edi
    mov esi,2
    mov ecx,1                   ; history only; KV stays on device
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz fail_gpu
    mov [slot_arena],rax
    jmp slot_done

slot_read:
    mov edi,slot_req
    mov esi,12
    call abi_read_exact
    test eax,eax
    jz success
    js usage_error
    cmp dword [slot_req],1
    je slot_begin
    cmp dword [slot_req+8],0
    jne slot_discard
    mov edi,[slot_req+4]
    cmp edi,2
    jae slot_reject
    cmp dword [slot_req],2
    je slot_step
    cmp dword [slot_req],3
    jne slot_reject
    call slot_release
    jmp slot_done

; Consume the declared payload even for a busy or nonexistent slot. A
; truncated frame is fatal because the next command cannot be located.
slot_discard:
    mov ebx,[slot_req+8]
.drain:
    test ebx,ebx
    jz slot_reject
    mov esi,TEXT_CAP
    cmp ebx,esi
    cmovb esi,ebx
    sub ebx,esi
    mov edi,input_line
    call abi_read_exact
    cmp eax,1
    jne usage_error
    jmp .drain

slot_reject:
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    je slot_http_reject
%endif
    mov dword [slot_out],-2
    mov eax,[slot_req+4]
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
    jmp slot_done

slot_begin:
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    jne .length
    call slot_http_limit
    dec eax
    cmp eax,2048
    jae slot_discard
.length:
%endif
    mov edi,[slot_req+4]
    cmp edi,2
    jae slot_discard
    cmp dword [slot_live+rdi*4],0
    jne slot_discard
    mov esi,[slot_req+8]
    test esi,esi
    jz slot_reject
    cmp esi,TEXT_CAP-32
    ja slot_discard
    mov byte [input_line+rsi],0
    mov edi,input_line
    call abi_read_exact
    cmp eax,1
    jne usage_error
    mov edi,[slot_req+4]
    call slot_select
    call clear_state
    mov qword [prompt_text],input_line
%ifdef SERVE_REPLAY
    ; Each slot keeps its own immutable prompt IDs across steps and cancel.
    mov eax,[slot_current]
    mov ecx,[slot_req+8]
    cmp ecx,[slot_bytes_len+rax*4]
    jne .encode
    imul edi,eax,TEXT_CAP
    add edi,slot_bytes
    mov esi,input_line
    repe cmpsb
    jne .encode
    mov edx,[slot_prompt+rax*4]
    mov [processed],rdx
    mov r8d,1
    jmp .bounds
.encode:
%endif
    call build_turn
    mov rdx,[processed]
%ifdef SERVE_REPLAY
    xor r8d,r8d
.bounds:
%endif
    test rdx,rdx
    jz slot_reject
    cmp rdx,SLOT_IDS
    ja slot_reject
    mov rax,[gen_count]
    mov rcx,rdx
    add rcx,rax
    jc slot_reject
    cmp rcx,[max_seq]
    ja slot_reject
    mov edi,[slot_current]
    mov [slot_left+rdi*8],rax
    mov dword [slot_live+rdi*4],1
%ifdef SERVE_REPLAY
    test r8d,r8d
    jnz .admit
    ; A rejected BEGIN must not evict the previous admitted prompt.
    mov ecx,[slot_req+8]
    mov [slot_bytes_len+rdi*4],ecx
    imul edi,edi,TEXT_CAP
    add edi,slot_bytes
    mov esi,input_line
    rep movsb
    mov edi,[slot_current]
%endif
    mov [slot_prompt+rdi*4],edx
    imul edi,SLOT_IDS*4
    add edi,slot_ids
    mov esi,text_ids
    mov ecx,edx
    rep movsd
%ifdef SERVE_REPLAY
.admit:
%endif
    mov rdi,[slot_arena]
    mov esi,[slot_current]
    mov edx,[processed]
    mov ecx,[gen_count]
    dec ecx
    call sb_admit
    test rax,rax
    jnz usage_error
    jmp slot_done

slot_step:
    mov rdi,[slot_arena]
    mov esi,slot_rows
    mov edx,2
    ; Plan whole prompt chunks first. A peer must not shorten one to
    ; fill spare decode capacity and change prefill arithmetic.
    mov r8d,[prefill_limit]
    mov ecx,-1
    call sb_plan
    cmp rax,2
    ja usage_error
    jne .single
    cmp dword [slot_rows+work.kind],SB_PREFILL
    jne .decode_first
    cmp dword [slot_rows+work_size+work.kind],SB_PREFILL
    jne .single
    mov ecx,[slot_rows+work.count]
    add ecx,[slot_rows+work_size+work.count]
    cmp ecx,[prefill_limit]
    jbe .single
    ; Share one prefill budget. Give the deferred peer first turn.
    mov rdx,[slot_arena]
    mov ecx,[slot_rows+work_size+work.slot]
    mov [rdx+arena.cursor],ecx
    mov eax,1
    jmp .single
.decode_first:
%ifndef SASS_SM120
    cmp dword [slot_rows+work_size+work.kind],SB_DECODE
    je slot_pair
%endif
.single:
    imul rax,work_size
    add rax,slot_rows
    mov [slot_end],rax
    mov qword [slot_cursor],slot_rows
.row:
    mov rax,[slot_cursor]
    cmp rax,[slot_end]
    jae slot_done
    mov edi,[rax+work.slot]
    call slot_select
    mov edi,[slot_current]
    mov rax,[slot_cursor]
    cmp dword [rax+work.kind],SB_PREFILL
    je .prefill
    lea rax,[slot_token+rdi*4]
    mov [slot_idptr],rax
    mov edi,[rax]
    call decode_step_and_head
    push rax
    call slot_complete
    pop rax
    call slot_emit
.next:
    add qword [slot_cursor],work_size
    jmp .row
.prefill:
    mov esi,edi
    imul esi,SLOT_IDS*4
    mov ecx,[rax+work.pos]
    lea rsi,[rsi+rcx*4+slot_ids]
    mov [slot_idptr],rsi
    mov edx,[rax+work.count]
    call forward
    call slot_complete
    mov edi,[slot_current]
    mov rax,[position]
    cmp eax,[slot_prompt+rdi*4]
    jb .next
    call greedy_head
    call slot_emit
    jmp .next

slot_complete:
    mov rdi,[slot_arena]
    mov rsi,[slot_cursor]
    mov rdx,[slot_idptr]
    xor ecx,ecx
    call sb_complete
    test rax,rax
    jnz usage_error
    ret

slot_emit:
    mov edi,[slot_current]
    cmp eax,[tok_end]
    je .retire
    mov [slot_token+rdi*4],eax
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    jne .id
    call slot_http_token
    jmp .sent
.id:
%endif
    mov [slot_out],edi
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
%ifdef Q4_HTTP
.sent:
%endif
    mov edi,[slot_current]
    dec qword [slot_left+rdi*8]
    jz .retire
    ret
.retire:
slot_release:
    mov dword [slot_live+rdi*4],0
    mov esi,edi
    mov rdi,[slot_arena]
    call sb_release
    test rax,rax
    jnz usage_error
    ret

slot_done:
    mov dword [slot_out],-1
    mov eax,[slot_live+4]
    add eax,eax
    or eax,[slot_live]
%ifdef Q4_HTTP
    cmp byte [slots_on],2
    je slot_http_done
%endif
    mov [slot_out+4],eax
    mov edi,slot_out
    mov esi,8
    call abi_write_exact
    test eax,eax
    js usage_error
    jmp slot_read

%ifndef SASS_SM120
%ifdef Q4_BATCH_HEAD
%include "host_batch_head.inc"
%endif
; Serialize shared scratch in issue order and fence the last argmax.
slot_pair:
%ifdef Q4_BATCH_HEAD
    cmp qword [batch_cut],0
    je .ready
    cmp qword [batch_head_pool],0
    jne .ready
    call bake_batch_head
.ready:
%endif
    mov qword [slot_cursor],slot_rows
    mov byte [pair_hold],1
    call .decode
    mov byte [pair_hold],0
    mov qword [slot_cursor],slot_rows+work_size
    call .decode
    call .record
    mov qword [slot_cursor],slot_rows
    mov edi,[slot_rows+work.slot]
    call slot_select
    call .record
    jmp slot_done
.decode:
    mov rax,[slot_cursor]
    mov edi,[rax+work.slot]
    call slot_select
    mov edi,[slot_current]
    mov edi,[slot_token+rdi*4]
    jmp decode_step_and_head
.record:
    mov edi,[slot_current]
    lea rax,[slot_token+rdi*4]
    mov [slot_idptr],rax
    call slot_complete
    mov rax,[state_va]
    mov eax,[rax+12]
    jmp slot_emit
%endif
