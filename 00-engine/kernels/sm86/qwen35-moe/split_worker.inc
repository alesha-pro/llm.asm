; Trusted local pipe. A prefill worker sends one complete activation frame per
; input. The decoder never launches a head on an incomplete or mismatched frame.
; Only model-relative sizes and values cross the pipe, never a device VA.
%ifndef PD_WINDOW
%define PD_WINDOW (4<<20)
%endif
%if PD_WINDOW < 64 || (PD_WINDOW & 63)
%error PD_WINDOW must hold whole SHA blocks
%endif

%ifndef SERVE_PREFIX
%include "serve_prefix.inc"
%endif

struc pd
    .magic:   resq 1
    .id:      resq 1
    .count:   resd 1
    .limit:   resd 1
    .stop:    resd 1
    .flags:   resd 1
    .history: resq 1
    .bytes:   resq 1
    .recurrent: resq 1             ; bit i set for a DeltaNet layer
    .indexed:  resq 1             ; pooled QSA state follows the layer planes
    .model:   resb 32
    .ple:     resb 32
    .sass:    resb 32
    .layers:  resq 1
    .linear:  resq 1
    .stride:  resq 1
    .hc:      resq 1
    .conv:    resq 1
    .ssm:     resq 1
    .vocab:   resq 1
    .chunk:   resq 1
    .half:    resq 1
    .imma:    resq 1
    .no_kq:   resq 1
    .pad:     resq 1
endstruc
%if pd_size != 256
%error invalid handoff header geometry
%endif
section .rodata
%include "../../../baremetal/load/sha256_data.inc"
pd_ignore_pipe: dq 1,0,0,0
section .bss
alignb 64
sha256_pad: resb 128
pd_ctx: resb 32
pd_digest: resb 32
pd_trailer: resb 32
pd_expected: resb pd_size
pd_head: resb pd_size
pd_reply: resq 2
pd_plane: resq 1
pd_pool_skip: resq 1
pd_pools: resq 1
pd_tail: resq 1
pd_skip: resq 1                   ; immutable KV bytes per plane
pd_last_rows: resd 1
pd_append: resb 1
alignb 8
pd_host: resq 1
sha256_use_ni: resb 1

section .text
%include "../../../baremetal/load/sha256.inc"

; Hash [RSI,RDX) into R8. Model identity is paid once per worker.
pd_identity:
    push rsi
    sub rdx,rsi
    push rdx
    push r8
    mov edi,pd_ctx
    call sha256_init
    mov edi,pd_ctx
    mov rsi,[rsp+16]
    mov rdx,[rsp+8]
    shr rdx,6
    call sha256_blocks
    pop r8
    pop rcx
    pop rsi
    lea rsi,[rsi+rcx]
    mov edx,ecx
    and edx,63
    sub rsi,rdx
    mov edi,pd_ctx
    jmp sha256_final

pd_init:
    cmp byte [is_qwen4],1
    jne usage_error
    cmp byte [mtp_ready],0
    jne usage_error
    cmp dword [temperature],0
    jne usage_error
    cmp qword [ple_table_base],0
    je usage_error
    ; Return EPIPE to pd_write if the downstream reader exits.
    mov eax,13                      ; rt_sigaction(SIGPIPE, SIG_IGN)
    mov edi,13
    mov esi,pd_ignore_pipe
    xor edx,edx
    mov r10d,8
    syscall
    test eax,eax
    js pd_bad_output
    movzx ecx,byte [kv_half]
    mov [pd_expected+pd.half],rcx
    imul rax,[kvwidth],4
    shr rax,cl
    mov [pd_expected+pd.stride],rax
    cmp byte [pd_mode],3
    je .done
    call sha256_detect
    mov rsi,[file_base]
    mov rdx,[file_end]
    mov r8d,pd_expected+pd.model
    call pd_identity
    mov rsi,[ple_file_base]
    mov rdx,[ple_file_end]
    mov r8d,pd_expected+pd.ple
    call pd_identity
    mov esi,sass_begin
    mov edx,sass_end
    mov r8d,pd_expected+pd.sass
    call pd_identity
%macro PD_FIELD 2
    mov rax,[%2]
    mov [pd_expected+pd.%1],rax
%endmacro
%ifndef SASS_SM120
    movzx eax,byte [q4_has_indexer]
    mov [pd_expected+pd.indexed],rax
%endif
    PD_FIELD layers,nlayer
    PD_FIELD linear,nlinear
    PD_FIELD hc,hc_dim
    PD_FIELD conv,conv_bytes
    PD_FIELD ssm,ssm_bytes
    PD_FIELD vocab,vocab
    PD_FIELD chunk,prefill_limit
    movzx eax,byte [kq_gemm_off]
    mov [pd_expected+pd.no_kq],rax
    xor ecx,ecx
    mov edx,layers
.layer:
    cmp qword [rdx+QKV],0
    je .next
    bts [pd_expected+pd.recurrent],rcx
.next:
    add rdx,320
    inc ecx
    cmp rcx,[nlayer]
    jb .layer
    movzx eax,byte [use_imma]
    mov [pd_expected+pd.imma],rax
    mov rax,[pd_expected+pd.stride]
    or rax,[conv_bytes]
    or rax,[ssm_bytes]
    imul rcx,[hc_dim],4
    or rax,rcx
    test al,63
    jnz usage_error
    mov edi,PD_WINDOW
    mov esi,1|2|32                 ; cached CPU mapping of pinned sysmem
    call alloc_checked
    mov [pd_host],rax
.done:
    ret

; Exact reads and writes. A partial frame terminates this stream. Its state
; has no other owner, and the receiver exposes no token until verification.
%macro PD_REJECT 2
section .rodata
%%msg: db "handoff: ",%2,10,0
section .text
pd_bad_%1:
    mov edi,%%msg
    jmp fatal
%endmacro
PD_REJECT prefix,"missing or incompatible prefix frame"
PD_REJECT input,"truncated frame or read error"
PD_REJECT output,"write error"
PD_REJECT format,"bad frame magic"
PD_REJECT layout,"incompatible state layout or math options"
PD_REJECT model,"model digest mismatch"
PD_REJECT ple,"PLE digest mismatch"
PD_REJECT sass,"kernel digest mismatch"
PD_REJECT digest,"frame digest mismatch"
PD_REJECT history,"invalid predecessor tokens"
PD_REJECT request,"invalid token, context limit or request fields"

pd_read:
    call abi_read_exact
    cmp eax,1
    jne pd_bad_input
    ret
pd_write:
    call abi_write_exact
    test eax,eax
    js pd_bad_output
    ret
pd_next:
    call abi_read_exact
    test eax,eax
    jz success
    js pd_bad_input
    ret

pd_check:
    mov eax,[pd_head+pd.count]
    mov edx,[pd_head+pd.limit]
    test eax,eax
    jz pd_bad_request
    cmp eax,65536
    ja pd_bad_request
    test edx,edx
    jz pd_bad_request
    lea rcx,[rax+rdx]
    cmp rcx,[max_seq]
    ja pd_bad_request
    cmp dword [pd_head+pd.flags],0
    jne pd_bad_request
    mov ecx,[pd_head+pd.stop]
    cmp ecx,-1
    je .ok
    cmp rcx,[vocab]
    jae pd_bad_request
.ok:
    cmp byte [pd_mode],3
    je .done
    xor edx,edx
    cmp byte [pd_head+pd.magic+4],"a"
    jne .full
    mov edx,[pd_last_rows]
    test edx,edx
    jz pd_bad_prefix
    sub eax,edx
    jbe pd_bad_prefix
    imul rdx,[pd_expected+pd.stride]
.full:
    mov [pd_skip],rdx
    imul rax,[pd_expected+pd.stride]
    mov [pd_plane],rax
    mov rcx,[nlayer]
    sub rcx,[nlinear]
    add rax,rax
    cmp byte [pd_expected+pd.indexed],0
    je .multiply
    ; Only completed groups of four are immutable on the decoder.
    ; The next decode can finish a pool that straddles the handoff.
    xor edx,edx
    cmp qword [pd_skip],0
    je .size
    mov edx,[pd_last_rows]
    shr edx,2
    shl edx,8
.size:
    mov [pd_pool_skip],rdx
    mov edi,[pd_head+pd.count]
    mov esi,edi
    shr edi,2
    shl edi,8
    sub rdi,rdx
    mov [pd_pools],rdi
    add rax,rdi
    and esi,3
    shl esi,8
    mov [pd_tail],rsi
    add rax,rsi
.multiply:
    imul rax,rcx
    mov rdx,[ssm_bytes]
    add rdx,[conv_bytes]
    imul rdx,[nlinear]
    add rax,rdx
    imul rdx,[hc_dim],40
    add rax,rdx
    mov [pd_expected+pd.bytes],rax
.done:
    ret

pd_start_hash:
    mov edi,pd_ctx
    call sha256_init
    mov edi,pd_ctx
    mov esi,pd_head
    mov edx,pd_size/64
    jmp sha256_blocks

; RDI = GPU VA; RSI = bytes. Every state component is a multiple of 64.
pd_region:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
.more:
    mov ebx,PD_WINDOW
    cmp rbx,r13
    cmova rbx,r13
    mov rdi,[pd_host]
    cmp byte [pd_mode],1
    jne .receive
    mov rsi,r12
    mov rdx,rbx
    call gpu_dma_copy
    mov rdi,[pd_host]
    mov rsi,rbx
    call pd_write
    jmp .hash
.receive:
    mov rsi,rbx
    call pd_read
    sfence
    mov rdi,r12
    mov rsi,[pd_host]
    mov rdx,rbx
    call gpu_dma_copy
.hash:
    mov edi,pd_ctx
    mov rsi,[pd_host]
    mov rdx,rbx
    shr rdx,6
    call sha256_blocks
    add r12,rbx
    sub r13,rbx
    jnz .more
    pop r13
    pop r12
    pop rbx
    ret

pd_copy:
    xor r12d,r12d
    mov r13d,layers
    mov r14d,state_ptrs
.layer:
    mov rdi,[r14]
    mov rsi,[pd_plane]
    mov r15,rsi
    cmp qword [r13+QKV],0
    jne .linear
    ; Decode writes only after the original prompt. Replace that tail
    ; even if the new request is shorter than the generated sequence.
    add rdi,[pd_skip]
    call pd_region
    mov rdi,[r14+8]
    add rdi,[pd_skip]
    jmp .second
.linear:
    mov rsi,[conv_bytes]
    mov r15,[ssm_bytes]
    call pd_region
    mov rdi,[r14+8]
.second:
    mov rsi,r15
    call pd_region
    inc r12d
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
%ifndef SASS_SM120
    cmp byte [pd_expected+pd.indexed],0
    je .history
    ; Put index data after all planes so KV offsets are independent
    ; of the number of pooled rows. Each row holds 128 FP16 values.
    xor r12d,r12d
.index:
    bt [pd_expected+pd.recurrent],r12
    jc .next
    mov rsi,[pd_pools]
    test rsi,rsi
    jz .tail
    mov rdi,[idx_pool_va+r12*8]
    add rdi,[pd_pool_skip]
    call pd_region
.tail:
    mov rsi,[pd_tail]
    test rsi,rsi
    jz .next
    mov edi,[pd_head+pd.count]
    and edi,-4
    shl edi,8
    add rdi,[idx_raw_va+r12*8]
    call pd_region
.next:
    inc r12d
    cmp r12,[nlayer]
    jb .index
.history:
%endif
    mov rdi,[s_ple_hist]
    imul rsi,[hc_dim],36
    call pd_region
    mov rdi,[head_in]
    imul rsi,[hc_dim],4
    call pd_region
    mov edi,pd_ctx
    mov esi,pd_head
    xor edx,edx
    mov rcx,[pd_head+pd.bytes]
    add rcx,pd_size
    mov eax,[pd_head+pd.count]
    mov [pd_last_rows],eax
    cmp qword [pd_skip],0
    je .final
    ; Bind omitted rows to the entire preceding frame. sha256_final
    ; consumes the 32-byte tail before writing the new digest.
    mov esi,pd_digest
    mov edx,32
    add rcx,rdx
.final:
    mov r8d,pd_digest
    jmp sha256_final

pd_loop:
    call pd_init
    cmp byte [pd_mode],2
    je .receive
    call prefix_init
    cmp byte [pd_mode],3
    je .send
    mov rax,"Q4PDv001"
    mov [pd_head+pd.magic],rax
    mov esi,pd_expected+pd.recurrent
    mov edi,pd_head+pd.recurrent
    mov ecx,(pd_size-pd.recurrent)/8
    rep movsq
.send:
    mov edi,pd_head+pd.id
    mov esi,24
    call pd_next
    mov byte [pd_head+pd.magic+4],"v"
    call pd_check
    mov rax,[pd_expected+pd.bytes]
    mov [pd_head+pd.bytes],rax
    mov edi,text_ids
    mov esi,[pd_head+pd.count]
    shl esi,2
    call pd_read
    mov ecx,[pd_head+pd.count]
.id:
    mov eax,[text_ids+rcx*4-4]
    cmp rax,[vocab]
    jae pd_bad_request
    dec ecx
    jnz .id
    ; Use the same two endpoints as the local serving path. The cached
    ; parent can be shorter than the last frame sent to this decoder.
    mov eax,[pd_head+pd.count]
    mov [abi_prompt_toks],rax
    call prefix_prefill
    cmp byte [pd_append],0
    je .ready
    mov eax,[abi_ready_pay+4]
    test eax,eax
    jz .ready
    cmp eax,[pd_last_rows]
    jne .ready
    cmp eax,[pd_head+pd.count]
    jae .ready
    mov byte [pd_head+pd.magic+4],"a"
    call pd_check
    mov rax,[pd_expected+pd.bytes]
    mov [pd_head+pd.bytes],rax
.ready:
    ; A valid checksum cannot detect an incomplete prefill or stale PLE.
    mov ecx,[pd_head+pd.count]
    cmp [position],rcx
    jne pd_bad_request
    mov edx,-1
    cmp ecx,1
    je .first
    mov edx,[text_ids+rcx*4-8]
.first:
    cmp [ple_prev],edx
    jne pd_bad_request
    mov edx,[text_ids+rcx*4-4]
    cmp [ple_prev+4],edx
    jne pd_bad_request
    cmp byte [pd_mode],3
    je .decode
    mov rax,[ple_prev]
    mov [pd_head+pd.history],rax
    mov edi,pd_head
    mov esi,pd_size
    call pd_write
    call pd_start_hash
    call pd_copy
    mov edi,pd_digest
    mov esi,32
    call pd_write
    jmp .send
.receive:
    mov edi,pd_head
    mov esi,pd_size
    call pd_next
    mov rax,"Q4PDv001"
    cmp [pd_head+pd.magic],rax
    je .check
    mov rax,"Q4PDa001"
    cmp [pd_head+pd.magic],rax
    jne pd_bad_format
.check:
    call pd_check
    mov edi,pd_head+pd.bytes
    mov esi,pd_expected+pd.bytes
    mov ecx,(pd_size-pd.bytes)/8
    repe cmpsq
    jne .mismatch
    mov eax,[pd_head+pd.history+4]
    cmp rax,[vocab]
    jae pd_bad_history
    mov eax,[pd_head+pd.history]
    cmp dword [pd_head+pd.count],1
    jne .two
    cmp eax,-1
    jne pd_bad_history
    jmp .stage
.two:
    cmp rax,[vocab]
    jae pd_bad_history
.stage:
%ifdef PAGED_KV
    mov edi,[pd_head+pd.count]
    call kv_cover
%endif
    mov rax,[sR]
    mov [head_in],rax
    call pd_start_hash
    call pd_copy
    mov edi,pd_trailer
    mov esi,32
    call pd_read
    mov edi,pd_trailer
    mov esi,pd_digest
    mov ecx,4
    repe cmpsq
    jne pd_bad_digest

    mov rax,[pd_head+pd.history]
    mov [ple_prev],rax
    mov eax,[pd_head+pd.count]
    mov [position],rax
.decode:
    mov rax,[pd_head+pd.id]
    mov [pd_reply],rax
    mov dword [pd_reply+8],0
    call greedy_head
.reply:
    mov [pd_reply+12],eax
    mov edi,pd_reply
    mov esi,16
    call pd_write
    mov edi,[pd_reply+12]
    cmp edi,[pd_head+pd.stop]
    je .next
    inc dword [pd_reply+8]
    mov eax,[pd_reply+8]
    cmp eax,[pd_head+pd.limit]
    jae .next
    call decode_step_and_head
    jmp .reply
.next:
    cmp byte [pd_mode],3
    je .send
    jmp .receive
.mismatch:
    sub edi,pd_head+8
    cmp edi,pd.model
    jb pd_bad_layout
    cmp edi,pd.ple
    jb pd_bad_model
    cmp edi,pd.sass
    jb pd_bad_ple
    cmp edi,pd.layers
    jb pd_bad_sass
    jmp pd_bad_layout
