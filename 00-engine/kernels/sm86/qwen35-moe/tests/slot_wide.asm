; Bake and submit real slot graphs with host memory in place of BAR
; mappings. Only driver allocation, submission and the fence are wrapped.
%ifdef Q4_WIDE_MOE
%define TEST_REPLACE
%elifdef Q4_WIDE_INDEXED
%define TEST_REPLACE
%endif
%ifdef TEST_REPLACE
%include "../../../runtime/scheduler/scheduler_abi.inc"
%define sb_release replace_after_release
%endif
%include "main.asm"
%undef sb_release
%include "tests/wide_park_fixture.inc"
%ifdef Q4_BLOCKS
%include "tests/wide_radix_fixture.inc"
%endif

section .rodata
%macro TENSOR 5-8 0,0,1
align 16
%1:
    dq 0
    dd %2,%3,%8,%4
%if %7
    dq %5, %7, (%3)*(%5)*(%8), %6
%else
    dq %5, (%1-$$)*0x100000, (%3)*(%5)*(%8), %6
%endif
%endmacro
%ifdef Q4_WIDE_INDEXED
TENSOR idx_k,2048,128,8,2176
TENSOR idx_q,2048,512,8,2176
%define TEST_SEQ 16640
%define TEST_POOLS 4224
idx_lengths: dd 2049,2050,2051,4095,8191,11,17,35,51,101,103,105,107,109,16383,2051
%else
%define TEST_SEQ 2048
%endif
TENSOR emb_w,2048,248320,8,2176
TENSOR head_w,2048,248320,14,1680
TENSOR hdown,8192,256,8,8704
TENSOR hinj,8192,4,8,8704
TENSOR hup,256,8192,14,210
TENSOR mixup,256,8192,8,272
TENSOR gdn_qkv,2048,8192,13,1408
TENSOR gdn_z,2048,4096,13,1408,0,((gdn_qkv-$$)*0x100000 + 8192*1408)
TENSOR gap_z,2048,4096,13,1408
TENSOR gap_v,2048,512,8,2192,0x460000000
TENSOR gdn_ab,2048,32,8,2176
TENSOR out_w,4096,2048,8,4352,0x410000000
TENSOR att_q,2048,8192,8,2176,0x420000000
TENSOR att_k,2048,512,8,2176,0x430000000
TENSOR att_v,2048,512,8,2176,0x440000000
TENSOR ple_k,2048,8192,30,4096
TENSOR ple_v,2048,2048,30,4096
TENSOR f32_w,2048,1,0,8192
TENSOR route_w,2048,256,0,8192
%ifdef Q4_WIDE_MOE
TENSOR gate_w,2048,512,23,1088,0,0x10000000,256
TENSOR up_w,2048,512,23,1088,0,0x20000000,256
TENSOR offset_up,2048,512,23,1088,0,0x20000008,256
TENSOR padded_up,2048,512,23,1104,0,0,256
TENSOR padded_down,512,2048,13,368,0,0,256
TENSOR padded_route,2048,256,0,8208
TENSOR down_w,512,2048,13,352,0,0,256
TENSOR down4_w,512,2048,12,288,0,0,256
TENSOR gate4_w,2048,512,12,1152,0,0,256
%else
TENSOR gate_w,2048,512,12,1152
TENSOR down_w,512,2048,13,352
%endif
TENSOR shared_w,2048,512,8,2176,0x450000000
TENSOR shared_down,512,2048,8,544,0x460000000

section .bss
alignb 1024
test_private: resb SLOT_MAX*DECODE_QMDS*1024
test_pool: resb HOST_QMDS*1024
    resb ATTN_TABLE_BYTES
test_ctrl: resb 65536
test_states: resb SLOT_MAX*256
replacement: resb 256
test_ple: resb (SLOT_MAX+6)*8192
test_rope: resb (SLOT_MAX+6)*1024
test_prompt: resd TEST_SEQ
options: resd 4
record_count: resd 1
record_live: resd 1
record_seq: resq 1
    %define TEST_SLOT_TABLE
%ifdef TEST_SLOT_TABLE
records: resb 288*DECODE_QMDS*SLOT_MAX
    resb 8+ATTN_TABLE_BYTES
%else
records: resb 160*DECODE_QMDS*SLOT_MAX
%endif

section .text
global check_slot_wide
check_slot_wide:
    mov edi,options
    mov esi,16
    call abi_read_exact
    cmp eax,1
    jne usage_error
    cmp dword [options+8],-2
    jne .private
    mov qword [target_pool],test_pool
    mov qword [qmd_pool],test_pool
.normal:
    mov edi,k_add
    mov esi,1
    call launch
    mov eax,[options+12]
    cmp [pending],rax
    jb .normal
    xor edi,edi
    mov eax,60
    syscall
.private:
    ; Force the first count that would overwrite a neighbouring pool.
    cmp dword [options+8],-1
    jne .schedule
    mov qword [pending],DECODE_QMDS+1
    call bake_decode_pool
    ud2
.schedule:
    mov byte [slots_on],1
    mov byte [is_qwen4],1
    mov byte [kv_half],1
    mov byte [use_imma],1
    cmp dword [options+8],1
    sete byte [kq_gemm_off]
    cmp dword [options+8],2
    setne byte [use_imma]
    movzx eax,byte [options+5]
    call slot_set_count
    mov dword [prefill_limit],512
    mov qword [max_seq],TEST_SEQ
%ifdef Q4_WIDE_INDEXED
    mov byte [q4_has_indexer],1
%endif
    mov qword [nlayer],40
    mov qword [nlinear],30
    mov qword [dim],2048
    mov qword [hc_dim],8192
    mov qword [hc_lr],256
    mov qword [experts],256
    mov qword [topk],8
    mov dword [expert_scale],0x3f800000
    mov qword [hdim],256
    mov qword [nhead],16
    mov qword [nkv],2
    mov qword [gqa_shift],3
    mov qword [rope_dim],64
    mov qword [hkey],16
    mov qword [hvalue],32
    mov qword [keywidth],2048
    mov qword [valuewidth],4096
    mov qword [qwidth],4096
    mov qword [kvwidth],512
    mov qword [convwidth],8192
    mov qword [ffwidth],512
    mov qword [sharedwidth],512
    mov qword [vocab],248320
    mov qword [embed],emb_w
    mov qword [lm_head],head_w
    cmp dword [options+8],5
    jne .head_ready
    mov qword [lm_head],emb_w
.head_ready:
    mov qword [out_hc_norm],f32_w
    mov qword [out_hc_down],hdown
    mov qword [out_hc_up],mixup
    mov qword [ple_key_t],ple_k
    mov qword [ple_val_t],ple_v
    mov qword [ple_nk_t],f32_w
    mov qword [ple_nq_t],f32_w
    mov qword [ple_nc_t],f32_w
    mov qword [ple_conv_t],f32_w
    mov qword [ple_table_base],test_prompt
    mov qword [ple_table_rows],1
    mov qword [ple_row_bytes],256
    mov edi,ple_vocab
    mov ecx,16
    mov eax,1
    rep stosq
    mov qword [ctrl],test_ctrl
    mov qword [program],sass_begin
    mov rax,0x800000000
    mov [weights],rax
    mov rax,0x100000000
    mov edi,sx
    mov ecx,26
    call .buffers
    mov edi,sR
    mov ecx,12
    call .buffers
    mov edi,imma_q
    mov ecx,3
    call .buffers

    mov edi,layers
    mov ecx,40
.layer:
    mov qword [rdi+HC_AN],f32_w
    mov qword [rdi+HC_FN],f32_w
    mov qword [rdi+HC_AD],hdown
    mov qword [rdi+HC_FD],hdown
    mov qword [rdi+HC_AI],hinj
    mov qword [rdi+HC_FI],hinj
    mov qword [rdi+HC_AU],hup
    mov qword [rdi+HC_FU],hup
    mov qword [rdi+ROUTER],route_w
    mov qword [rdi+SROUTER],f32_w
    mov qword [rdi+EG],gate_w
    mov qword [rdi+EU],gate_w
    mov qword [rdi+ED],down_w
%ifdef Q4_WIDE_MOE
    mov qword [rdi+EU],up_w
    cmp dword [options+8],6
    jne .iq4
    mov qword [rdi+EG],gate4_w
    mov qword [rdi+EU],gate4_w
.iq4:
    cmp dword [options+8],18
    jne .down_ready
    mov qword [rdi+ED],down4_w
.down_ready:
%endif
    mov qword [rdi+SG],shared_w
    mov qword [rdi+SU],shared_w
    mov qword [rdi+SD],shared_down
    mov eax,ecx
    and eax,3
    cmp eax,1
    je .attention
    mov qword [rdi+QKV],gdn_qkv
    mov qword [rdi+Z],gdn_z
    cmp dword [options+8],13
    jne .z_ready
    mov qword [rdi+Z],gap_z
.z_ready:
    mov qword [rdi+ALPHA],gdn_ab
    mov qword [rdi+BETA],gdn_ab
    mov qword [rdi+CONV],f32_w
    mov qword [rdi+ACOEF],f32_w
    mov qword [rdi+DT],f32_w
    mov qword [rdi+SN],f32_w
    mov qword [rdi+SO],out_w
    jmp .next
.attention:
%ifdef Q4_WIDE_INDEXED
    mov qword [rdi+IDX_KK],idx_k
    mov qword [rdi+IDX_KQ],idx_q
    mov qword [rdi+IDX_KN],f32_w
    mov qword [rdi+IDX_QN],f32_w
%endif
    mov qword [rdi+WQ],att_q
    mov qword [rdi+WK],att_k
    mov qword [rdi+WV],att_v
    cmp dword [options+8],14
    jne .v_ready
    mov qword [rdi+WV],gap_v
.v_ready:
    mov qword [rdi+WO],out_w
    mov qword [rdi+QN],f32_w
    mov qword [rdi+KN],f32_w
.next:
    add rdi,320
    dec ecx
    jnz .layer
%ifdef Q4_WIDE_MOE
    cmp dword [options+8],27
    jne .layout_ok
    mov qword [layers+1*320+EU],padded_up
    mov qword [layers+2*320+ED],padded_down
    mov qword [layers+3*320+ROUTER],padded_route
    mov qword [layers+4*320+EU],offset_up
.layout_ok:
%endif
%ifdef Q4_WIDE_INDEXED
    call qwen4_alloc
%endif
    mov edx,[max_seq]
    mov edi,SLOT_MAX*TEST_SEQ/16
    mov esi,[slot_count]
    mov ecx,1
    xor r8d,r8d
    call sb_create
    test rax,rax
    jz usage_error
    mov [slot_arena],rax
    movzx ecx,byte [options+4]
    mov [rax+arena.cursor],ecx
    mov eax,[options+8]
    cmp eax,25
    ja .init
    mov [pair_test],eax
.init:
    call wide_init
    mov eax,[options+12]
    test eax,eax
    jz .slots
    cmp rax,[wide_limit]
    ja usage_error
    mov [wide_limit],rax
.slots:
    xor ebx,ebx
.slot:
    bt [options],ebx
    jnc .skip
    mov edi,ebx
    call slot_select
    mov eax,ebx
    shl eax,8
    lea rdx,[test_states+rax]
    mov [state_va],rdx
    lea rdx,[test_rope+rax*4]
    mov [rope_va],rdx
    shl eax,5
    lea rdx,[test_ple+rax]
    mov [s_ple_emb],rdx
    imul eax,ebx,DECODE_QMDS*1024
    add eax,test_private
    mov [dec_pool],rax
    lea eax,[rbx+100]
    mov [slot_token+rbx*4],eax
    mov qword [slot_left+rbx*8],16
    bts [slot_live],ebx
    mov eax,ebx
    shl rax,30
    mov rdx,0x1000000000
    add rax,rdx
    mov edi,state_ptrs
    mov ecx,80
.history:
    stosq
    add rax,1<<23
    loop .history
    mov [s_ple_hist],rax
%ifdef Q4_BLOCKS
    call test_setup_table
%endif
%ifdef Q4_DENSE_BLOCKS
    call test_shared_tail
%elifdef Q4_WIDE_INDEXED
    mov eax,[idx_lengths+rbx*4]
    cmp dword [options+8],28
    jne .admit
    test ebx,ebx
    jnz .admit
    ; Finish a sparse prompt with a one-token tail. Slot 1 will
    ; bake its private graph before slot 0 resumes alone.
    mov qword [position],4096
    call build_decode_graph
    mov esi,test_prompt
    mov edx,1
    call forward
    call .history_ready
    jmp .skip
%else
    lea eax,[rbx+10]
    test ebx,1
    jz .short
    add eax,1024
.short:
    ; Slot zero crosses DECODE_LONG_POSITION on its second step.
    test ebx,ebx
    jnz .admit
    mov eax,DECODE_LONG_POSITION-1
    ; Its private graph was built at startup, before the stripe threshold.
    push rax
    call build_decode_graph
    pop rax
    mov [position],rax
    call .history_ready
    jmp .skip
%endif
.admit:
    call .admit_slot
.skip:
    inc ebx
    cmp ebx,[slot_count]
    jb .slot
    jmp slot_done

.admit_slot:
%ifdef Q4_WIDE_INDEXED
%ifdef Q4_BLOCKS
    call test_indexed_pages
%endif
%endif
    mov [position],rax
    call build_decode_graph
.history_ready:
    mov rdi,[slot_arena]
    mov esi,ebx
    mov edx,test_prompt
    xor ecx,ecx
    mov r8d,[position]
    call sb_extend
    test rax,rax
    jnz usage_error
    mov rdi,[slot_arena]
    mov esi,ebx
    mov edx,[position]
    mov ecx,16
    call sb_admit
    test rax,rax
    jnz usage_error
    ret

.buffers:
    stosq
    add rax,1<<26
    loop .buffers
    ret

%ifdef TEST_REPLACE
replace_after_release:
    cmp dword [options+8],26
    jne sb_release
    cmp esi,15
    jne usage_error
    call sb_release
    test rax,rax
    jnz usage_error
    push rbx
    mov ebx,15
    mov edi,ebx
    call slot_select
    mov qword [state_va],replacement
    mov dword [slot_token+rbx*4],900
    mov qword [slot_left+rbx*8],16
    bts [slot_live],ebx
    mov eax,1100
    call check_slot_wide.admit_slot
    pop rbx
    ret
%endif

global __wrap_gpu_alloc
__wrap_gpu_alloc:
%ifdef Q4_BLOCKS
    cmp edi,40*4096
    je test_table_alloc
    cmp rdi,[kv_bytes_block]
    je test_block_alloc
%ifdef Q4_RADIX
%ifdef Q4_WIDE_INDEXED
    cmp edi,8192*40+10*(CHUNK+CHUNK/4)*256
    jne .other
    mov eax,0x70000000
    cmp qword [radix_edges+kedge.state],0
    je .oom
    xor eax,eax
    ret
.other:
%else
    xor eax,eax
    cmp edi,8192*40
    je .oom
%endif
%endif
%endif
%ifdef Q4_WIDE_INDEXED
    test esi,8
    jnz .graph
    mov rax,0x500000000
    cmp qword [q4_idx_state_bytes],0
    je .scratch
    ; All ten indexed layers need raw and pooled FP16 keys per slot.
    %assign IDX_SCRATCH (CHUNK*4*(128+512+TEST_POOLS+512)+(CHUNK/8)*4*(4096*2+1))
    imul edx,[slot_count],10*(TEST_SEQ+TEST_POOLS)*256
    add edx,IDX_SCRATCH
    cmp rdi,rdx
    jne usage_error
    mov rax,0x600000000-IDX_SCRATCH
.scratch:
    ret
.graph:
%endif
    mov eax,[slot_count]
    shl eax,19
    add eax,2<<20
    add eax,ATTN_TABLE_BYTES
    cmp edi,eax
    jne usage_error
    xor eax,eax
    cmp dword [options+8],3
    je .oom
    cmp qword [wide_pool],0
    je .first
    cmp dword [pair_test],24
    je .oom
    mov eax,test_park
    ret
.first:
    mov eax,test_pool
.oom:
    ret

; Follow the actual doorbell's dependency pointers. Write one
; record per reachable launch to stderr, then publish mock argmax results.
%ifdef Q4_SLOT_ASYNC
section .bss
alignb 8
test_release: resq SLOT_MAX
section .text
%endif
global __wrap_gpu_submit_compute
__wrap_gpu_submit_compute:
    push rbx
    mov ebx,[rdi+20]
    shl rbx,8
    mov edi,records
    mov dword [record_count],0
    mov eax,[slot_live]
    mov [record_live],eax
    mov rax,[sequence]
    mov [record_seq],rax
.walk:
    inc dword [record_count]
    cmp dword [record_count],SLOT_MAX*DECODE_QMDS
    ja usage_error
    lea rax,[rbx+256]
    cmp [rbx+128],eax
    jne usage_error
    mov rax,[rbx+192]
    stosq
    mov rsi,rbx
    add rsi,48
    mov ecx,3
    rep movsd
    movzx eax,word [rbx+74]
    stosd
    mov eax,[rbx+80]
    shr eax,8
    and eax,511
    stosd
    xor eax,eax
    cmp qword [rbx+192],k_embed_q8_fast
    jne .args
    mov rax,[rbx+0x270]
    mov eax,[rax+4]
.args:
    stosd
    lea rsi,[rbx+0x260]
    mov ecx,16
    rep movsq
    cmp qword [rbx+192],k_argmax_fast_p2
    jne .dep
    mov rdx,[rbx+0x268]
%ifdef Q4_SLOT_ASYNC
    cmp dword [rbx+44],QMD_DW11_SYSMEMBAR
    jne usage_error
    cmp dword [rbx+100],QMD_REL0_FLAGS_64B
    jne usage_error
    cmp dword [rbx+96],test_ctrl+0x2000
    jne usage_error
    mov eax,edx
    sub eax,test_states+12
    shr eax,8
    cmp eax,SLOT_MAX
    jae usage_error
    mov rcx,[rbx+104]
    mov [test_release+rax*8],rcx
%endif
    mov eax,[rdx-12]
    inc eax
    mov [rdx],eax
.dep:
%ifdef TEST_SLOT_TABLE
    ; Preserve all 16 table entries, including the four in the first
    ; 128 bytes of arguments. Validate device pointers before copying.
    lea rax,[rbx+0x2c0]
    cmp qword [rbx+192],k_conv4_l2_wide
    jne .delta
    cmp rax,[rbx+0x270]
    jne usage_error
.delta:
    cmp qword [rbx+192],k_delta128_wide
    jne .extra
.delta_table:
    cmp rax,[rbx+0x298]
    jne usage_error
.extra:
    lea rsi,[rbx+0x2e0]
    mov ecx,16
    rep movsq
%ifdef Q4_BLOCKS
%ifdef Q4_WIDE_INDEXED
    cmp qword [rbx+192],k_qk_norm_rope_kv_half
    jne .next
    mov rsi,[rbx+0x260+72]
    mov edx,[rsi+4]
    mov [rdi-128],edx
    shr edx,8
    mov rsi,[rbx+0x260+32]
    mov rax,[rsi+rdx*8]
    mov [rdi-120],rax
    mov rax,[rsi+rdx*8+2048]
    mov [rdi-112],rax
    mov rax,[rsi+7*8]
    mov [rdi-104],rax
%else
    cmp qword [rbx+192],k_qk_rope_wide
    jne .next
    call test_capture_pages
%endif
.next:
%endif
%endif
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,QMD_DEP0_LINK
    jz .tail
    cmp eax,QMD_DEP0_LINK
    jne usage_error
%ifdef Q4_SLOT_ASYNC
    cmp qword [rbx+192],k_argmax_fast_p2
    je .follow
%endif
    cmp dword [rbx+100],0
    jne usage_error
.follow:
    mov ebx,[rbx+QMD_DEP0_PTR_OFF]
    shl rbx,8
    jmp .walk
.tail:
    cmp dword [rbx+100],QMD_REL0_FLAGS_64B
    jne usage_error
    mov rax,[rbx+104]
    cmp rax,[sequence]
    jne usage_error
    mov edx,[rbx+96]
    mov [rdx],rax
    mov rax,[wide_tables]
    stosq
    mov ecx,ATTN_TABLE_BYTES/8
    test rax,rax
    jz .no_table
    mov rsi,rax
    rep movsq
.no_table:
    rep stosq
    mov edx,edi
    sub edx,record_count
    mov edi,2
    mov esi,record_count
    pop rbx
    jmp sys_write_all

global __wrap_gpu_wait_u64
__wrap_gpu_wait_u64:
%ifdef Q4_SLOT_ASYNC
    cmp dword [slot_inflight],0
    je .last
    cmp dword [slot_queued],0
    je .last
    mov eax,[slot_current]
    cmp [test_release+rax*8],rsi
    jne usage_error
    cmp [rdi],rsi
    jb usage_error
    ret
.last:
%endif
    cmp [rdi],rsi
    jne usage_error
%ifdef Q4_RADIX
    cmp dword [record_count],1
    je .done
%endif
    ; Rebuild one private graph after the first fence. A one-QMD
    ; budget then distinguishes a cached submit from a fresh bake,
    ; which must fall back. Mode 16 uses a retired slot, 17 a member.
    mov edi,[options+8]
    ; Rebuild slot 15 after the second fence, once the first plan
    ; is parked. The second set need not contain slot 15.
    cmp edi,25
    jne .ordinary_mode
    cmp dword [pair_steps],2
    jne .ordinary_mode
    mov edi,17
.ordinary_mode:
    sub edi,16
    cmp edi,1
    ja .reorder
    add edi,14
    mov dword [options+8],0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,[slot_current]
    push rax
    call slot_select
    call build_decode_graph
    pop rdi
    call slot_select
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    mov qword [wide_limit],1
    ret
.reorder:
    ; Force a different scheduler order without changing the live mask.
    cmp dword [options+8],4
    jne .done
    mov qword [wide_limit],1       ; re-baking would force fallback
    mov rax,[slot_arena]
    mov dword [rax+arena.cursor],0
.done:
    ret
