; Run the real turn builder and byte tokenizer without bringing up the GPU.
%include "main.asm"

section .text
global check_slot_prompt
check_slot_prompt:
    mov rdi,[rsp+16]
    call gg_open
    call tokenizer_init
    mov qword [prompt_text],input_line
    mov dword [slot_req+8],3

    mov byte [slots_on],1
    mov byte [raw_mode],1
    mov dword [input_line],0x00424100   ; NUL A B
    call build_turn
    cmp qword [processed],3
    jne usage_error
    cmp dword [text_ids],0
    jne usage_error
    cmp dword [text_ids+4],65
    jne usage_error
    cmp dword [text_ids+8],66
    jne usage_error

    mov byte [slots_on],2
    mov byte [raw_mode],0
    mov dword [input_line],0x00420041   ; A NUL B
    call build_turn
    ; The fixture encodes <|im_start|>user\n as six IDs.
    cmp dword [text_ids+6*4],65
    jne usage_error
    cmp dword [text_ids+7*4],0
    jne usage_error
    cmp dword [text_ids+8*4],66
    jne usage_error
    mov eax,[tok_end]
    cmp [text_ids+9*4],eax
    jne usage_error

%ifdef Q4_HTTP
%ifdef Q4_SLOT_TOPK
    ; Inspect the actual SM86 launch descriptors without submitting them.
    mov byte [slot_http_sampling],1
    mov qword [program],sass_begin
    mov qword [logits],0x1000000
    mov qword [state_va],0x2000000
    mov qword [dec_pool],0x3000000
    mov qword [target_pool],0x3000000
    call emit_argmax
    cmp qword [qmd_host+1024+192],k_argmax_fast_p2
    jne usage_error
    cmp qword [qmd_host+1024+0x268],0x200000c
    jne usage_error
    call .draw

    mov qword [pending],0
    mov qword [target_pool],0x4000000
    mov dword [temperature],0x3f800000
    call emit_argmax
    call .draw
    mov qword [pending],0
    mov dword [temperature],0
    call emit_argmax
    cmp qword [pending],2
    jne usage_error
    cmp qword [qmd_host+1024+192],k_argmax_fast_p2
    jne usage_error
%endif
%endif

    ; Plain CLI prompts are still terminated by the first NUL.
    mov byte [slots_on],0
    mov byte [raw_mode],1
    call build_turn
    cmp qword [processed],1
    jne usage_error
    jmp success

%ifdef Q4_HTTP
%ifdef Q4_SLOT_TOPK
.draw:
    mov rax,[pending]
    dec rax
    shl rax,10
    add rax,qmd_host
    cmp qword [rax+192],k_slot_draw
    jne usage_error
    cmp qword [rax+0x260],0x1000000
    jne usage_error
    cmp qword [rax+0x268],0x1100000
    jne usage_error
    cmp qword [rax+0x278],0x2000000
    jne usage_error
    ret
%endif
%endif
