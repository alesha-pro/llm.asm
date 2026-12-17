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

    ; Plain CLI prompts are still terminated by the first NUL.
    mov byte [slots_on],0
    mov byte [raw_mode],1
    call build_turn
    cmp qword [processed],1
    jne usage_error
    jmp success
