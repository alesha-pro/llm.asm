bits 64
default rel
%include "engine_abi.inc"
%include "engine_abi_io.inc"

; Only these fields of the full checkpoint affect page boundaries.
header_size equ 256
rows        equ 16
payload     equ 40
recurrent   equ 48
layers      equ 160
linear      equ 168
stride      equ 176
hc_dim      equ 184
conv_bytes  equ 192
ssm_bytes   equ 200
max_payload equ 128 << 20
bank_size   equ header_size + max_payload + 32

section .rodata
%include "../../../baremetal/load/sha256_data.inc"
usage: db "usage: checkpoint-delta pack|unpack",10
usage_len equ $-usage
error: db "checkpoint-delta: invalid checkpoint or I/O error",10
error_len equ $-error
oversize_msg: db "checkpoint-delta: payload exceeds 128 MiB",10
oversize_len equ $-oversize_msg
short_msg: db "checkpoint-delta: truncated frame or input error",10
short_len equ $-short_msg

section .data
history: dq bank1, bank2

section .bss
alignb 64
sha256_pad: resb 128
ctx: resb 32
digest: resb 32
bases: resq 2
state_bytes: resq 1
sha256_use_ni: resb 1
unpack: resb 1
selector: resb 1
alignb 64
bank0: resb bank_size
bank1: resb bank_size
bank2: resb bank_size

section .text
%include "../../../baremetal/load/sha256.inc"
global _start
_start:
    cmp qword [rsp],2
    jne bad_args
    mov rsi,[rsp+16]
    cmp word [rsi],"un"
    jne .mode
    mov byte [unpack],1
    add rsi,2
.mode:
    cmp dword [rsi],"pack"
    jne bad_args
    cmp byte [rsi+4],0
    jne bad_args
    call sha256_detect
    mov r12d,bank0
.frame:
    mov rdi,r12
    mov esi,header_size
    call abi_read_exact
    test eax,eax
    jz done
    js short_frame
    mov rax,"Q4PDv001"
    cmp byte [unpack],0
    je .magic
    mov rax,"Q4PDd001"
.magic:
    cmp [r12],rax
    jne fail
    call geometry
    ; Cache identity includes the layer mask, model, PLE, kernels and layout.
    xor edx,edx
.base:
    mov rax,[history+rdx*8]
    lea rsi,[rax+recurrent]
    lea rdi,[r12+recurrent]
    mov ecx,(header_size-recurrent)/8
    repe cmpsq
    je .keep
    xor eax,eax
.keep:
    mov [bases+rdx*8],rax
    inc edx
    cmp edx,2
    jb .base

    lea r13,[r12+header_size]
    cmp byte [unpack],0
    jne .restore
    mov rdi,r13
    mov rsi,[r12+payload]
    add rsi,32
    call read
    call verify
    mov byte [r12+4],"d"
    mov rdi,r12
    mov esi,header_size
    call write
.restore:
    mov byte [r12+4],"v"
    xor r14d,r14d                     ; layer
    xor r15d,r15d                     ; KV plane ordinal
.layer:
    bt [r12+recurrent],r14
    jnc .plane
    mov rbx,[state_bytes]
    call literal
    jmp .next
.plane:
    xor ebp,ebp                       ; first token of the next page
.page:
    mov ebx,[r12+rows]
    sub ebx,ebp
    jz .advance
    cmp ebx,256
    jb .tail
    imul rbx,[r12+stride],256
    call page
    add ebp,256
    jmp .page
.tail:
    imul rbx,[r12+stride]
    call literal
.advance:
    inc r15d
    test r15b,1
    jnz .plane
.next:
    inc r14d
    cmp r14,[r12+layers]
    jb .layer
    imul rbx,[r12+hc_dim],40
    add rbx,32                        ; PLE, final residual and original digest
    call literal
    cmp byte [unpack],0
    je .rotate
    call verify
    mov rdi,r12
    mov rsi,r13
    sub rsi,r12
    call write
.rotate:
    xchg r12,[history]
    xchg r12,[history+8]
    jmp .frame

; Reject inconsistent sizes before reading into a bank. Bound each factor
; before multiplying, including metadata that contributes no rows.
geometry:
    mov eax,[r12+rows]
    dec eax
    cmp eax,65535
    ja fail
    mov rax,[r12+layers]
    dec rax
    cmp rax,63
    ja fail
    mov rax,[r12+stride]
    dec rax
    cmp rax,65535
    ja fail
    mov rax,[r12+hc_dim]
    dec rax
    cmp rax,16383
    ja fail
    mov rax,[r12+conv_bytes]
    cmp rax,max_payload
    ja fail
    mov rdx,[r12+ssm_bytes]
    cmp rdx,max_payload
    ja fail
    add rax,rdx
    mov [state_bytes],rax
    mov rdx,[r12+recurrent]
    xor ecx,ecx
    xor eax,eax
.count:
    shr rdx,1
    adc eax,0
    inc ecx
    cmp rcx,[r12+layers]
    jb .count
    test rdx,rdx
    jnz fail
    cmp rax,[r12+linear]
    jne fail
    sub rcx,rax
    imul rax,[state_bytes]
    imul rcx,[r12+stride]
    mov edx,[r12+rows]
    imul rcx,rdx
    lea rax,[rax+rcx*2]
    imul rdx,[r12+hc_dim],40
    add rax,rdx
    cmp rax,[r12+payload]
    jne fail
    cmp rax,max_payload
    ja oversize
    ret

; R12 is the current frame, R13 its payload cursor, RBX the transfer size.
; The same logical page moves by the change in length of each earlier plane.
; EAX selects the previous frame (1) or the frame before it (2).
lookup:
    mov rsi,[bases+rax*8-8]
    test rsi,rsi
    jz .miss
    mov edx,[rsi+rows]
    lea ecx,[rbp+256]
    cmp edx,ecx
    jb .miss
    mov ecx,[r12+rows]
    sub rdx,rcx
    imul rdx,[r12+stride]
    imul rdx,r15
    add rsi,rdx
    add rsi,r13
    sub rsi,r12
    ret
.miss:
    xor esi,esi
    ret

page:
    cmp byte [unpack],0
    jne .decode
    mov eax,1
.match:
    call lookup
    test rsi,rsi
    jz .older
    mov rdi,r13
    mov rcx,rbx
    shr rcx,3
    repe cmpsq
    je .emit
.older:
    inc eax
    cmp eax,2
    jbe .match
    xor eax,eax
.emit:
    mov [selector],al
    mov edi,selector
    mov esi,1
    call write
    cmp byte [selector],0
    je literal
    add r13,rbx
    ret
.decode:
    mov edi,selector
    mov esi,1
    call read
    movzx eax,byte [selector]
    test eax,eax
    jz literal
    cmp eax,2
    ja fail
    call lookup
    test rsi,rsi
    jz fail
    mov rdi,r13
    mov rcx,rbx
    shr rcx,3
    rep movsq
    mov r13,rdi
    ret

literal:
    mov rdi,r13
    mov rsi,rbx
    add r13,rbx
    cmp byte [unpack],0
    je write
read:
    call abi_read_exact
    cmp eax,1
    jne short_frame
    ret
write:
    call abi_write_exact
    test eax,eax
    js fail
    ret

verify:
    mov edi,ctx
    call sha256_init
    mov edi,ctx
    mov rsi,r12
    mov rdx,[r12+payload]
    add rdx,header_size
    shr rdx,6
    call sha256_blocks
    mov edi,ctx
    mov rcx,[r12+payload]
    add rcx,header_size
    lea rsi,[r12+rcx]
    mov edx,ecx
    and edx,63
    sub rsi,rdx
    mov r8d,digest
    call sha256_final
    mov rdi,[r12+payload]
    lea rdi,[r12+rdi+header_size]
    mov esi,digest
    mov ecx,4
    repe cmpsq
    jne fail
    ret

oversize:
    mov esi,oversize_msg
    mov edx,oversize_len
    jmp report
short_frame:
    mov esi,short_msg
    mov edx,short_len
    jmp report
bad_args:
    mov esi,usage
    mov edx,usage_len
    jmp report
fail:
    mov esi,error
    mov edx,error_len
report:
    mov eax,1
    mov edi,2
    syscall
    mov edi,1
    jmp exit
done:
    xor edi,edi
exit:
    mov eax,60
    syscall
