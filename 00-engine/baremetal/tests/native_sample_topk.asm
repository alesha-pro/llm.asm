; Host test for the sampler's single-pass top-k (kernels/sm86/qwen35-moe/
; host_sampling.asm): without a gate, sample_logits keeps only the k best
; logits. With a gate that refuses nothing it orders the whole vocabulary.
; Both must draw the same token from the same random state. Logits come from
; an LCG: few distinct values (ties, +0 and -0) or a wide spread; vocabulary
; sizes that are and are not a multiple of 4; the last cases have NaN among
; the logits. Exit code 0 = pass, else the failing case.
bits 64
default rel
global _start
extern exp_f64

section .text
%include "host_sampling.asm"

; What host_sampling.asm expects from the engine around it
gpu_dma_copy:
    ret
gpu_alloc:                              ; no system memory buffer: sample_logits copies [stage]
    xor eax,eax
    ret
next_option:
parse_f32:
usage_error:
sys_print_u64:
sys_write_str:
success:
decode_step_and_head:
.capacity:
    mov edi,99
    jmp exit

pass_gate:                              ; refuses nothing: forces the full heap
    mov eax,1
    ret

; Fill test_buf: ecx = count, esi = 0 for 23 values -5.5..5.5 (0 as +0 or -0),
; 1 for a spread over -8..8, 2 for the spread with a NaN (either sign) in
; about one token of 32.
fill:
    push rbx
    xor ebx,ebx
.l:
    cmp ebx,ecx
    jae .done
    mov rax,[lcg]
    mov rdx,6364136223846793005
    imul rax,rdx
    mov rdx,1442695040888963407
    add rax,rdx
    mov [lcg],rax
    mov r8,rax
    test esi,esi
    jnz .spread
    shr rax,33
    xor edx,edx
    mov r9d,23
    div r9
    sub edx,11
    jnz .value
    xor eax,eax
    bt r8,20
    setc al
    shl eax,31                          ; +0 or -0
    mov [test_buf+rbx*4],eax
    jmp .next
.value:
    cvtsi2ss xmm0,edx
    mulss xmm0,[half]
    movss [test_buf+rbx*4],xmm0
    jmp .next
.spread:
    shr rax,40
    cvtsi2ss xmm0,eax
    mulss xmm0,[spread]
    subss xmm0,[eight]
    movss [test_buf+rbx*4],xmm0
    cmp esi,2
    jne .next
    test r8d,31 << 20
    jnz .next
    mov eax,0xff800000                  ; quiet NaN, sign from the LCG
    shr r8,34
    rcr eax,1
    mov [test_buf+rbx*4],eax
.next:
    inc ebx
    jmp .l
.done:
    pop rbx
    ret

%assign case 0
%macro TRIAL 5                          ; k, vocabulary, fill mode, temperature, top-p
%assign case case+1
    mov ecx,%2
    mov esi,%3
    call fill
    mov dword [sample_k],%1
    mov qword [vocab],%2
    mov dword [temperature],__?float32?__(%4)
    mov dword [sample_p],__?float32?__(%5)
    mov ebp,25
%%draw:
    mov rax,[seed]
    mov rdx,0x9e3779b97f4a7c15
    add rax,rdx
    mov [seed],rax
    mov [rng_state],rax
    mov qword [sample_gate],0
    call sample_logits
    mov ebx,eax
    mov rax,[seed]
    mov [rng_state],rax
    lea rax,[pass_gate]
    mov [sample_gate],rax
    call sample_logits
    mov edi,case
    cmp eax,ebx
    jne exit
    dec ebp
    jnz %%draw
%endmacro

_start:
    lea rax,[test_buf]
    mov [stage],rax
%assign mode 0
%rep 2
    TRIAL 1,5000,mode,0.6,1.0
    TRIAL 2,4999,mode,0.6,1.0
    TRIAL 3,7,mode,1.0,1.0
    TRIAL 20,5000,mode,0.6,0.95
    TRIAL 20,4997,mode,1.5,1.0
    TRIAL 40,5000,mode,0.6,0.9
    TRIAL 40,4998,mode,0.6,1.0
    TRIAL 64,5000,mode,1.0,1.0
    TRIAL 255,5000,mode,0.6,1.0
    TRIAL 256,4999,mode,1.0,0.8
    TRIAL 257,5000,mode,0.6,1.0         ; above SAMPLE_TOPK_MAX: both full
    TRIAL 8,8,mode,1.0,1.0              ; k = vocabulary: both full
    TRIAL 4,5,mode,1.0,1.0              ; the scan starts at token 4: a tail only
    TRIAL 4,9,mode,1.0,1.0              ; one block of 4 and a tail
%assign mode mode+1
%endrep
    ; NaN: the block compare must hand it to the exact key compare, which
    ; puts +NaN above every number and -NaN below
    TRIAL 1,5000,2,0.6,1.0
    TRIAL 4,9,2,1.0,1.0
    TRIAL 40,4998,2,0.6,1.0
    TRIAL 256,4999,2,1.0,0.8
    xor edi,edi
exit:
    mov eax,60
    syscall

section .data
lcg:    dq 0x243f6a8885a308d3
seed:   dq 0x13198a2e03707344
half:   dd 0.5
spread: dd 0x35800000                   ; 2^-20: 24 bits -> 0..16
eight:  dd 8.0
newline: db 10,0

section .bss
alignb 64
test_buf:  resd 8192                    ; sample_logits copies whole 64-byte blocks
stage:     resq 1
logits:    resq 1
vocab:     resq 1
position:  resq 1
max_seq:   resq 1
gen_count: resq 1
first_id:  resd 1
