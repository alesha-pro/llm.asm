; net/http_buf.inc - bounded text output into a buffer, and JSON string
; escaping. Part of net/http_openai.inc, kept apart so that other code and
; its host tests can use the same routines.

; ----------------------------------------------------------------------------
; Buffer append helpers (all bounds-checked against r14 = dst_end):
;   rdi = cursor, r14 = dst_end -> returns updated rdi
; ----------------------------------------------------------------------------
http_buf_puts:
    push rsi
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    pop rsi
    ret

http_buf_putn:
    push rcx
    push rsi
    mov rcx,r14
    sub rcx,rdi
    jbe .done
    cmp rdx,rcx
    cmova rdx,rcx
    mov rcx,rdx
    rep movsb
.done:
    pop rsi
    pop rcx
    ret

http_buf_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .emit
.div:
    test rax,rax
    jz .emit
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.emit:
    mov rsi,rbx
    call http_buf_puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

http_buf_fixed1:
    push rbx
    push rcx
    push rdx
    xor edx,edx
    mov ecx,10
    div rcx                             ; rax=int, rdx=tenths
    mov rbx,rdx
    call http_buf_u64
    cmp rdi,r14
    jae .done
    mov byte [rdi],'.'
    inc rdi
    cmp rdi,r14
    jae .done
    add bl,'0'
    mov [rdi],bl
    inc rdi
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; json_escape_append(rdi=dst, r14=dst_end, rsi=src, rdx=src_len) -> rdi
; Escapes ", \, \n, \r, \t, and control bytes < 0x20 as \u00XX.
; ----------------------------------------------------------------------------
json_escape_append:
    push rbx
    push rcx
    push rsi
    push rdx
    mov rcx,rdx
.lp:
    test rcx,rcx
    jz .done
    movzx eax,byte [rsi]
    inc rsi
    dec rcx
    cmp al,'"'
    je .esc_q
    cmp al,'\'
    je .esc_bs
    cmp al,10
    je .esc_n
    cmp al,13
    je .esc_r
    cmp al,9
    je .esc_t
    cmp al,32
    jb .esc_u
    cmp al,0xc0                         ; UTF-8 lead byte: check whole codepoint fits
    jb .raw_one
    mov ebx,2
    cmp al,0xe0
    jb .utf8_chk
    mov ebx,3
    cmp al,0xf0
    jb .utf8_chk
    mov ebx,4
.utf8_chk:
    lea rdx,[rdi+rbx]
    cmp rdx,r14
    ja .trunc
    mov [rdi],al
    inc rdi
    jmp .lp
.raw_one:
    cmp rdi,r14
    jae .trunc
    mov [rdi],al
    inc rdi
    jmp .lp
.esc_q:
    mov bl,'"'
    jmp .two
.esc_bs:
    mov bl,'\'
    jmp .two
.esc_n:
    mov bl,'n'
    jmp .two
.esc_r:
    mov bl,'r'
    jmp .two
.esc_t:
    mov bl,'t'
.two:
    lea rax,[rdi+2]
    cmp rax,r14
    ja .trunc
    mov byte [rdi],'\'
    mov [rdi+1],bl
    add rdi,2
    jmp .lp
.esc_u:
    lea rbx,[rdi+6]
    cmp rbx,r14
    ja .trunc
    mov dword [rdi],'\u00'              ; little-endian: '\','u','0','0'
    mov edx,eax
    shr edx,4
    and edx,0xf
    add dl,'0'
    cmp dl,'9'
    jbe .h1
    add dl,39                           ; lowercase a-f
.h1:
    mov [rdi+4],dl
    and eax,0xf
    add al,'0'
    cmp al,'9'
    jbe .h2
    add al,39
.h2:
    mov [rdi+5],al
    add rdi,6
    jmp .lp
.done:
    xor eax,eax
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret
.trunc:
    mov eax,1
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret
