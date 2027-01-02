; tests/native_app_store.asm - os/app_store.inc as a Linux shared library, over
; the real FAT driver and the disk of tests/native_fat.asm, with a stand-in
; for the app registry (os/app_fs.inc, which needs the compiler and the
; window manager). tests/test_app_store.py loads it.
;
; The stand-in keeps what os/app_fs.inc keeps (name, language, status, source,
; in the same places) and "compiles" C by refusing any source that contains
; #error.

%include "tests/native_fat.asm"         ; the disk, fat.inc and their t_* calls
%include "build/app_fs_defs.inc"        ; the %defines of os/app_fs.inc (the Makefile cuts them out)

section .text

global t_as_reset, t_as_put, t_as_meta, t_as_src, t_as_fname
global t_as_save, t_as_save_all, t_as_load, t_as_load_all, t_as_text, t_as_ext

%include "os/app_store.inc"

; ---- the registry ------------------------------------------------------------
app_meta_ptr:
    mov eax,edi
    shl rax,8
    lea rcx,[app_meta]
    add rax,rcx
    ret

app_src_ptr:
    mov eax,edi
    shl rax,14
    lea rcx,[app_src_pool]
    add rax,rcx
    ret

; app_fs_find(rdi = name, esi = length) -> eax = slot or -1
app_fs_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    xor ebx,ebx
.slot:
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .next
    cmp byte [rax+r13],0                ; the same length,
    jne .next
    mov rsi,r12
    mov rdi,rax
    mov ecx,r13d
    repe cmpsb                          ; the same bytes
    jne .next
    mov eax,ebx
    jmp .out
.next:
    inc ebx
    cmp ebx,APP_MAX_SLOTS
    jb .slot
    mov eax,-1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; app_fs_write(rdi = name, esi = length, rdx = source, ecx = length, r8d = language,
;              r9d = open) -> eax = slot, or -1 with a sentence in app_last_err
app_fs_write:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov r15d,ecx
    mov ebp,r8d
    push r9
    mov byte [app_last_err],0
    test r13d,r13d
    jz .refuse
    cmp r13d,31
    jbe .name_ok
    mov r13d,31
.name_ok:
    cmp r15d,APP_SRC_CAP-1
    jae .refuse
    mov rdi,r12
    mov esi,r13d
    call app_fs_find
    mov ebx,eax
    cmp eax,0
    jge .slot
    xor ebx,ebx
.free:
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .slot
    inc ebx
    cmp ebx,APP_MAX_SLOTS
    jb .free
    jmp .refuse
.slot:
    mov edi,ebx
    call app_meta_ptr
    mov rdi,rax
    push rax
    mov rsi,r12
    mov ecx,r13d
    rep movsb
    mov byte [rdi],0
    pop rax
    mov [rax+AM_LANG],ebp
    mov [rax+AM_SRC_LEN],r15d
    mov dword [rax+AM_STATUS],APP_ST_READY
    mov rcx,[rsp]
    mov [rax+240],ecx                   ; open, as asked (the registry has no such field)
    push rax
    mov edi,ebx
    call app_src_ptr
    mov rdi,rax
    mov rsi,r14
    mov ecx,r15d
    rep movsb
    mov byte [rdi],0
    pop rax
    cmp ebp,APP_LANG_C
    jne .done
    xor ecx,ecx                         ; "#error" anywhere: it does not compile
.scan:
    lea edx,[rcx+6]
    cmp edx,r15d
    ja .done
    cmp dword [r14+rcx],'#err'
    jne .scan_next
    cmp word [r14+rcx+4],'or'
    je .broken
.scan_next:
    inc ecx
    jmp .scan
.broken:
    mov dword [rax+AM_STATUS],APP_ST_ERROR
    mov rax,'Line 1: '
    mov [app_last_err],rax
    mov dword [app_last_err+8],'#err'
    mov dword [app_last_err+12],'or'
.refuse:
    mov eax,-1
    jmp .out
.done:
    mov eax,ebx
.out:
    pop r9
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; app_fs_is_builtin(edi = slot) -> eax = 1: "sysmon" with the source "int builtin;"
app_fs_is_builtin:
    push rbx
    mov ebx,edi
    call app_meta_ptr
    cmp dword [rax+AM_SRC_LEN],12
    jne .no
    cmp dword [rax],'sysm'
    jne .no
    cmp dword [rax+4],'on'
    jne .no
    mov edi,ebx
    call app_src_ptr
    mov rcx,'int buil'
    cmp [rax],rcx
    jne .no
    cmp dword [rax+8],'tin;'
    jne .no
    mov eax,1
.out:
    mov edi,-1                          ; as the real one does not keep it
    pop rbx
    ret
.no:
    xor eax,eax
    jmp .out

; The callee-saved registers hold something else than zero when the code under test starts.
%macro POISON 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,0x1111111111111111
    mov rbp,0x2222222222222222
    mov r12,0x3333333333333333
    mov r13,0x4444444444444444
    mov r14,0x5555555555555555
    mov r15,0x6666666666666666
%endmacro
%macro UNPOISON 0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
%endmacro

; ---- for Python (System V calls) ---------------------------------------------
t_as_reset:
    lea rdi,[app_meta]
    mov ecx,APP_MAX_SLOTS*APP_META_SZ
    xor eax,eax
    rep stosb
    ret

; t_as_put(name, length, source, length, language, open) -> slot or -1
t_as_put:
    jmp app_fs_write

t_as_meta:
    jmp app_meta_ptr
t_as_src:
    jmp app_src_ptr

; t_as_fname(name, length, language, out[13]) -> code
t_as_fname:
    push rcx
    mov ecx,esi
    mov rsi,rdi
    call app_store_file
    pop rdi
    lea rsi,[app_store_fname]
    mov ecx,13
    rep movsb
    ret

; t_as_save(slot) -> code
t_as_save:
    POISON
    call app_store_save
    UNPOISON
    ret

; t_as_save_all(&failed) -> saved
t_as_save_all:
    POISON
    push rdi
    call app_store_save_all
    pop rdi
    mov [rdi],edx
    UNPOISON
    ret

; t_as_ext(file name) -> language, 0 = no app file
t_as_ext:
    mov rsi,rdi
    jmp app_store_ext

; t_as_load(name, length, open) -> code
t_as_load:
    POISON
    mov r9d,edx
    mov ecx,esi
    mov rsi,rdi
    call app_store_load
    UNPOISON
    ret

; t_as_load_all(&failed) -> loaded
t_as_load_all:
    POISON
    push rdi
    call app_store_load_all
    pop rdi
    mov [rdi],edx
    UNPOISON
    ret

; t_as_text(code) -> sentence
t_as_text:
    mov eax,edi
    call app_store_err_text
    mov rax,rsi
    ret

section .bss
app_meta:       resb APP_MAX_SLOTS*APP_META_SZ
app_src_pool:   resb APP_MAX_SLOTS*APP_SRC_CAP
app_last_err:   resb APP_ERR_CAP
%include "os/app_store_state.inc"
