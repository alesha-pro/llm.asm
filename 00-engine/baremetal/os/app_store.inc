; ============================================================================
; os/app_store.inc - apps kept on the USB drive's data partition (or boot partition)
;
; The apps of os/app_fs.inc live in RAM. These calls write them to files in
; the directory LLMASM of the partition drivers/usb_storage/usb_msc.inc chose
; (LLM_ASM_DATA when present, else the boot partition) via drivers/usb_storage/fat.inc
; and read them back, so that an app is still there after the power was off.
;
;   app_store_save(edi = slot, 0 to 15) -> eax = 0, FAT_E_* or APP_E_*
;   app_store_save_all()                -> eax = apps saved, edx = apps not saved
;       All but the built-in starter app, while that is unchanged.
;   app_store_load(rsi = name, ecx = length, r9d = 1 open it) -> eax
;       The saved app into the registry, in place of what RAM holds.
;   app_store_load_all()                -> eax = apps loaded, edx = files that
;       are app files but could not be loaded. Writes nothing. For boot.
;   app_store_err_text(eax)             -> rsi = a sentence
;
; A file is the app's source under one line with its name:
;       // llm.asm app: <name>                  in NAME.C   (lang "c")
;       <!-- llm.asm app: <name> -->            in NAME.HTM (lang "web")
; A .C or .HTM file without that line is an app too, named as the file is, in
; lower case: one written or edited on another computer.
;
; The file's name is the app's name in upper case if that is 1 to 8 of
; a-z 0-9 _ -. Any other name gives four characters of it (letters and digits,
; _ for the rest) and four hex digits of a hash of all of it. Two apps can so
; ask for one file: a file whose first line names another app is not
; overwritten (APP_E_CLASH), nor loaded as this one.
;
; Names that can be saved: 1 to 31 printable ASCII characters, without < and >.
;
; Every call leaves the FAT driver in the root directory.
;
; Needs os/app_fs.inc (app_meta_ptr, app_src_ptr, app_fs_write, app_fs_is_builtin, AM_*, APP_*)
; and drivers/usb_storage/fat.inc.
; ============================================================================

%define APP_E_CLASH     20              ; the file belongs to another app
%define APP_E_LANG      21              ; not a C or web app
%define APP_E_COMPILE   22              ; loaded, and the registry refused it (app_last_err says why)
%define APP_STORE_CAP   (APP_SRC_CAP+128)   ; the largest file of ours
%define APP_STORE_PAGE  64              ; files listed at a time

k_as_dir:       db 'LLMASM',0
k_as_hdr_c:     db '// llm.asm app: '
K_AS_HDR_C_LEN  equ $-k_as_hdr_c
k_as_hdr_web:   db '<!-- llm.asm app: '
K_AS_HDR_WEB_LEN equ $-k_as_hdr_web

; ----------------------------------------------------------------------------
; app_store_file(rsi = name, ecx = length, edx = language) -> eax = 0 and
; app_store_fname, or FAT_E_NAME, APP_E_LANG
; ----------------------------------------------------------------------------
app_store_file:
    push rbx
    push r12
    push r13
    mov r12,rsi
    mov r13d,ecx
    mov ebx,edx
    cmp ebx,APP_LANG_C
    je .lang_ok
    cmp ebx,APP_LANG_WEB
    jne .lang
.lang_ok:
    test r13d,r13d
    jz .bad
    cmp r13d,31
    ja .bad
    xor eax,eax
.printable:
    movzx edx,byte [r12+rax]
    cmp dl,0x20
    jb .bad
    cmp dl,0x7E
    ja .bad
    cmp dl,'<'
    je .bad
    cmp dl,'>'
    je .bad
    inc eax
    cmp eax,r13d
    jb .printable
    lea rdi,[app_store_fname]
    cmp r13d,8
    ja .hashed
    xor eax,eax                         ; all of a-z 0-9 _ - : the name itself
.plain:
    movzx edx,byte [r12+rax]
    cmp dl,'_'
    je .plain_next
    cmp dl,'-'
    je .plain_next
    cmp dl,'0'
    jb .hashed
    cmp dl,'9'
    jbe .plain_next
    cmp dl,'a'
    jb .hashed
    cmp dl,'z'
    ja .hashed
.plain_next:
    inc eax
    cmp eax,r13d
    jb .plain
    xor eax,eax
.copy:
    movzx edx,byte [r12+rax]
    cmp dl,'a'
    jb .store
    sub dl,32
.store:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,r13d
    jb .copy
    jmp .ext
.hashed:
    xor eax,eax                         ; four characters of it
.four:
    mov dl,'_'
    cmp eax,r13d
    jae .four_store
    mov dl,[r12+rax]
    cmp dl,'0'
    jb .four_other
    cmp dl,'9'
    jbe .four_store
    cmp dl,'A'
    jb .four_other
    cmp dl,'Z'
    jbe .four_store
    cmp dl,'a'
    jb .four_other
    cmp dl,'z'
    ja .four_other
    sub dl,32
    jmp .four_store
.four_other:
    mov dl,'_'
.four_store:
    mov [rdi],dl
    inc rdi
    inc eax
    cmp eax,4
    jb .four
    mov eax,0x811C9DC5                  ; FNV-1a of all of it, folded to 16 bits
    xor ecx,ecx
.hash:
    movzx edx,byte [r12+rcx]
    xor eax,edx
    imul eax,eax,0x01000193
    inc ecx
    cmp ecx,r13d
    jb .hash
    mov edx,eax
    shr edx,16
    xor eax,edx
    mov ecx,4
.hex:
    rol ax,4
    mov edx,eax
    and edx,15
    cmp dl,10
    jb .digit
    add dl,7
.digit:
    add dl,'0'
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .hex
.ext:
    cmp ebx,APP_LANG_WEB
    je .web
    mov dword [rdi],'.C'
    jmp .ok
.web:
    mov dword [rdi],'.HTM'
    mov byte [rdi+4],0
.ok:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov eax,FAT_E_NAME
    jmp .out
.lang:
    mov eax,APP_E_LANG
    jmp .out

; ----------------------------------------------------------------------------
; app_store_ext(rsi = "NAME.EXT",0) -> eax = the language of an app file,
; 0 = not one; ecx = the length of NAME
; ----------------------------------------------------------------------------
app_store_ext:
    xor ecx,ecx
.dot:
    mov al,[rsi+rcx]
    test al,al
    jz .none
    inc ecx
    cmp al,'.'
    jne .dot
    mov eax,APP_LANG_C
    cmp word [rsi+rcx],'C'              ; with the zero
    je .ret
    mov eax,APP_LANG_WEB
    cmp dword [rsi+rcx],'HTM'
    je .ret
.none:
    xor eax,eax
.ret:
    dec ecx
    ret

; ----------------------------------------------------------------------------
; app_store_parse(rsi = the name of an app file, edx = bytes of it in
; app_store_buf) -> eax = language; app_store_name/_nlen, app_store_src/_slen
; ----------------------------------------------------------------------------
app_store_parse:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,edx
    call app_store_ext
    mov ebx,eax
    mov r14d,ecx                        ; length of the file's base name
    lea rdi,[app_store_buf]
    lea rsi,[k_as_hdr_c]
    mov ecx,K_AS_HDR_C_LEN
    cmp ebx,APP_LANG_C
    je .first
    lea rsi,[k_as_hdr_web]
    mov ecx,K_AS_HDR_WEB_LEN
.first:
    cmp r13d,ecx
    jb .unnamed
    mov edx,ecx
    repe cmpsb
    jne .unnamed
    mov ecx,r13d                        ; rdi = after the words; ecx = bytes from there
    sub ecx,edx
    xor eax,eax                         ; length of the name
.name:
    cmp eax,ecx
    jae .unnamed                        ; the file ends in the line
    movzx esi,byte [rdi+rax]
    cmp ebx,APP_LANG_C
    jne .name_web
    cmp sil,10
    jne .name_c_cr
    lea r8d,[rax+1]
    jmp .named
.name_c_cr:
    cmp sil,13
    jne .name_char
    lea r8d,[rax+2]
    cmp r8d,ecx
    ja .unnamed
    cmp byte [rdi+rax+1],10
    je .named
    jmp .unnamed
.name_web:
    lea r8d,[rax+5]
    cmp r8d,ecx
    ja .name_char
    cmp dword [rdi+rax],' -->'
    jne .name_char
    cmp byte [rdi+rax+4],10
    je .named
    lea r8d,[rax+6]
    cmp r8d,ecx
    ja .name_char
    cmp word [rdi+rax+4],0x0a0d         ; \r\n after ' -->'
    je .named
.name_char:
    cmp sil,0x20
    jb .unnamed
    cmp sil,0x7E
    ja .unnamed
    inc eax
    cmp eax,32
    jb .name
    jmp .unnamed
.named:                                 ; eax = length of the name, r8d = of the rest of the line
    test eax,eax
    jz .unnamed
    mov [app_store_nlen],eax
    lea rdx,[rdi+r8]
    mov [app_store_src],rdx
    sub ecx,r8d
    mov [app_store_slen],ecx
    mov rsi,rdi
    lea rdi,[app_store_name]
    mov ecx,eax
    rep movsb
    jmp .done
.unnamed:                               ; no first line of ours: named as the file is
    mov [app_store_nlen],r14d
    lea rax,[app_store_buf]
    mov [app_store_src],rax
    mov [app_store_slen],r13d
    lea rdi,[app_store_name]
    xor ecx,ecx
.lower:
    mov al,[r12+rcx]
    cmp al,'A'
    jb .lower_store
    cmp al,'Z'
    ja .lower_store
    add al,32
.lower_store:
    mov [rdi+rcx],al
    inc ecx
    cmp ecx,r14d
    jb .lower
.done:
    mov eax,ebx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; app_store_same(rsi = name, ecx = length) -> ZF = 1: the name app_store_parse found
app_store_same:
    cmp [app_store_nlen],ecx
    jne .ret
    lea rdi,[app_store_name]
    repe cmpsb
.ret:
    ret

; app_store_root() : the FAT driver back in the root directory. Keeps rax.
app_store_root:
    push rax
    xor esi,esi
    call fat_cd
    pop rax
    ret

; app_store_scan(rsi = name, ecx = nlen, rdi = skip_fname or 0) -> eax = 0 (found),
; FAT_E_NOTFOUND, or I/O error. When found: app_store_fname holds the matching file,
; edx = parsed language, app_store_buf/src/slen hold its parsed contents.
; Caller must already be inside /LLMASM.
app_store_scan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    mov [rsp+0],rsi                     ; target name
    mov [rsp+8],ecx                     ; target nlen
    mov [rsp+16],rdi                    ; optional skip_fname
    xor r14d,r14d                       ; files listed so far
.page:
    lea rdi,[app_store_list]
    mov ecx,APP_STORE_PAGE
    mov esi,r14d
    call fat_list
    test eax,eax
    jnz .out
    mov ebp,edx
    xor ebx,ebx
.entry:
    cmp ebx,ebp
    jae .paged
    mov eax,ebx
    shl eax,4
    lea r15,[app_store_list]
    add r15,rax
    mov rax,[r15]
    mov [app_store_fname],rax
    mov eax,[r15+8]
    mov [app_store_fname+8],eax
    lea rsi,[app_store_fname]
    call app_store_ext
    test eax,eax
    jz .next
    mov r13d,eax                        ; file's language
    mov rdi,[rsp+16]
    test rdi,rdi
    jz .read
    lea rsi,[app_store_fname]
.sk_cmp:
    mov al,[rsi]
    cmp al,[rdi]
    jne .read
    test al,al
    jz .next                            ; matches skip_fname: skip
    inc rsi
    inc rdi
    jmp .sk_cmp
.read:
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_BIG
    je .next
    cmp eax,FAT_E_NOTFOUND
    je .next
    cmp eax,FAT_E_NAME
    je .next
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    call app_store_parse
    mov r13d,eax
    mov rsi,[rsp+0]
    mov ecx,[rsp+8]
    call app_store_same
    jne .next
    mov edx,r13d
    xor eax,eax
    jmp .out
.next:
    inc ebx
    jmp .entry
.paged:
    add r14d,ebp
    cmp ebp,APP_STORE_PAGE
    je .page
    mov eax,FAT_E_NOTFOUND
.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_save(edi = slot) -> eax
; ----------------------------------------------------------------------------
app_store_save:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor r15d,r15d                       ; 1 = retire alternate-language file after fat_write
    mov ebx,edi
    call app_meta_ptr
    mov r12,rax
    mov r13d,[r12+AM_LANG]
    test r13d,r13d
    jz .none
    xor r14d,r14d                       ; length of its name
.length:
    cmp byte [r12+r14],0
    je .file
    inc r14d
    jmp .length
.file:
    mov rsi,r12
    mov ecx,r14d
    mov edx,r13d
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]           ; is the file there, and whose?
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    cmp eax,FAT_E_NOTFOUND
    je .build
    cmp eax,FAT_E_BIG                   ; larger than any of ours
    je .clash
    test eax,eax
    jnz .back
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r14d
    call app_store_same
    jne .clash
.build:
    ; Check whether any other file in /LLMASM (alternate language or imported
    ; filename like MYPROG~1.C) already owns this app name; remember to retire
    ; it only after fat_write succeeds.
    push qword [app_store_fname+8]
    push qword [app_store_fname]
    mov rsi,r12
    mov ecx,r14d
    mov rdi,rsp
    call app_store_scan
    cmp eax,FAT_E_NOTFOUND
    je .alt_chk_done
    test eax,eax
    jz .alt_chk_found
    pop qword [app_store_fname]
    pop qword [app_store_fname+8]
    jmp .back
.alt_chk_found:
    mov r15d,1                          ; stale file(s) owned by this app: retire after fat_write
.alt_chk_done:
    pop qword [app_store_fname]
    pop qword [app_store_fname+8]
    lea rdi,[app_store_buf]
    lea rsi,[k_as_hdr_c]
    mov ecx,K_AS_HDR_C_LEN
    cmp r13d,APP_LANG_C
    je .line
    lea rsi,[k_as_hdr_web]
    mov ecx,K_AS_HDR_WEB_LEN
.line:
    rep movsb
    mov rsi,r12
    mov ecx,r14d
    rep movsb
    cmp r13d,APP_LANG_C
    je .line_end
    mov dword [rdi],' -->'
    add rdi,4
.line_end:
    mov byte [rdi],10
    inc rdi
    push rdi
    mov edi,ebx
    call app_src_ptr
    pop rdi
    mov rsi,rax
    mov ecx,[r12+AM_SRC_LEN]
    rep movsb
    lea rax,[app_store_buf]
    mov rdx,rdi
    sub rdx,rax
    lea rsi,[app_store_fname]
    mov rdi,rax
    call fat_write
    test eax,eax
    jnz .back
    test r15d,r15d
    jz .back
    push qword [app_store_fname+8]
    push qword [app_store_fname]
.retire_lp:
    mov rsi,r12
    mov ecx,r14d
    mov rdi,rsp
    call app_store_scan
    cmp eax,FAT_E_NOTFOUND
    je .retire_ok
    test eax,eax
    jnz .retire_done
    lea rsi,[app_store_fname]
    call fat_delete
    test eax,eax
    jz .retire_lp
    jmp .retire_done
.retire_ok:
    xor eax,eax
.retire_done:
    pop qword [app_store_fname]
    pop qword [app_store_fname+8]
.back:
    call app_store_root
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.clash:
    mov eax,APP_E_CLASH
    jmp .back
.none:
    mov eax,FAT_E_NOTFOUND
    jmp .out

; ----------------------------------------------------------------------------
; app_store_save_all() -> eax = apps saved, edx = apps not saved
; ----------------------------------------------------------------------------
app_store_save_all:
    push rbx
    push r12
    push r13
    xor ebx,ebx
    xor r12d,r12d
    xor r13d,r13d
.slot:
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .next
    mov edi,ebx
    call app_fs_is_builtin              ; comes with every boot: a copy on the drive would only
    test eax,eax                        ; keep a newer release's version from showing
    jnz .next
    mov edi,ebx
    call app_store_save
    test eax,eax
    jz .saved
    inc r13d
    jmp .next
.saved:
    inc r12d
.next:
    inc ebx
    cmp ebx,APP_MAX_SLOTS
    jb .slot
    mov eax,r12d
    mov edx,r13d
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_load(rsi = name, ecx = length, r9d = 1 open it) -> eax
; ----------------------------------------------------------------------------
app_store_load:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,ecx
    mov r14d,r9d
    mov ebx,APP_LANG_C
.language:
    mov rsi,r12
    mov ecx,r13d
    mov edx,ebx
    call app_store_file
    test eax,eax
    jnz .out
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .out
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    test eax,eax
    jz .have
    cmp eax,FAT_E_NOTFOUND
    je .other
    cmp eax,FAT_E_BIG
    je .other
    jmp .back
.have:
    lea rsi,[app_store_fname]
    call app_store_parse
    mov rsi,r12
    mov ecx,r13d
    call app_store_same
    jne .other                          ; another app's file
.have_parsed:
    call app_store_root
    mov rdi,r12
    mov esi,r13d
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    mov r8d,ebx
    mov r9d,r14d
    call app_fs_write
    cmp eax,0
    mov eax,0
    jge .out
    mov eax,APP_E_COMPILE
    jmp .out
.other:
    cmp ebx,APP_LANG_WEB
    je .scan_alt
    mov ebx,APP_LANG_WEB
    jmp .language
.scan_alt:
    mov rsi,r12
    mov ecx,r13d
    xor edi,edi
    call app_store_scan
    test eax,eax
    jnz .back
    mov ebx,edx
    jmp .have_parsed
.none:
    mov eax,FAT_E_NOTFOUND
.back:
    call app_store_root
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_load_all() -> eax = apps loaded, edx = app files not loaded
; ----------------------------------------------------------------------------
app_store_load_all:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    xor r12d,r12d                       ; loaded
    xor r13d,r13d                       ; not loaded
    xor r14d,r14d                       ; files listed so far
    lea rsi,[k_as_dir]
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .done
.page:
    lea rdi,[app_store_list]
    mov ecx,APP_STORE_PAGE
    mov esi,r14d
    call fat_list
    test eax,eax
    jnz .done
    mov ebp,edx
    xor ebx,ebx
.file:
    cmp ebx,ebp
    jae .paged
    mov eax,ebx
    shl eax,4
    lea r15,[app_store_list]
    add r15,rax
    mov rax,[r15]                       ; "NAME.EXT" and a zero: the byte after the 12 is never
    mov [app_store_fname],rax           ; written to
    mov eax,[r15+8]
    mov [app_store_fname+8],eax
    lea rsi,[app_store_fname]
    call app_store_ext
    test eax,eax
    jz .next
    lea rsi,[app_store_fname]
    lea rdi,[app_store_buf]
    mov edx,APP_STORE_CAP
    call fat_read
    test eax,eax
    jnz .failed
    lea rsi,[app_store_fname]
    call app_store_parse
    mov r8d,eax
    lea rdi,[app_store_name]
    mov esi,[app_store_nlen]
    mov rdx,[app_store_src]
    mov ecx,[app_store_slen]
    xor r9d,r9d
    call app_fs_write
    cmp eax,0
    jl .failed
    inc r12d
    jmp .next
.failed:
    inc r13d
.next:
    inc ebx
    jmp .file
.paged:
    add r14d,ebp
    cmp ebp,APP_STORE_PAGE
    je .page
.done:
    call app_store_root
    mov eax,r12d
    mov edx,r13d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_store_err_text(eax = FAT_E_* or APP_E_*) -> rsi = a sentence
; ----------------------------------------------------------------------------
app_store_err_text:
    lea rsi,[k_as_e_clash]
    cmp eax,APP_E_CLASH
    je .ret
    lea rsi,[k_as_e_lang]
    cmp eax,APP_E_LANG
    je .ret
    lea rsi,[k_as_e_compile]
    cmp eax,APP_E_COMPILE
    je .ret
    lea rsi,[k_as_e_name]
    cmp eax,FAT_E_NAME
    je .ret
    lea rsi,[k_as_e_notfound]
    cmp eax,FAT_E_NOTFOUND
    je .ret
    lea rsi,[k_as_e_nodrive]
    cmp eax,FAT_E_NOTMOUNTED
    je .ret
    jmp fat_err_text
.ret:
    ret

k_as_e_clash:    db `another app is saved in the same file; give this app a different name`,0
k_as_e_lang:     db `only C and web apps can be saved`,0
k_as_e_compile:  db `the saved app was read but could not be installed`,0
k_as_e_name:     db `an app with this name cannot be saved: use 1 to 31 plain ASCII characters, no < or >`,0
k_as_e_notfound: db `no such app is saved on the boot drive`,0
k_as_e_nodrive:  db `no USB boot drive with a usable file system; apps stay in RAM only`,0
