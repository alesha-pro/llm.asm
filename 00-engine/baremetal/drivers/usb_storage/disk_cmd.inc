; ============================================================================
; drivers/usb_storage/disk_cmd.inc - the boot drive: what the loader knows of
; it before ExitBootServices, and the shell's "disk" command.
; ============================================================================

; boot_part_note(rdi = the handle of the device this image was loaded from):
; remember which partition that is (boot_part_*), from the device path the
; firmware gives. Called before ExitBootServices. Leaves boot_part_sigtype 0
; when the image did not come from a partition of a disk (a CD, the network).
boot_part_note:
    push rbx
    mov byte [boot_part_sigtype],0
    mov qword [boot_dp],0
    lea rsi,[devpath_guid]
    lea rdx,[boot_dp]
    boot_call 152                       ; HandleProtocol
    test rax,rax
    js .out
    mov rbx,[boot_dp]
    test rbx,rbx
    jz .out
    mov ecx,64                          ; nodes looked at
.node:
    movzx eax,word [rbx+2]              ; node length
    cmp eax,4
    jb .out
    cmp byte [rbx],0x7f                 ; end of the path
    je .out
    cmp word [rbx],0x0104               ; Media Device Path, Hard Drive
    jne .next
    cmp eax,42
    jb .next
    mov dl,[rbx+41]                     ; signature type: 1 MBR, 2 GUID
    cmp dl,1
    je .take
    cmp dl,2
    jne .next
.take:
    mov rax,[rbx+8]                     ; partition start
    mov [boot_part_start],rax
    mov rax,[rbx+24]
    mov [boot_part_sig],rax
    mov rax,[rbx+32]
    mov [boot_part_sig+8],rax
    mov [boot_part_sigtype],dl
    jmp .out
.next:
    add rbx,rax
    dec ecx
    jnz .node
.out:
    pop rbx
    ret

; disk_report: the boot drive's file system is taken into use, and one line
; says what was found. Nothing when there is no boot drive.
disk_report:
    cmp byte [msc_ready],0
    je .ret
    call fat_mount
    mov [fat_mount_err],al
    jmp disk_cmd.have
.ret:
    ret

; Shell command "disk"
disk_cmd:
    cmp byte [msc_ready],0
    jne .have
    say k_disk_none
    movzx eax,byte [msc_probe_err]
    test eax,eax
    jz .nl
    cmp eax,MSC_P_OTHER
    je .other
    cmp eax,MSC_P_NOHID
    je .nohid
    push rax
    say k_disk_sep
    pop rax
    call msc_err_text
    mov rdi,rsi
    call puts
    jmp .nl
.nohid:
    say k_disk_nohid
    jmp .nl
.other:
    say k_disk_other
.nl:
%ifdef USB_MSC_SELFTEST
    say k_dt_boot
    movzx eax,byte [boot_part_sigtype]
    call print_dec
    mov al,' '
    call emit
    mov rax,[boot_part_start]
    call print_dec
    mov al,' '
    call emit
    mov rax,[boot_part_sig]
    call hex
    mov rax,[boot_part_sig+8]
    call hex
    mov al,' '
    call emit
    mov rax,[msc_blocks]
    call print_dec
%endif
    jmp nl
.have:
    say k_disk_hdr
    lea rdi,[msc_name]
    call puts
    say k_disk_sep
    mov rax,[msc_blocks]
    shr rax,11
    call print_dec
    lea rdi,[k_disk_part]
    cmp byte [msc_part_is_data],0
    je .part_lbl
    lea rdi,[k_disk_data_part]
.part_lbl:
    call puts
    mov rax,[msc_part_lba]
    call print_dec
    say k_disk_open
    mov rax,[msc_part_secs]
    shr rax,11
    call print_dec
    say k_disk_mib
    movzx eax,byte [fat_mount_err]
    test eax,eax
    jnz .no_files
    lea rdi,[k_disk_fat32]
    cmp byte [fat_type],32
    je .files
    lea rdi,[k_disk_fat16]
.files:
    call puts
    say k_disk_close
    ret
.no_files:
    push rax
    say k_disk_nofiles
    pop rax
    call fat_err_text
    mov rdi,rsi
    call puts
    say k_disk_close
    ret

%ifdef USB_MSC_SELFTEST
; Shell command "disktest" (test builds only): writes and reads back 20 blocks
; at DISKTEST_LBA, which is in the gap before the first partition, then makes
; the drive stall and recovers. Prints DISKTEST PASS, or DISKTEST FAIL <step>.
%define DISKTEST_LBA 1000
; Shell command "usbscan" (test builds only): start the USB controller over and
; take the first drive with an EFI System Partition, whatever was booted from.
; For a drive plugged in after boot.
usbscan_cmd:
    mov byte [boot_part_sigtype],0
    call xhci_kbd_init
    cmp byte [msc_ready],0
    je disk_cmd
    jmp disk_report

; Shell command "fattest" (test builds only): on the boot partition, makes the
; directory LLMTEST, writes a file of 5000 bytes there and reads it back,
; replaces it with a line of text, writes and deletes a second file, and checks
; that the directory then lists the one file. Prints FATTEST PASS, or
; FATTEST FAIL <step> <FAT_E_* code>.
fattest_cmd:
    push rbx
    push r12
    mov ebx,1                           ; 1: the file system is in use
    call fat_mount
    test eax,eax
    jnz .fail
    inc ebx                             ; 2: the directory, made if it is not there
    lea rsi,[k_ft_dir]
    mov edi,1
    call fat_cd
    test eax,eax
    jnz .fail
    inc ebx                             ; 3: 5000 bytes
    lea rdi,[disktest_a]
    xor ecx,ecx
.pattern:
    imul eax,ecx,13
    add eax,5
    mov [rdi+rcx],al
    inc ecx
    cmp ecx,5000
    jb .pattern
    lea rsi,[k_ft_file]
    mov edx,5000
    call fat_write
    test eax,eax
    jnz .fail
    inc ebx                             ; 4: and back
    lea rsi,[k_ft_file]
    lea rdi,[disktest_b]
    mov edx,20*512
    call fat_read
    test eax,eax
    jnz .fail
    mov eax,99                          ; not what was written
    cmp edx,5000
    jne .fail
    lea rsi,[disktest_a]
    lea rdi,[disktest_b]
    mov ecx,5000
    repe cmpsb
    jne .fail
    inc ebx                             ; 5: replaced by a line of text
    lea rsi,[k_ft_file]
    lea rdi,[k_ft_text]
    mov edx,k_ft_text_len
    call fat_write
    test eax,eax
    jnz .fail
    inc ebx                             ; 6: a second file comes and goes
    lea rsi,[k_ft_tmp]
    lea rdi,[disktest_a]
    mov edx,700
    call fat_write
    test eax,eax
    jnz .fail
    lea rsi,[k_ft_tmp]
    call fat_delete
    test eax,eax
    jnz .fail
    inc ebx                             ; 7: one file is listed, with its size
    lea rdi,[fattest_list]
    mov ecx,4
    xor esi,esi
    call fat_list
    test eax,eax
    jnz .fail
    mov eax,99                          ; not what was written
    cmp edx,1
    jne .fail
    cmp dword [fattest_list+12],k_ft_text_len
    jne .fail
    inc ebx                             ; 8: the text, read back
    lea rsi,[k_ft_file]
    lea rdi,[disktest_b]
    mov edx,20*512
    call fat_read
    test eax,eax
    jnz .fail
    mov eax,99                          ; not what was written
    cmp edx,k_ft_text_len
    jne .fail
    lea rsi,[k_ft_text]
    lea rdi,[disktest_b]
    mov ecx,k_ft_text_len
    repe cmpsb
    jne .fail
    inc ebx                             ; 9: back to the root
    xor esi,esi
    xor edi,edi
    call fat_cd
    test eax,eax
    jnz .fail
    say k_ft_pass
    pop r12
    pop rbx
    ret
.fail:
    mov r12d,eax
    say k_ft_fail
    mov eax,ebx
    call print_dec
    mov al,' '
    call emit
    mov eax,r12d
    call print_dec
    call nl
    pop r12
    pop rbx
    ret
disktest_cmd:
    push rbx
    mov ebx,1
    cmp byte [msc_ready],0
    je .fail
    ; 2: write a pattern over 20 blocks (three commands)
    inc ebx
    lea rdi,[disktest_a]
    xor ecx,ecx
.pat:
    imul eax,ecx,7
    add eax,3
    mov [rdi+rcx],al
    inc ecx
    cmp ecx,20*512
    jb .pat
    mov edi,DISKTEST_LBA
    mov esi,20
    lea rdx,[disktest_a]
    call msc_write
    test eax,eax
    jnz .fail
    ; 3: read it back
    inc ebx
    call .readback
    jnz .fail
    ; 4: a command the drive must refuse: it stalls the endpoint
    inc ebx
    mov rdi,[msc_io]
    mov dword [rdi],0x21212121
    mov rsi,rdi
    xor edi,edi
    mov edx,31
    mov ecx,2000
    call msc_x_bulk
    push rax
    say k_dt_bulk
    pop rax
    push rax
    call print_dec
    call nl
    pop rax
    cmp eax,MSC_X_STALL                 ; QEMU's drive stalls the packet; a real one
    je .bad_cbw_done                    ; takes it and stalls what follows
    test eax,eax
    jnz .fail
.bad_cbw_done:
    ; 5: reset recovery
    inc ebx
    call msc_x_reset
    test eax,eax
    jnz .fail
    ; 6: the drive works again
    inc ebx
    call .readback
    jnz .fail
    ; 7: a stalled endpoint alone
    inc ebx
    mov rdi,[msc_io]
    mov dword [rdi],0x21212121
    mov rsi,rdi
    xor edi,edi
    mov edx,31
    mov ecx,2000
    call msc_x_bulk
    cmp eax,MSC_X_STALL
    je .halted
    test eax,eax
    jnz .fail
    call msc_x_reset                    ; not halted: the drive wants the whole recovery
    test eax,eax
    jnz .fail
    jmp .after_halt
.halted:
    xor edi,edi
    call msc_x_clear_halt
    test eax,eax
    jnz .fail
.after_halt:
    inc ebx
    call .readback
    jnz .fail
    call msc_flush
    ; 9: the same again, left to the driver: the next read must recover by itself
    inc ebx
    mov dword [xk_s_log_n],0
    mov rdi,[msc_io]
    mov dword [rdi],0x21212121
    mov rsi,rdi
    xor edi,edi
    mov edx,31
    mov ecx,2000
    call msc_x_bulk
    call .readback
    jnz .fail
    ; 10: the block after the last one is refused
    inc ebx
    mov rdi,[msc_blocks]
    mov esi,1
    lea rdx,[disktest_b]
    call msc_read
    cmp eax,MSC_E_RANGE
    jne .fail
    say k_dt_pass
    pop rbx
    ret
.fail:
    say k_dt_fail
    mov eax,ebx
    call print_dec
    say k_dt_trace                      ; class reset, then Reset Endpoint / Configure Endpoint / CLEAR_FEATURE
    xor ebx,ebx
.trace:
    lea rax,[xk_s_trace]
    movzx eax,byte [rax+rbx]
    call print_dec
    mov al,' '
    call emit
    inc ebx
    cmp ebx,4
    jb .trace
    movzx eax,byte [msc_dead]
    call print_dec
    say k_dt_log                        ; the transfers, oldest first: endpoint.result
    mov ebx,[xk_s_log_n]
    sub ebx,32
    jae .log
    xor ebx,ebx
.log:
    cmp ebx,[xk_s_log_n]
    jae .log_end
    mov ecx,ebx
    and ecx,31
    lea rax,[xk_s_log]
    movzx eax,byte [rax+rcx*2]
    call print_dec
    mov al,'.'
    call emit
    mov ecx,ebx
    and ecx,31
    lea rax,[xk_s_log]
    movzx eax,byte [rax+rcx*2+1]
    call print_dec
    mov al,' '
    call emit
    inc ebx
    jmp .log
.log_end:
    call nl
    pop rbx
    ret
.readback:                              ; ZF = the 20 blocks read back as written
    lea rdi,[disktest_b]
    xor eax,eax
    mov ecx,20*512
    rep stosb
    mov edi,DISKTEST_LBA
    mov esi,20
    lea rdx,[disktest_b]
    call msc_read
    test eax,eax
    jnz .rb_ret
    lea rsi,[disktest_a]
    lea rdi,[disktest_b]
    mov ecx,20*512
    repe cmpsb
.rb_ret:
    ret
; ----------------------------------------------------------------------------
; apptest_cmd() - shell command "apptest": saved apps via local console /save
; and /load (os/app_store.inc), also verifying that app_save and app_load are
; rejected as model tools. Starts the app registry as a boot does, which loads
; what is saved. If the app "Self Test" did not come from the drive it is
; written in RAM and saved via /save <name> and /save (APPTEST SAVED); if it
; did, it is changed in RAM and reloaded via /load <name> (APPTEST LOADED).
; ----------------------------------------------------------------------------
apptest_cmd:
    push rbx
    call app_fs_init
    xor esi,esi
    call .args
    lea rsi,[k_tn_app_list]
    call .tool
    lea rdi,[k_at_name]
    mov esi,K_AT_NAME_LEN
    call app_fs_find
    cmp eax,0
    jge .loaded
    lea rsi,[k_at_v1]
    call .args
    lea rsi,[k_tn_app_write]
    call .tool
    lea rdx,[k_at_name_sp]              ; distinct trailing-space app ("Self Test ")
    mov ecx,K_AT_NAME_SP_LEN
    lea rsi,[k_at_v2]
    call .args_named
    lea rsi,[k_tn_app_write]
    call .tool
    lea rsi,[k_at_tn_save]              ; model tools must reject app_save / app_load
    call .tool
    lea rsi,[k_at_tn_load]
    call .tool
    lea rdi,[k_at_cmd_savesp]           ; local console /save Self Test  (exact trailing space)
    call os_try_save_load
    lea rdi,[k_at_cmd_save1]            ; local console /save Self Test
    call os_try_save_load
    lea rdi,[k_at_cmd_save]             ; local console /save (all non-default apps)
    call os_try_save_load
    lea rdi,[k_at_saved]
    call puts
    pop rbx
    ret
.loaded:
    lea rsi,[k_tn_app_read]
    call .tool
    lea rsi,[k_at_v2]
    call .args
    lea rsi,[k_tn_app_write]            ; modify "Self Test" in RAM -> V2
    call .tool
    lea rdx,[k_at_name_sp]
    mov ecx,K_AT_NAME_SP_LEN
    lea rsi,[k_at_v1]
    call .args_named
    lea rsi,[k_tn_app_write]            ; modify "Self Test " in RAM -> V1
    call .tool
    lea rdi,[k_at_cmd_loadsp]           ; /load Self Test  must restore ONLY "Self Test " -> V2
    call os_try_save_load
    xor esi,esi
    call .args
    lea rsi,[k_tn_app_read]             ; "Self Test" must still hold RAM edit V2
    call .tool
    lea rdx,[k_at_name_sp]
    mov ecx,K_AT_NAME_SP_LEN
    xor esi,esi
    call .args_named
    lea rsi,[k_tn_app_read]             ; "Self Test " must be restored to V2
    call .tool
    lea rdi,[k_at_cmd_load1]            ; /load Self Test restores "Self Test" -> V1
    call os_try_save_load
    xor esi,esi
    call .args
    lea rsi,[k_tn_app_read]
    call .tool
    lea rdi,[k_at_loaded]
    call puts
    pop rbx
    ret
.args:                                  ; rsi = the code, or 0
    lea rdx,[k_at_name]
    mov ecx,K_AT_NAME_LEN
.args_named:                            ; rdx = name, ecx = name_len, rsi = code or 0
    mov [ag_arg_name_len],ecx
    lea rdi,[ag_arg_name]
    inc ecx                             ; include NUL
.name:
    mov al,[rdx]
    mov [rdi],al
    inc rdx
    inc rdi
    dec ecx
    jnz .name
    mov word [ag_arg_lang],'c'
    mov dword [ag_arg_lang_len],1
    mov dword [ag_arg_open],0
    lea rdi,[ag_arg_code]
    xor ecx,ecx
    test rsi,rsi
    jz .code_end
.code:
    mov al,[rsi+rcx]
    test al,al
    jz .code_end
    mov [rdi+rcx],al
    inc ecx
    jmp .code
.code_end:
    mov byte [rdi+rcx],0
    mov [ag_arg_code_len],ecx
    ret
.tool:                                  ; rsi = the tool's name
    lea rdi,[ag_tool_name]
    xor ecx,ecx
.tname:
    mov al,[rsi+rcx]
    mov [rdi+rcx],al
    inc ecx
    test al,al
    jnz .tname
    dec ecx
    mov [ag_tool_name_len],ecx
    call agent_exec_tool
    lea rdi,[agent_tool_resp]
    call puts
    lea rdi,[k_at_nl]
    call puts
    ret
%endif
