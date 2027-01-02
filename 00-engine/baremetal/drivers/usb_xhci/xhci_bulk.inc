; ============================================================================
; drivers/usb_xhci/xhci_bulk.inc - the xHCI side of USB mass storage
;
; Included after xhci_kbd.inc when USB_MSC is defined. xhci_kbd.inc recognizes
; a Bulk-Only mass-storage interface while it enumerates (xk_enum returns
; XE_MSC), and this file does the rest: it configures the two bulk endpoints,
; and is the transport of drivers/usb_storage/usb_msc.inc (msc_x_bulk,
; msc_x_clear_halt, msc_x_reset, msc_x_delay).
;
; One drive, on the controller that has the keyboard. Its events share the
; event ring with the keyboard and mouse reports, so nothing here may throw an
; event away: once the HID endpoints are armed, events are taken by
; xhci_kbd_poll, which hands this file the ones that are its own (xk_s_note).
; ============================================================================

; Test builds keep the completion code of each recovery step for "disktest"
%macro XK_S_TRACE 1
%ifdef USB_MSC_SELFTEST
    mov [xk_s_trace+%1],al
%endif
%endmacro

; xk_s_note(r14 = state): the event in XS_EV_*. CF = 1: it is a command
; completion, or a transfer event of the drive, and has been noted.
; Preserves every register.
xk_s_note:
    push rax
    mov eax,[r14+XS_EV_CTL]
    shr eax,10
    and eax,0x3f
    cmp eax,33                          ; Command Completion
    je .cmd
    cmp eax,32                          ; Transfer
    jne .no
    mov eax,[r14+XS_EV_CTL]
    shr eax,24
    jz .no
    cmp eax,[r14+XS_S_SLOT]
    jne .no
    mov eax,[r14+XS_EV_CTL]
    shr eax,16
    and eax,0x1f
    mov [r14+XS_S_X_EP],eax
    mov eax,[r14+XS_EV_STS]
    mov [r14+XS_S_X_STS],eax
    mov dword [r14+XS_S_X_DONE],1
    pop rax
    stc
    ret
.cmd:
    mov rax,[r14+XS_S_C_TRB]
    test rax,rax
    jz .cmd_skip
    cmp rax,[r14+XS_EV_LO]
    jne .cmd_skip
    mov eax,[r14+XS_EV_STS]
    mov [r14+XS_S_C_STS],eax
    mov qword [r14+XS_S_C_TRB],0        ; waiter satisfied; ignore later stale completions
    mov dword [r14+XS_S_C_DONE],1
.cmd_skip:
    pop rax
    stc
    ret
.no:
    pop rax
    clc
    ret

; xk_s_pump(r14, r15): take every pending event. Keyboard and mouse reports
; go where they always go.
xk_s_pump:
    cmp byte [xhci_active],0
    je .raw
    mov byte [xhci_s_drain],1
    call xhci_kbd_poll
    mov byte [xhci_s_drain],0
    ret
.raw:                                   ; the scan is still running: no HID endpoint is armed
    call xk_evt_pop
    test eax,eax
    jz .ret
    call xk_s_note
    jmp .raw
.ret:
    ret

; xk_s_wait(edi = 0 a command completion / the DCI of a transfer, ecx = ms)
;   -> eax = the event's status dword (completion code << 24 | bytes left),
;      -1 = nothing came
xk_s_wait:
    push rbx
    push r12
    mov ebx,edi
    imul r12,rcx,20                     ; 50 us steps
.lp:
    call xk_s_pump
    test ebx,ebx
    jnz .xfer
    cmp dword [r14+XS_S_C_DONE],0
    je .nap
    mov eax,[r14+XS_S_C_STS]
    jmp .out
.xfer:
    cmp dword [r14+XS_S_X_DONE],0
    je .nap
    mov dword [r14+XS_S_X_DONE],0
    cmp ebx,[r14+XS_S_X_EP]
    jne .nap
    mov eax,[r14+XS_S_X_STS]
    jmp .out
.nap:
    mov ecx,50
    call xk_udelay
    dec r12
    jnz .lp
    mov eax,-1
.out:
    pop r12
    pop rbx
    ret

; xk_s_cmd(r8 = parameter, r9d = status, r10d = control) -> eax = 0 done,
; else the completion code (0xff = no answer). Matches the completion event by
; its Command TRB address (XS_EV_LO) and aborts a timed-out command via CRCR.CA
; before returning so late completions cannot be attributed to a later command.
xk_s_cmd:
    mov dword [r14+XS_S_C_DONE],0
    mov eax,[r14+XS_CMD_IDX]
    shl eax,4
    lea rax,[r15+XK_CMD+rax]
    mov [r14+XS_S_C_TRB],rax
    lea rdi,[r15+XK_CMD]
    lea rsi,[r14+XS_CMD_IDX]
    call xk_ring_enq
    mov rax,[r14+XS_DB]
    mov dword [rax],0
    xor edi,edi
    mov ecx,1000
    call xk_s_wait
    mov qword [r14+XS_S_C_TRB],0
    cmp eax,-1
    jne xk_s_cc
    ; Timed out: retire the outstanding command on the controller (xHCI 4.6.1.2)
    ; by asserting CRCR.CA while CRR is set, then drain until CRR clears.
    ; Use a full 64-bit CRCR read-modify-write (matching xhci_kbd.inc and
    ; xHCI 5.5) so controllers that commit CRCR on the high-dword write (such
    ; as qemu-xhci) always latch CA while preserving any readable address bits.
    push rbx
    mov rax,[r14+XS_OP]
    mov rdx,[rax+0x18]
    test edx,8                          ; CRR (Command Ring Running)?
    jz .ab_drain
    or rdx,4                            ; CA (Command Abort)
    mov [rax+0x18],rdx                  ; 64-bit CRCR write (low + high dwords)
    mov ebx,10000                       ; up to 500 ms in 50 us steps
.ab_lp:
    call xk_s_pump
    mov rax,[r14+XS_OP]
    test dword [rax+0x18],8
    jz .ab_drain
    mov ecx,50
    call xk_udelay
    dec ebx
    jnz .ab_lp
.ab_drain:
    call xk_s_pump
    pop rbx
    mov eax,0xff
    ret
xk_s_cc:                                ; status dword -> eax = 0 or the completion code
    cmp eax,-1
    je .none
    shr eax,24
    cmp eax,1
    jne .ret
    xor eax,eax
.ret:
    ret
.none:
    mov eax,0xff
    ret

; xk_s_ctrl(r8 = setup packet): a control request with no data stage to the
; drive -> eax = 0 done, else the completion code
xk_s_ctrl:
    mov dword [r14+XS_S_X_DONE],0
    mov rdi,[r14+XS_S_EP0RING]
    lea rsi,[r14+XS_S_EP0_IDX]
    mov r9d,8
    mov r10d,(2<<10)|(1<<6)             ; Setup Stage, immediate data, no data stage
    call xk_ring_enq
    mov rdi,[r14+XS_S_EP0RING]
    lea rsi,[r14+XS_S_EP0_IDX]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(4<<10)|(1<<5)|(1<<16)     ; Status Stage, IOC, IN
    call xk_ring_enq
    mov eax,[r14+XS_S_SLOT]
    mov rdx,[r14+XS_DB]
    mov dword [rdx+rax*4],1
    mov edi,1
    mov ecx,1000
    call xk_s_wait
    jmp xk_s_cc

; xk_s_epctx(ebx = DCI): give that bulk endpoint of the drive an empty ring,
; and write its Endpoint Context into the (zeroed) Input Context.
xk_s_epctx:
    push rcx
    push rdi
    lea rdi,[r15+XK_BULK_IN]
    lea rcx,[r14+XS_S_IN_IDX]
    mov edx,[r14+XS_S_IN_MPS]
    cmp ebx,[r14+XS_S_IN_DCI]
    je .ring
    lea rdi,[r15+XK_BULK_OUT]
    lea rcx,[r14+XS_S_OUT_IDX]
    mov edx,[r14+XS_S_OUT_MPS]
.ring:
    mov dword [rcx],0                   ; enqueue index
    mov dword [rcx+4],1                 ; cycle bit
    push rdi
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    pop rdi
    lea eax,[ebx+1]                     ; Endpoint Context at (DCI + 1) * context size
    imul eax,[r14+XS_CSZ]
    lea rcx,[r15+XK_INCTX+rax]
    mov dword [rcx],0
    shl edx,16
    or edx,(3<<1)|(2<<3)                ; CErr = 3, Bulk OUT
    test ebx,1
    jz .type
    or edx,(4<<3)                       ; Bulk IN (6)
.type:
    mov [rcx+4],edx
    or rdi,1                            ; dequeue cycle state
    mov [rcx+8],rdi
    mov dword [rcx+16],1024             ; average TRB length
    pop rdi
    pop rcx
    ret

; xk_s_slotctx: the drive's Slot Context into the Input Context, with Context
; Entries raised to cover its bulk endpoints
xk_s_slotctx:
    mov ecx,[r14+XS_CSZ]
    mov rsi,[r14+XS_S_DEVCTX]
    lea rdi,[r15+XK_INCTX+rcx]
    mov edx,[r14+XS_S_IN_DCI]
    cmp edx,[r14+XS_S_OUT_DCI]
    jae .max
    mov edx,[r14+XS_S_OUT_DCI]
.max:
    shl edx,27
    mov eax,[rsi]
    and eax,0x07ffffff
    or eax,edx
    mov [rdi],eax
    mov eax,[rsi+4]
    mov [rdi+4],eax
    mov eax,[rsi+8]
    mov [rdi+8],eax
    ret

; ----------------------------------------------------------------------------
; xk_s_setup(al = bConfigurationValue): called by xk_enum for a mass-storage
; device (the current device record; XS_P_S* hold its interface and bulk
; endpoints). Configures the device and its two endpoints and remembers the
; device as the drive. -> eax = 0, else a completion code (XS_STEP is set).
; ----------------------------------------------------------------------------
xk_s_setup:
    push rbx
    mov dword [r14+XS_STEP],XST_SETCFG
    movzx eax,al
    shl rax,16
    or rax,0x0900                       ; SET_CONFIGURATION
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer
    test eax,eax
    jnz .ret
    mov eax,[r14+XS_P_SIN]
    and eax,0x0f
    jz .bad
    lea eax,[rax*2+1]
    mov [r14+XS_S_IN_DCI],eax
    mov eax,[r14+XS_P_SOUT]
    and eax,0x0f
    jz .bad
    shl eax,1
    mov [r14+XS_S_OUT_DCI],eax
    mov eax,[r14+XS_P_SINMPS]
    test eax,eax
    jz .bad
    mov [r14+XS_S_IN_MPS],eax
    mov eax,[r14+XS_P_SOUTMPS]
    test eax,eax
    jz .bad
    mov [r14+XS_S_OUT_MPS],eax
    mov rax,[r14+XS_DEVCTXP]
    mov [r14+XS_S_DEVCTX],rax
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    mov ebx,[r14+XS_S_IN_DCI]
    call xk_s_epctx
    mov ebx,[r14+XS_S_OUT_DCI]
    call xk_s_epctx
    mov eax,1
    mov ecx,[r14+XS_S_IN_DCI]
    shl eax,cl
    mov edx,1
    mov ecx,[r14+XS_S_OUT_DCI]
    shl edx,cl
    or eax,edx
    or eax,1                            ; Add: the slot and both endpoints
    mov [r15+XK_INCTX+4],eax
    call xk_s_slotctx
    mov dword [r14+XS_STEP],XST_CFGEP
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(12<<10)                    ; Configure Endpoint
    call xk_cmd
    test eax,eax
    jnz .ret
    ; this device is the drive from here on
    mov eax,[r14+XS_P_SIF]
    mov [r14+XS_S_IF],eax
    mov rax,[r14+XS_EP0RING]
    mov [r14+XS_S_EP0RING],rax
    mov eax,[r14+XS_EP0_IDX]
    mov [r14+XS_S_EP0_IDX],eax
    mov eax,[r14+XS_EP0_CYC]
    mov [r14+XS_S_EP0_CYC],eax
    mov eax,[r14+XS_SLOT]
    mov [r14+XS_S_SLOT],eax
    xor eax,eax
.ret:
    pop rbx
    ret
.bad:
    mov eax,0xfe
    jmp .ret

; ----------------------------------------------------------------------------
; xk_s_probe(r14, r15): the device xk_s_setup just configured. Is it a disk,
; and the one this machine booted from? -> al = 'S' it is kept, 's' it is not
; (its slot is disabled). Preserves rbx, rbp, r12, r13.
; ----------------------------------------------------------------------------
xk_s_probe:
    lea rax,[r15+XK_MSC_IO]
    mov [msc_io],rax
    lea rax,[r15+XK_MSC_DATA]
    mov [msc_buf],rax
    call msc_attach
    mov [msc_probe_err],al
    test eax,eax
    jnz .drop
    call msc_find_part
    test eax,eax
    jnz .other
    mov al,'S'
    ret
.other:
    mov byte [msc_probe_err],MSC_P_OTHER ; a disk, but not the boot disk
.drop:
    mov byte [msc_ready],0
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,[r14+XS_S_SLOT]
    shl r10d,24
    or r10d,(10<<10)                    ; Disable Slot
    call xk_s_cmd
    mov dword [r14+XS_S_SLOT],0
    mov al,'s'
    ret

; xk_s_forget(r14): the controller is being shut down. A drive kept on it is
; no drive any more. Preserves every register.
xk_s_forget:
    cmp dword [r14+XS_S_SLOT],0
    je .ret
    mov dword [r14+XS_S_SLOT],0
    mov byte [msc_ready],0
    mov byte [fat_ok],0
    mov byte [msc_probe_err],MSC_P_NOHID
.ret:
    ret

; xk_s_want(r14) -> eax = 1: the boot drive is a USB drive not seen yet
xk_s_want:
    xor eax,eax
    cmp dword [r14+XS_S_SLOT],0
    jne .ret
    cmp byte [boot_part_sigtype],0
    je .ret
    inc eax
.ret:
    ret

; ----------------------------------------------------------------------------
; The transport of usb_msc.inc
; ----------------------------------------------------------------------------
; msc_x_bulk(edi = 1 IN / 0 OUT, rsi = buffer in the DMA block, edx = bytes,
;            ecx = timeout ms) -> eax = MSC_X_*, edx = bytes moved
msc_x_bulk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15,[xhci_dma_pa]
    lea r14,[r15+XK_ST]
    mov r12d,edx
    mov r13d,ecx
    mov r8,rsi
    mov ebx,[r14+XS_S_OUT_DCI]
    lea rsi,[r14+XS_S_OUT_IDX]
    lea rax,[r15+XK_BULK_OUT]
    mov r10d,(1<<10)|(1<<5)             ; Normal, IOC
    test edi,edi
    jz .go
    mov ebx,[r14+XS_S_IN_DCI]
    lea rsi,[r14+XS_S_IN_IDX]
    lea rax,[r15+XK_BULK_IN]
    or r10d,(1<<2)                      ; interrupt on a short packet
.go:
    cmp dword [r14+XS_S_SLOT],0
    je .err
    mov dword [r14+XS_S_X_DONE],0
    mov rdi,rax
    mov r9d,r12d
    call xk_ring_enq
    mov eax,[r14+XS_S_SLOT]
    mov rdx,[r14+XS_DB]
    mov [rdx+rax*4],ebx
    mov edi,ebx
    mov ecx,r13d
    call xk_s_wait
    cmp eax,-1
    je .timeout
    mov edx,eax
    and edx,0x00ffffff                  ; bytes not moved
    shr eax,24
    cmp eax,1
    je .ok
    cmp eax,13                          ; short packet
    je .ok
    cmp eax,6
    jne .err
    mov eax,MSC_X_STALL
    xor edx,edx
    jmp .out
.ok:
    mov eax,r12d
    sub eax,edx
    jae .moved
    xor eax,eax
.moved:
    mov edx,eax
    xor eax,eax
    jmp .out
.timeout:
    mov eax,MSC_X_TIMEOUT
    xor edx,edx
    jmp .out
.err:
    mov eax,MSC_X_ERR
    xor edx,edx
.out:
%ifdef USB_MSC_SELFTEST
    push rcx                            ; the last 32 transfers: endpoint and result
    push rdi
    mov ecx,[xk_s_log_n]
    and ecx,31
    lea rdi,[xk_s_log]
    mov [rdi+rcx*2],bl
    mov [rdi+rcx*2+1],al
    inc dword [xk_s_log_n]
    pop rdi
    pop rcx
%endif
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; msc_x_clear_halt(edi = 1 IN / 0 OUT) -> eax = 0 done
; The endpoint is made anew on both sides: on the host a Stop Endpoint (for
; one with a transfer still waiting), a Reset Endpoint (for a halted one) and
; a Configure Endpoint that drops and adds it, which also starts its data
; toggle over; on the device CLEAR_FEATURE(ENDPOINT_HALT).
msc_x_clear_halt:
    push rbx
    push r14
    push r15
    mov r15,[xhci_dma_pa]
    lea r14,[r15+XK_ST]
    mov ebx,[r14+XS_S_OUT_DCI]
    test edi,edi
    jz .dci
    mov ebx,[r14+XS_S_IN_DCI]
.dci:
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,[r14+XS_S_SLOT]
    shl r10d,24
    mov eax,ebx
    shl eax,16
    or r10d,eax
    push r10
    or r10d,(15<<10)                    ; Stop Endpoint: ends a transfer that got no answer
    call xk_s_cmd                       ; (refused unless running)
    pop r10
    cmp eax,0xff
    je .out                             ; timed out: do not advance recovery or touch XK_INCTX
    xor r8d,r8d
    xor r9d,r9d
    or r10d,(14<<10)                    ; Reset Endpoint; refused unless halted
    call xk_s_cmd
    XK_S_TRACE 1
    cmp eax,0xff
    je .out                             ; timed out: do not overwrite XK_INCTX
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    call xk_s_epctx
    mov eax,1
    mov ecx,ebx
    shl eax,cl
    mov [r15+XK_INCTX],eax              ; Drop the endpoint
    or eax,1
    mov [r15+XK_INCTX+4],eax            ; Add it and the slot
    call xk_s_slotctx
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_S_SLOT]
    shl r10d,24
    or r10d,(12<<10)                    ; Configure Endpoint
    call xk_s_cmd
    XK_S_TRACE 2
    test eax,eax
    jnz .out
    mov eax,ebx                         ; endpoint address from the DCI
    shr eax,1
    test ebx,1
    jz .addr
    or eax,0x80
.addr:
    mov r8,rax
    shl r8,32
    or r8,0x0102                        ; CLEAR_FEATURE(ENDPOINT_HALT) to an endpoint
    call xk_s_ctrl
    XK_S_TRACE 3
.out:
    pop r15
    pop r14
    pop rbx
    ret

; msc_x_reset() -> eax = 0 done: Bulk-Only Mass Storage Reset, then both
; endpoints made anew
msc_x_reset:
    push rbx
    push r14
    push r15
    mov r15,[xhci_dma_pa]
    lea r14,[r15+XK_ST]
    mov r8d,[r14+XS_S_IF]
    shl r8,32
    or r8,0xff21                        ; class request to the interface: reset
    call xk_s_ctrl
    XK_S_TRACE 0
    mov ebx,eax
    mov ecx,50
    call xk_mdelay
    mov edi,1
    call msc_x_clear_halt
    or ebx,eax
    xor edi,edi
    call msc_x_clear_halt
    or eax,ebx
    pop r15
    pop r14
    pop rbx
    ret

msc_x_delay:                            ; ecx = ms
    jmp xk_mdelay
