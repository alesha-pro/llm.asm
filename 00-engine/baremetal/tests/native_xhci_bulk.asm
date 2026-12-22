; Host test of drivers/usb_xhci/xhci_bulk.inc command completion matching and
; timeout recovery. Exercises the real xk_s_note, xk_s_wait, xk_s_cmd, and
; msc_x_clear_halt against a simulated xHCI command/event ring and MMIO block.
; Exits 0 on success, 1 with "test_xhci_bulk: check N failed" on stderr.
bits 64
default rel
global _start

%define USB_MSC 1

; Mirror the xhci_kbd.inc DMA and state layout
%define XK_CMD          0x02000
%define XK_INCTX        0x04000
%define XK_BULK_IN      0x0A000
%define XK_BULK_OUT     0x0B000
%define XK_MSC_IO       0x0C000
%define XK_MSC_DATA     0x0D000
%define XK_ST           0x30000

%define XS_OP           0x08
%define XS_DB           0x18
%define XS_CSZ          0x20
%define XS_SLOT         0x2C
%define XS_CMD_IDX      0x30
%define XS_CMD_CYC      0x34
%define XS_EP0_IDX      0x40
%define XS_EP0_CYC      0x44
%define XS_EV_LO        0x60
%define XS_EV_STS       0x68
%define XS_EV_CTL       0x6C
%define XS_STEP         0x70
%define XS_EP0RING      0xB8
%define XS_DEVCTXP      0xC0

%define XS_S_SLOT       0x180
%define XS_S_IF         0x184
%define XS_S_IN_DCI     0x188
%define XS_S_OUT_DCI    0x18C
%define XS_S_IN_MPS     0x190
%define XS_S_OUT_MPS    0x194
%define XS_S_IN_IDX     0x198
%define XS_S_OUT_IDX    0x1A0
%define XS_S_EP0_IDX    0x1A8
%define XS_S_EP0_CYC    0x1AC
%define XS_S_EP0RING    0x1B0
%define XS_S_DEVCTX     0x1B8
%define XS_S_X_DONE     0x1C0
%define XS_S_X_EP       0x1C4
%define XS_S_X_STS      0x1C8
%define XS_S_C_DONE     0x1CC
%define XS_S_C_STS      0x1D0
%define XS_P_SGOT       0x1D4
%define XS_P_SIF        0x1D8
%define XS_P_SIN        0x1DC
%define XS_P_SINMPS     0x1E0
%define XS_P_SOUT       0x1E4
%define XS_P_SOUTMPS    0x1E8
%define XS_S_C_TRB      0x1F0

%define XST_SETCFG      9
%define XST_CFGEP       10

%define MSC_X_OK        0
%define MSC_X_STALL     1
%define MSC_X_ERR       2
%define MSC_X_TIMEOUT   3
%define MSC_P_OTHER     0xff
%define MSC_P_NOHID     0xfe

%assign CHECKS 0
%macro require 1
%assign CHECKS CHECKS+1
    %1 %%ok
    mov eax,CHECKS
    jmp failed
%%ok:
%endmacro

section .text
%include "drivers/usb_xhci/xhci_bulk.inc"

_start:
    cld
    ; ---- Case 1: Late Command Completion Event (wrong TRB pointer) is ignored ----
    call sim_reset
    ; First verify directly: xk_s_note.cmd with a non-matching TRB pointer must
    ; NOT satisfy the waiter even when a command is in flight.
    lea r15,[dma_block]
    lea r14,[r15+XK_ST]
    lea rax,[dma_block + XK_CMD + 0]
    mov [r14+XS_S_C_TRB],rax
    mov dword [r14+XS_S_C_DONE],0
    lea rax,[dma_block + XK_CMD + 16*5] ; wrong TRB address (slot 5)
    mov [r14+XS_EV_LO],rax
    mov dword [r14+XS_EV_STS],(19<<24)
    mov dword [r14+XS_EV_CTL],(33<<10)
    call xk_s_note
    require jc                          ; still consumed as a command completion
    cmp dword [r14+XS_S_C_DONE],0       ; must NOT satisfy slot 0's waiter
    require je

    ; End-to-end xk_s_cmd: first event is the real completion (slot 0, cc=1),
    ; followed in the same burst by a stale completion (slot 5, cc=19).
    ; Without TRB matching, the second event overwrites XS_S_C_STS with 19!
    call sim_reset
    lea rdi,[dma_block + XK_CMD + 0]    ; exact TRB address of command 0
    mov esi,(1<<24)                     ; CC_SUCCESS
    mov edx,(33<<10)
    call sim_push_evt
    lea rdi,[dma_block + XK_CMD + 16*5] ; wrong TRB address (slot 5)
    mov esi,(19<<24)                    ; Context State Error
    mov edx,(33<<10)
    call sim_push_evt

    lea r15,[dma_block]
    lea r14,[r15+XK_ST]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(1<<24)|(15<<10)           ; Stop Endpoint
    call xk_s_cmd
    test eax,eax                        ; must match slot 0 (CC_SUCCESS -> 0), NOT stale slot 5 (19)
    require jz
    cmp dword [evt_rd],2                ; both events were drained
    require je

    ; ---- Case 2: Command timeout writes 64-bit CRCR|CA, preserves address bits, waits for CRR=0 ----
    call sim_reset
    mov rax,0x123456789abcde48          ; nonzero 64-bit address fields + CRR=1 (bit 3)
    mov [fake_op+0x18],rax
    mov dword [sim_abort_polls],3       ; clear CRR after 3 udelay steps once CA is written
    lea r15,[dma_block]
    lea r14,[r15+XK_ST]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(1<<24)|(15<<10)
    call xk_s_cmd
    cmp eax,0xff                        ; timed out
    require je
    cmp dword [sim_ca_seen],1           ; CRCR.CA (bit 2) was written while CRR=1
    require je
    test dword [fake_op+0x18],8         ; CRR cleared before returning
    require jz
    mov rax,[fake_op+0x18]
    and rax,~0x3f                       ; 64-bit address fields must be preserved
    mov rdx,0x123456789abcde40
    cmp rax,rdx
    require je
    ; Now a late completion for the timed-out command (slot 0) arrives before the next
    ; command (slot 1): the next command must ignore slot 0 and match slot 1.
    lea rdi,[dma_block + XK_CMD + 0]    ; late completion for timed-out slot 0 (cc=19)
    mov esi,(19<<24)
    mov edx,(33<<10)
    call sim_push_evt
    lea rdi,[dma_block + XK_CMD + 16]   ; real completion for slot 1 (cc=1)
    mov esi,(1<<24)
    mov edx,(33<<10)
    call sim_push_evt
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(1<<24)|(14<<10)           ; Reset Endpoint on slot 1
    call xk_s_cmd
    test eax,eax                        ; must return 0 (slot 1), NOT 19 (stale slot 0)
    require jz

    ; ---- Case 3: Stop Endpoint timeout in msc_x_clear_halt bails out cleanly ----
    call sim_reset
    mov dword [fake_op+0x18],8          ; CRR = 1
    mov dword [sim_abort_polls],2
    mov dword [dma_block + XK_INCTX],0x12345678  ; sentinel in Input Context
    mov edi,1                           ; IN endpoint
    call msc_x_clear_halt
    cmp eax,0xff                        ; must fail with timeout
    require je
    cmp dword [sim_cmd_count],1         ; ONLY Stop Endpoint submitted (no Reset / Configure)
    require je
    cmp dword [dma_block + XK_INCTX],0x12345678  ; Input Context untouched
    require je
    cmp dword [sim_ca_seen],1           ; timed-out command aborted
    require je

    ; ---- Case 4: Full msc_x_clear_halt with stale completion interleaved ----
    call sim_reset
    ; Command 0 (Stop Endpoint) -> cc=19 (Context State Error, expected when already halted)
    lea rdi,[dma_block + XK_CMD + 0]
    mov esi,(19<<24)
    mov edx,(33<<10)
    mov ecx,1                           ; arrives after 1st command is submitted
    call sim_push_evt_at
    ; Stale completion for old TRB (slot 99) right before Reset Endpoint's completion
    lea rdi,[dma_block + XK_CMD + 16*99]
    mov esi,(17<<24)                    ; Parameter Error (stale!)
    mov edx,(33<<10)
    mov ecx,2                           ; arrives after 2nd command is submitted
    call sim_push_evt_at
    ; Command 1 (Reset Endpoint) -> cc=1 (success)
    lea rdi,[dma_block + XK_CMD + 16]
    mov esi,(1<<24)
    mov edx,(33<<10)
    mov ecx,2
    call sim_push_evt_at
    ; Command 2 (Configure Endpoint) -> cc=1 (success)
    lea rdi,[dma_block + XK_CMD + 32]
    mov esi,(1<<24)
    mov edx,(33<<10)
    mov ecx,3
    call sim_push_evt_at
    ; Transfer Event for CLEAR_FEATURE(ENDPOINT_HALT) on EP0 (DCI=1) -> cc=1
    xor edi,edi
    mov esi,(1<<24)
    mov edx,(1<<24)|(1<<16)|(32<<10)    ; slot 1, DCI 1, TRB_TRANSFER
    mov ecx,5                           ; arrives after 3 cmds + Setup + Status TRBs
    call sim_push_evt_at

    mov edi,1                           ; IN endpoint
    call msc_x_clear_halt
    test eax,eax                        ; full recovery succeeded despite stale completion
    require jz
    cmp dword [sim_cmd_count],3         ; Stop + Reset + Configure
    require je

    xor edi,edi
    mov eax,60
    syscall

; ---- Simulator helpers ----
sim_reset:
    lea rdi,[dma_block]
    xor eax,eax
    mov ecx,DMA_SIZE/8
    rep stosq
    lea rdi,[fake_op]
    mov ecx,64/8
    rep stosq
    lea rdi,[fake_db]
    mov ecx,64/8
    rep stosq
    mov dword [evt_rd],0
    mov dword [evt_wr],0
    mov dword [sim_cmd_count],0
    mov dword [sim_enq_count],0
    mov dword [sim_ca_seen],0
    mov dword [sim_abort_polls],0
    mov byte [xhci_active],0
    lea r15,[dma_block]
    mov [xhci_dma_pa],r15
    lea r14,[r15+XK_ST]
    lea rax,[fake_op]
    mov [r14+XS_OP],rax
    lea rax,[fake_db]
    mov [r14+XS_DB],rax
    mov dword [r14+XS_CSZ],32
    mov dword [r14+XS_CMD_IDX],0
    mov dword [r14+XS_CMD_CYC],1
    mov dword [r14+XS_S_SLOT],1
    mov dword [r14+XS_S_IN_DCI],3
    mov dword [r14+XS_S_OUT_DCI],2
    mov dword [r14+XS_S_IN_MPS],512
    mov dword [r14+XS_S_OUT_MPS],512
    lea rax,[fake_ep0]
    mov [r14+XS_S_EP0RING],rax
    mov dword [r14+XS_S_EP0_IDX],0
    mov dword [r14+XS_S_EP0_CYC],1
    lea rax,[fake_devctx]
    mov [r14+XS_S_DEVCTX],rax
    ret

; sim_push_evt(rdi=lo, esi=sts, edx=ctl) / sim_push_evt_at(..., ecx=min_cmds)
sim_push_evt:
    xor ecx,ecx
sim_push_evt_at:
    mov eax,[evt_wr]
    lea r8,[evt_min]
    mov [r8+rax*4],ecx
    shl eax,4
    lea r8,[evt_q]
    mov [r8+rax],rdi
    mov [r8+rax+8],esi
    mov [r8+rax+12],edx
    inc dword [evt_wr]
    ret

; ---- Real ring enqueue + stubs for xhci_kbd.inc helpers ----
xk_ring_enq:
    push rbx
    push rcx
    mov ebx,[rsi]
    mov ecx,[rsi+4]
    mov eax,ebx
    shl eax,4
    mov [rdi+rax],r8
    mov [rdi+rax+8],r9d
    mov edx,r10d
    or edx,ecx
    mov [rdi+rax+12],edx
    inc dword [sim_enq_count]
    lea rax,[dma_block+XK_CMD]
    cmp rdi,rax
    jne .not_cmd
    inc dword [sim_cmd_count]
.not_cmd:
    inc ebx
    cmp ebx,255
    jb .store
    xor ebx,ebx
    xor ecx,1
.store:
    mov [rsi],ebx
    mov [rsi+4],ecx
    pop rcx
    pop rbx
    ret

xk_evt_pop:
    ; Observe CRCR.CA writes during polling
    test dword [fake_op+0x18],4
    jz .no_ca
    mov dword [sim_ca_seen],1
    and dword [fake_op+0x18],~4
.no_ca:
    mov eax,[evt_rd]
    cmp eax,[evt_wr]
    jae .empty
    lea rcx,[evt_min]
    mov edx,[rcx+rax*4]
    cmp [sim_enq_count],edx
    jb .empty
    shl eax,4
    lea rcx,[evt_q]
    mov rdx,[rcx+rax]
    mov [r14+XS_EV_LO],rdx
    mov edx,[rcx+rax+8]
    mov [r14+XS_EV_STS],edx
    mov edx,[rcx+rax+12]
    mov [r14+XS_EV_CTL],edx
    inc dword [evt_rd]
    mov eax,1
    ret
.empty:
    xor eax,eax
    ret

xk_udelay:
    test dword [fake_op+0x18],4
    jz .chk_cnt
    mov dword [sim_ca_seen],1
    and dword [fake_op+0x18],~4
.chk_cnt:
    cmp dword [sim_ca_seen],0
    je .done
    cmp dword [sim_abort_polls],0
    je .clear_crr
    dec dword [sim_abort_polls]
    jnz .done
.clear_crr:
    and dword [fake_op+0x18],~8         ; CRR -> 0
.done:
    ret

xk_mdelay:
xhci_kbd_poll:
xk_ctrl_xfer:
xk_cmd:
msc_attach:
msc_find_part:
    xor eax,eax
    ret

failed:
    lea rdi,[fail_num+3]
    mov ecx,10
.digit:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [rdi],dl
    dec rdi
    test eax,eax
    jnz .digit
    mov eax,1
    mov edi,2
    lea rsi,[fail_msg]
    mov edx,fail_msg_len
    syscall
    mov edi,1
    mov eax,60
    syscall

section .data
fail_msg: db "test_xhci_bulk: check "
fail_num: db "   0 failed",10
fail_msg_len equ $-fail_msg

section .bss
alignb 4096
DMA_SIZE equ 0x32000
dma_block:       resb DMA_SIZE
fake_ep0:        resb 4096
fake_devctx:     resb 256
fake_op:         resb 64
fake_db:         resb 64
evt_q:           resb 64*16
evt_min:         resd 64
evt_rd:          resd 1
evt_wr:          resd 1
sim_cmd_count:   resd 1
sim_enq_count:   resd 1
sim_ca_seen:     resd 1
sim_abort_polls: resd 1
xhci_dma_pa:     resq 1
msc_io:          resq 1
msc_buf:         resq 1
xhci_active:     resb 1
xhci_s_drain:    resb 1
msc_probe_err:   resb 1
msc_ready:       resb 1
fat_ok:          resb 1
boot_part_sigtype: resb 1
