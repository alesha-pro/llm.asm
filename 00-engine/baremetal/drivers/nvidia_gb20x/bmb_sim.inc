; BM-B test seam, QEMU only: a simulated GB202 behind QEMU's edu device.
; Never assembled into a hardware image (tests/bmb_audit.py refuses any image
; holding the SIM banner or the edu id). PciIo AllocateBuffer, Map, Unmap,
; FreeBuffer, Attributes and config reads go to the real QEMU device; BAR0
; reads and allowed writes go to this register model instead.
;
; The model follows section 1 of 09-bmb-design: FSP takes a COT through EMEM
; and replies 20 bytes, drops the target mask, then the lockdown; GSP-RM reads
; the CMDQ pre-fill on the first doorbell and posts GSP_INIT_DONE; the second
; doorbell carries UNLOADING_GUEST_DRIVER, answered with a reply, MAILBOX0
; 0x80000000 and a halted RISC-V core. BMB_FAULT=<n> breaks one link:
;   1 I2CS never 0xFF        2 WPR2 already up       3 no FSP reply
;   4 FSP errorCode 0x11     5 mask never released   6 lockdown never clears
;   7 FMC error in MAILBOX0  8 no GSP_INIT_DONE      9 sequencer with a write
;  10 no unload reply, GSP suspends and halts anyway (S7 hardware shape)
;  11 core never halts     12 FMCHASH.BIN corrupted
;  13 bus master already on 14 GPU off the bus      15 write outside allow-list
;  16 OS_ERROR_LOG event    17 INIT_DONE rpc_result 0x40, then GSP suspended
;                              (the S6/S7 hardware shape, 10-bmb-s01 and 11-bmb-r2)
;  18 unload reply rpc_result 0x65, GSP suspends and halts
;  19 flush LO reads back with bit 8 flipped after it was written
;  20 a flush LO write of a value other than the D11 address (allow-list test)
;  21 BMB_PROBE: stuck in probe_exit before the exit screen (watchdog test);
;     plain S7 (RAM log): stuck in log_exit before the replay
;  22 BMB_PROBE or plain S7: stuck in the first B8 poll turn (watchdog test)
;  23 BMB_PROBE S7 or plain S7: stuck in the first unload reply poll turn
;  24 S8: RM_ALLOC of the device answers status NV_ERR_INVALID_CLASS (0x22)
;  25 S8: no reply to FIFO_GET_DEVICE_INFO_TABLE (M1 timeout, then unload)
; S8 (M1): doorbells after the boot carry RM RPCs or the unload; sim_rm_rpc
; answers GET_GSP_STATIC_INFO, RM_ALLOC, RM_CONTROL (name, arch, device info)
; and RM_FREE, checking parents and handles like GSP-RM's resource server.
; BMB_PROBE builds count every BAR0 read and allowed write made while the app
; is silent (sim_quiet_io); probe_exit prints the count on its exit screen.
; S7 builds (plain and probe) also count and hash every BAR0 access from B8 on
; (phase >= 8: offset, write flag, value read or written) and print it at X0,
; X1 or the probe exit screen, so a probe run can be matched against the plain
; run of the same fault.
; The flush registers (0x8A1D5C HI, 0x8A1D58 LO) keep what was written. The
; first FSP write checks they were written HI then LO, both before it, with the
; D11 device address; otherwise FSP never replies (stands in for GSP-RM's
; kmemsysAssertSysmemFlushBufferValid_GB10B, which needs them before init).
; Events carry rpc_result 0 unless a fault sets sim_res (real GSP-RM: 0 on success).

%ifndef BMB_FAULT
%define BMB_FAULT 0
%endif
%define SIM_BOOT 0x1b2000a1             ; arch 0x1B in bits 29:24

%macro sim_reg 2
    cmp edi,%1
    jne %%next
    call %2
    jmp .out
%%next:
%endmacro

sim_rd32:
%ifdef BMB_PROBE
    call sim_count_quiet
%endif
    push rdi
%if BMB_FAULT == 14
    mov eax,0xffffffff
    jmp .out
%endif
    sim_reg NV_PMC_BOOT_0,sim_h_boot
    sim_reg NV_PMC_BOOT_42,sim_h_boot
    sim_reg NV_VRAM_MIB,sim_h_vram
    sim_reg NV_GFW_FSP_UCODE_VERSION,sim_h_fspver
    sim_reg NV_THERM_I2CS_SCRATCH,sim_h_i2cs
    sim_reg NV_WPR2_HI_PFB,sim_h_wpr2_pfb
    sim_reg NV_WPR2_HI_HUBMMU,sim_h_wpr2_hub
    sim_reg NV_GSP_HWCFG2,sim_h_hwcfg2
    sim_reg NV_PFSP_QUEUE_HEAD0,sim_h_qhead
    sim_reg NV_PFSP_QUEUE_TAIL0,sim_h_qtail
    sim_reg NV_PFSP_MSGQ_HEAD0,sim_h_mhead
    sim_reg NV_PFSP_MSGQ_TAIL0,sim_h_mtail
    sim_reg NV_PBUS_SW_SCRATCH_FMC_ERROR,sim_h_fmcerr
    sim_reg NV_GSP_MAILBOX0,sim_h_mb0
    sim_reg NV_GSP_MAILBOX1,sim_h_mb1
    sim_reg NV_GSP_RISCV_CPUCTL,sim_h_cpuctl
    sim_reg NV_PFSP_EMEMD0,sim_h_ememd
    sim_reg NV_PFB_FBHUB0_FLUSH_LO,sim_h_flush_lo
    sim_reg NV_PFB_FBHUB0_FLUSH_HI,sim_h_flush_hi
    inc dword [sim_unknown]
    xor eax,eax
.out:
    pop rdi
%if BMB_STEP >= 7
    call sim_trace
%endif
    ret

%if BMB_STEP >= 7
; sim_trace(edi = offset, bit 31 set for a write; eax = value): from phase 8
; on, count the access and fold it into an FNV-1a style hash. Keeps registers.
sim_trace:
    cmp byte [phase],8
    jb .out
    push rdx
    inc dword [sim_b8_io]
    mov edx,[sim_b8_hash]
    xor edx,edi
    imul edx,edx,16777619
    xor edx,eax
    imul edx,edx,16777619
    mov [sim_b8_hash],edx
    pop rdx
.out:
    ret

sim_trace_report:
    say k_sim_b8_io
    mov eax,[sim_b8_io]
    call print_dec
    say k_sim_b8_hash
    mov eax,[sim_b8_hash]
    mov ecx,8
    call print_hex
    say k_nl
    ret
%endif

%ifdef BMB_PROBE
sim_count_quiet:
    cmp byte [quiet],0
    je .out
    inc dword [sim_quiet_io]
.out:
    ret
%endif

sim_h_boot:
    mov eax,SIM_BOOT
    ret
sim_h_vram:
    mov eax,32768
    ret
sim_h_fspver:
    mov eax,0x123
    ret
sim_h_i2cs:
%if BMB_FAULT == 1
    xor eax,eax
%else
    mov eax,0xff
%endif
    ret
sim_h_wpr2_pfb:
%if BMB_FAULT == 2
    mov eax,0x0001ffe0
%else
    xor eax,eax
%endif
    ret
sim_h_wpr2_hub:
    mov eax,[sim_wpr2]
    ret
sim_h_hwcfg2:
    call sim_step
    mov eax,[sim_hwcfg2]
    ret
sim_h_qhead:
    mov eax,[sim_qhead]
    ret
sim_h_qtail:
    mov eax,[sim_qtail]
    ret
sim_h_mhead:
    mov eax,[sim_mhead]
    ret
sim_h_mtail:
    mov eax,[sim_mtail]
    ret
sim_h_fmcerr:
    mov eax,[sim_fmcerr]
    ret
sim_h_mb0:
    call sim_step
    mov eax,[sim_mb0]
    ret
sim_h_mb1:
    xor eax,eax
    ret
sim_h_cpuctl:
    call sim_step
    mov eax,[sim_cpuctl]
    ret
sim_h_ememd:
    mov ecx,[sim_rd_idx]
    xor eax,eax
    cmp ecx,5
    jae .past
    lea rdx,[sim_reply]
    mov eax,[rdx+rcx*4]
.past:
    inc dword [sim_rd_idx]
    ret
sim_h_flush_lo:
    mov eax,[sim_flush_lo]
%if BMB_FAULT == 19
    cmp dword [sim_flush_seq],2
    jne .out
    xor eax,0x100
.out:
%endif
    ret
sim_h_flush_hi:
    mov eax,[sim_flush_hi]
    ret
sim_h_zero:
    xor eax,eax
    ret

; sim_step: one poll read moves FSP/FMC along: three reads per transition.
sim_step:
    mov eax,[sim_state]
    cmp eax,1
    je .mask
    cmp eax,2
    je .lock
    ret
.mask:
    inc dword [sim_ticks]
    cmp dword [sim_ticks],3
    jb .ret
    mov dword [sim_ticks],0
%if BMB_FAULT != 5
    mov dword [sim_hwcfg2],HWCFG2_LOCKDOWN
    mov dword [sim_state],2
%endif
.ret:
    ret
.lock:
    inc dword [sim_ticks]
    cmp dword [sim_ticks],3
    jb .ret
    mov dword [sim_ticks],0
%if BMB_FAULT == 7
    mov dword [sim_mb0],0xbeef
    mov dword [sim_fmcerr],0x11
    mov dword [sim_state],3
%elif BMB_FAULT != 6
    mov dword [sim_hwcfg2],0
    mov dword [sim_wpr2],0x0001ffe0
    mov dword [sim_cpuctl],CPUCTL_ACTIVE
    mov dword [sim_state],3
%endif
    ret

; sim_wr32(edi = offset, esi = value): only called for allow-list hits.
sim_wr32:
%ifdef BMB_PROBE
    call sim_count_quiet
%endif
%if BMB_STEP >= 7
    push rax
    push rdi
    mov eax,esi
    or edi,0x80000000
    call sim_trace
    pop rdi
    pop rax
%endif
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,edi
    and eax,0xffffc000
    cmp eax,0x8f0000                    ; FSP block 0x8F0000-0x8F3FFF
    jne .not_fsp
    cmp dword [sim_fsp_writes],0
    jne .fsp_seen
    call sim_check_flush
.fsp_seen:
    inc dword [sim_fsp_writes]
.not_fsp:
    cmp edi,NV_PFB_FBHUB0_FLUSH_HI
    je .flush_hi
    cmp edi,NV_PFB_FBHUB0_FLUSH_LO
    je .flush_lo
    cmp edi,NV_PFSP_EMEMC0
    je .ememc
    cmp edi,NV_PFSP_EMEMD0
    je .ememd
    cmp edi,NV_PFSP_QUEUE_TAIL0
    je .qtail
    cmp edi,NV_PFSP_QUEUE_HEAD0
    je .qhead
    cmp edi,NV_PFSP_MSGQ_TAIL0
    je .mtail
    cmp edi,NV_PFSP_MSGQ_HEAD0
    je .mhead
    cmp edi,NV_GSP_FALCON_OS
    je .falcon_os
    cmp edi,NV_GSP_QUEUE_HEAD0
    je .doorbell
    jmp .out
.flush_hi:
    mov [sim_flush_hi],esi
    mov eax,1                           ; first write, nothing before it
    cmp dword [sim_flush_seq],0
    je .flush_seq
    mov eax,0xff
    jmp .flush_seq
.flush_lo:
    mov [sim_flush_lo],esi
    mov eax,2                           ; right after HI
    cmp dword [sim_flush_seq],1
    je .flush_seq
    mov eax,0xff
.flush_seq:
    cmp dword [sim_fsp_writes],0
    je .flush_store
    mov eax,0xff                        ; after an FSP write: out of order
.flush_store:
    mov [sim_flush_seq],eax
    jmp .out
.ememc:
    mov [sim_ememc],esi
    mov dword [sim_wr_idx],0
    mov dword [sim_rd_idx],0
    jmp .out
.ememd:
    mov ecx,[sim_wr_idx]
    cmp ecx,COT_DWORDS
    jae .over
    lea rdx,[sim_emem]
    mov [rdx+rcx*4],esi
.over:
    inc dword [sim_wr_idx]
    jmp .out
.qtail:
    mov [sim_qtail],esi
    jmp .out
.mtail:
    mov [sim_mtail],esi
    jmp .out
.mhead:
    mov [sim_mhead],esi
    jmp .out
.falcon_os:
    mov [sim_falcon_os],esi
    jmp .out
.qhead:
    ; FSP takes the message: 217 dwords, tail 864, the COT headers.
    mov [sim_qhead],esi
    mov eax,[sim_qtail]
    mov [sim_qhead],eax
    cmp dword [sim_wr_idx],COT_DWORDS
    jne .bad_cot
    cmp dword [sim_qtail],COT_TAIL
    jne .bad_cot
    cmp dword [sim_emem],COT_MCTP
    jne .bad_cot
    cmp dword [sim_emem+4],COT_NVDM
    jne .bad_cot
    say k_sim_cot
    cmp byte [sim_flush_good],1
    jne .out                            ; flush page missing: no FSP reply
%if BMB_FAULT != 3
    mov dword [sim_mhead],0
    mov dword [sim_mtail],16
%if BMB_FAULT == 4
    mov dword [sim_reply+16],0x11
%else
    mov dword [sim_state],1
%endif
%endif
    jmp .out
.bad_cot:
    say k_sim_bad_cot
    jmp .out
.doorbell:
    inc dword [sim_doorbells]
    cmp dword [sim_doorbells],1
    jne .unload
    call sim_gsp_boot
    jmp .out
.unload:
%if BMB_STEP >= 8
    call sim_rm_rpc
%else
    say k_sim_db2
    call sim_gsp_unload
%endif
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; sim_check_flush: at the first FSP write, require HI then LO, nothing else in
; between or before, with the D11 device address. Keeps edi/esi.
sim_check_flush:
    push rdi
    push rsi
    mov byte [sim_flush_good],0
    cmp dword [sim_flush_seq],2
    jne .bad
    mov rax,[buf_dev+8*D11]
    cmp [sim_flush_lo],eax
    jne .bad
    shr rax,32
    cmp [sim_flush_hi],eax
    jne .bad
    mov byte [sim_flush_good],1
    say k_sim_flush_ok
    jmp .out
.bad:
    say k_sim_flush_bad
.out:
    pop rsi
    pop rdi
    ret

; Flush entry hook: fault 20 tries LO = D11 address + 0x1000. eax = 0 then.
sim_flush_hook:
%if BMB_FAULT == 20
    mov rsi,[buf_dev+8*D11]
    add esi,0x1000
    mov edi,NV_PFB_FBHUB0_FLUSH_LO
    jmp gpu_wr32
%else
    mov eax,1
    ret
%endif

; GSP-RM side of the first doorbell: initialise the STATQ, read the two
; pre-filled RPCs from the CMDQ, post the events.
sim_gsp_boot:
    cmp dword [sim_falcon_os],0
    jne .bad_prefill
    mov rdi,[buf_host+8*D10]
    add rdi,0x41000
    call queue_init
    mov ebx,RPC_FN_SET_SYSTEM_INFO
    call sim_pop_cmd
    test eax,eax
    jz .bad_prefill
    mov ebx,RPC_FN_SET_REGISTRY
    call sim_pop_cmd
    test eax,eax
    jz .bad_prefill
    say k_sim_prefill
%if BMB_FAULT == 9
    lea rsi,[sim_seq_body]
    mov edx,SIM_SEQ_BYTES
    mov ecx,EV_RUN_CPU_SEQUENCER
    call sim_post
%elif BMB_FAULT == 16
    lea rsi,[sim_errlog_body]
    mov edx,SIM_ERRLOG_BYTES
    mov ecx,EV_OS_ERROR_LOG
    call sim_post
%elif BMB_FAULT != 8
    ; The S6 order on hardware: two lockdown notices, PMU print(s), INIT_DONE.
    lea rsi,[sim_lock_on]
    mov edx,1
    mov ecx,EV_LOCKDOWN_NOTICE
    call sim_post
    lea rsi,[zero8]
    mov edx,1
    mov ecx,EV_LOCKDOWN_NOTICE
    call sim_post
    lea rsi,[sim_pmu_body]
    mov edx,SIM_PMU_BYTES
    mov ecx,EV_LIBOS_PRINT
    call sim_post
%if BMB_FAULT == 17
    lea rsi,[sim_pmu_long]              ; 40-byte buffer: B8 shows EV_PRINT_MAX of it
    mov edx,SIM_PMU_LONG_BYTES
    mov ecx,EV_LIBOS_PRINT
    call sim_post
    call sim_init_fail
%endif
    lea rsi,[zero8]
    mov edx,1                           ; rpc_init_done_v17_00: NvBool bIsD3Hot
    mov ecx,EV_GSP_INIT_DONE
    call sim_post
%endif
    ret
.bad_prefill:
    say k_sim_bad_prefill
    ret

%if BMB_FAULT == 17
; Fault 17: what S6/S7 read after INIT_DONE on the 5090. INIT_DONE carries
; NV_ERR_INVALID_STATE (0x40); WPR2 down, MAILBOX0 suspended, lockdown back
; (HWCFG2 8187A7F7, bit 13), RISC-V halted (CPUCTL not read on hardware yet).
sim_init_fail:
    mov dword [sim_res],0x40
    mov dword [sim_wpr2],0
    mov dword [sim_mb0],MAILBOX0_UNLOADED
    mov dword [sim_hwcfg2],0x8187a7f7
    mov dword [sim_cpuctl],CPUCTL_HALTED
    ; LIBOS logs in the record shape of 13-bmb-gsp-log-decode section 1
    ; (args, packed meta, timestamp; put = qwords written).
    mov eax,179                         ; LOGKRNL, D8 page 179
    lea rsi,[sim_log_krnl]
    mov ecx,SIM_LOG_KRNL_Q
    call sim_fill_log
    mov eax,81                          ; LOGRM, D8 page 81
    lea rsi,[sim_log_rm]
    mov ecx,SIM_LOG_RM_Q
    call sim_fill_log
    ; LOGINIT (D8 page 1): 50 two-argument frame records, 200 qwords, so the
    ; dump runs to three pages of DUMP_LPP lines.
    mov rdi,[buf_host+8*D8]
    add rdi,0x1000
    mov qword [rdi],200
    add rdi,8
    xor ecx,ecx
.frame:
    mov eax,ecx
    shl eax,4
    add eax,0x1aea000
    mov [rdi],rax
    mov [rdi+8],rax
    mov rax,0x0204000000003f68
    mov [rdi+16],rax
    imul eax,ecx,0xc0
    mov rdx,0xc0c4f76b0000
    add rax,rdx
    mov [rdi+24],rax
    add rdi,32
    inc ecx
    cmp ecx,50
    jb .frame
    ret

; sim_fill_log(eax = first D8 page, rsi = qwords, ecx = count): put = count,
; entries from qword 1.
sim_fill_log:
    shl rax,12
    add rax,[buf_host+8*D8]
    mov [rax],rcx
    lea rdi,[rax+8]
    rep movsq
    ret
%endif

sim_gsp_unload:
    mov ebx,RPC_FN_UNLOADING_GUEST_DRIVER
    call sim_pop_cmd
    test eax,eax
    jz sim_unload_bad
sim_unload_reply:
%if BMB_STEP >= 8
    cmp dword [sim_nobj],0
    je .no_live
    say k_sim_live
.no_live:
%endif
%if BMB_FAULT != 10
%if BMB_FAULT == 18
    mov dword [sim_res],0x65
%endif
    lea rsi,[zero8]
    mov edx,8
    mov ecx,RPC_FN_UNLOADING_GUEST_DRIVER
    call sim_post
%endif
    mov dword [sim_mb0],MAILBOX0_UNLOADED
%if BMB_FAULT != 11
    mov dword [sim_cpuctl],CPUCTL_HALTED
%endif
    ret
sim_unload_bad:
    say k_sim_bad_unload
    ret

%if BMB_STEP >= 8
; sim_rm_rpc: pop the next CMDQ message and answer it. The unload goes to
; sim_unload_reply; RM RPCs are echoed with their reply fields filled.
sim_rm_rpc:
    mov rdi,[buf_host+8*D10]
    add rdi,0x1000
    lea rsi,[rdi+0x40000]
    lea rdx,[sim_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz sim_unload_bad
    mov eax,[sim_wire+16+12]
    cmp eax,RPC_FN_UNLOADING_GUEST_DRIVER
    jne .rm
    say k_sim_db2
    jmp sim_unload_reply
.rm:
    inc dword [sim_rm_rpcs]
    mov ecx,[sim_wire+16+8]
    sub ecx,32
    mov [sim_body_len],ecx
    lea rsi,[sim_wire+48]
    lea rdi,[sim_body]
    rep movsb
    cmp eax,RPC_FN_STATIC_INFO
    je .static
    cmp eax,RPC_ALLOC
    je .alloc
    cmp eax,RPC_CONTROL
    je .control
    cmp eax,RPC_FN_FREE
    je .free
    say k_sim_rm_unknown
    ret
.static:
    lea rsi,[sim_static]
    mov edx,STATIC_BYTES
    mov ecx,RPC_FN_STATIC_INFO
    jmp sim_post
.alloc:
    ; Client: hParent 0, hObject = hClient. Others: hClient is the live
    ; client and hParent a live object (resserv parent lookup).
    mov eax,[sim_body+4]
    test eax,eax
    jnz .alloc_child
    mov eax,[sim_body+8]
    cmp eax,[sim_body]
    jne .bad_handle
    cmp dword [sim_body+12],M_CL_ROOT
    jne .bad_class
    jmp .alloc_add
.alloc_child:
    call sim_find
    jz .bad_parent
%if BMB_FAULT == 24
    cmp dword [sim_body+12],M_CL_DEVICE
    je .bad_class
%endif
%if BMB_FAULT == 26
    cmp dword [sim_body+12],M_CL_DEVICE
    je .short_reply
%endif
.alloc_add:
    mov eax,[sim_nobj]
    cmp eax,8
    jae .bad_handle
    mov ecx,[sim_body+8]
    lea rdx,[sim_objs]
    mov [rdx+4*rax],ecx
    inc dword [sim_nobj]
    mov ecx,RPC_ALLOC
    jmp .echo
.bad_class:
    mov dword [sim_body+16],0x22        ; NV_ERR_INVALID_CLASS
    mov ecx,RPC_ALLOC
    jmp .echo
.short_reply:
    lea rsi,[sim_body]
    xor edx,edx                         ; header-only RPC reply (rpc_len=32, 0 body bytes)
    mov ecx,RPC_ALLOC
    jmp sim_post
.bad_parent:
    mov dword [sim_body+16],0x36        ; NV_ERR_INVALID_OBJECT_PARENT
    mov ecx,RPC_ALLOC
    jmp .echo
.bad_handle:
    mov dword [sim_body+16],0x33        ; NV_ERR_INVALID_OBJECT_HANDLE
    mov ecx,RPC_ALLOC
    jmp .echo
.control:
    mov eax,[sim_body+4]
    call sim_find
    jnz .ctl_cmd
    mov dword [sim_body+12],0x33
    jmp .ctl_echo
.ctl_cmd:
    mov eax,[sim_body+8]
    cmp eax,M_CMD_NAME
    je .name
    cmp eax,M_CMD_ARCH
    je .arch
    cmp eax,M_CMD_DI
    je .di
    mov dword [sim_body+12],0x56        ; NV_ERR_NOT_SUPPORTED
    jmp .ctl_echo
.name:
    lea rsi,[sim_static+M_STATIC_NAME]
    lea rdi,[sim_body+M_CTL_HDR+4]
    mov ecx,64
    rep movsb
    jmp .ctl_echo
.arch:
    mov dword [sim_body+M_CTL_HDR],M_ARCH_GB200
    mov dword [sim_body+M_CTL_HDR+4],2
    mov dword [sim_body+M_CTL_HDR+8],0xa1
    jmp .ctl_echo
.di:
%if BMB_FAULT == 25
    ret                                 ; no reply
%endif
    lea rsi,[sim_di]
    lea rdi,[sim_body+M_CTL_HDR+4]
    mov ecx,SIM_DI_BYTES
    rep movsb
.ctl_echo:
    mov ecx,RPC_CONTROL
    jmp .echo
.free:
    mov eax,[sim_body+8]                ; hObjectOld: the client frees everything
    cmp eax,[sim_objs]
    je .free_all
    mov dword [sim_body+12],0x33
    jmp .free_echo
.free_all:
    mov dword [sim_nobj],0
.free_echo:
    mov ecx,RPC_FN_FREE
.echo:
    lea rsi,[sim_body]
    mov edx,[sim_body_len]
    jmp sim_post

; sim_find(eax = handle): ZF clear when it is a live object.
sim_find:
    xor ecx,ecx
.next:
    cmp ecx,[sim_nobj]
    jae .no
    lea rdx,[sim_objs]
    cmp [rdx+4*rcx],eax
    je .yes
    inc ecx
    jmp .next
.yes:
    or ecx,1                            ; ZF = 0
    ret
.no:
    xor ecx,ecx                         ; ZF = 1
    ret
%endif

; sim_pop_cmd(ebx = expected function): eax = 1 if the next CMDQ message
; is that RPC.
sim_pop_cmd:
    mov rdi,[buf_host+8*D10]
    add rdi,0x1000
    lea rsi,[rdi+0x40000]
    lea rdx,[sim_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .no
    cmp [sim_wire+16+12],ebx
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; sim_post(rsi = body, edx = bytes, ecx = function): one STATQ message.
sim_post:
    lea rdi,[sim_wire]
    mov r8d,[sim_tx_seq]
    mov r9d,[sim_rpc_seq]
    call rpc_wire
    test rax,rax
    jz .out
    ; rpc_result = sim_res (0 unless a fault set it), private 0, checksum again.
    mov ecx,[sim_res]
    mov [sim_wire+16+16],ecx
    mov dword [sim_wire+16+20],0
    mov dword [sim_res],0
    mov dword [sim_wire+8],0
    push rax
    lea rsi,[sim_wire]
    mov rcx,rax
    call xor_fold
    mov [sim_wire+8],eax
    pop rax
    inc dword [sim_tx_seq]
    inc dword [sim_rpc_seq]
    mov rcx,rax
    mov rdi,[buf_host+8*D10]
    add rdi,0x41000
    lea rsi,[rdi-0x40000]
    lea rdx,[sim_wire]
    call queue_push
.out:
    ret

; OVMF leaves the edu device with command 0x0007 (I/O, memory and bus master
; on; measured in QEMU). The 5090 starts at 0x0002 (05), so the test build
; first turns the edu bus master off through firmware (Attributes Disable).
; From then on B0, B3 and B12 see the real command register.
sim_setup:
    mov rdi,[pci_io]
    mov esi,3                           ; EfiPciIoAttributeOperationDisable
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    push rax
    say k_sim_setup
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    ret

; Config-space view: fault 13 reports bus master already on at B0.
sim_cfg:
%if BMB_FAULT == 13
    cmp edx,4
    jne .out
    or eax,4
.out:
%endif
    ret

sim_after_load:
%if BMB_FAULT == 12
    cmp r12d,2
    jne .out
    xor byte [fmc_hash],1
.out:
%endif
    ret

; B4 entry hook: fault 15 tries one write outside the allow-list. eax = 0 then.
sim_b4:
%if BMB_FAULT == 15
    mov edi,NV_PFSP_QUEUE_TAIL0
    mov esi,0x123
    jmp gpu_wr32
%else
    mov eax,1
    ret
%endif

%ifdef BMB_DUMP
; DUMPV <name> <hex64> and DUMPB <name> <offset> <16 bytes hex> lines for
; tests/bmb_reference.py.
dump_all:
    push rbx
    push r12
    push r13
    xor ebx,ebx
.dev:
    lea rdi,[dump_dname]
    lea eax,[rbx+'0']
    mov [rdi+1],al
    lea rax,[buf_dev]
    mov rax,[rax+rbx*8]
    call dump_val
    inc ebx
    cmp ebx,NBUF
    jb .dev
    lea rbx,[dump_vals]
.val:
    mov rax,[rbx]
    test rax,rax
    jz .bytes
    lea rdi,[image]
    add rdi,rax                         ; name
    mov rax,[rbx+8]
    lea rcx,[image]
    add rax,rcx
    movzx ecx,byte [rbx+16]             ; width
    cmp ecx,8
    je .q
    mov eax,[rax]
    jmp .v
.q:
    mov rax,[rax]
.v:
    call dump_val
    add rbx,24
    jmp .val
.bytes:
    mov rsi,[buf_host+8*D2]
    lea rdi,[dn_fmc]
    mov edx,FMC_PARAMS_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D3]
    lea rdi,[dn_wpr]
    mov edx,WPR_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D9]
    lea rdi,[dn_rmargs]
    mov edx,RMARGS_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D8]
    lea rdi,[dn_libos]
    mov edx,9*32
    call dump_bytes
    lea r12,[libos_logs]
    xor r13d,r13d
.log:
    lea rdi,[dump_lname]
    lea eax,[r13+'0']
    mov [rdi+3],al
    movzx eax,word [r12]
    shl rax,12
    mov rsi,[buf_host+8*D8]
    add rsi,rax
    push rsi
    mov edx,24
    call dump_bytes
    pop rsi
    movzx eax,word [r12+2]
    lea rsi,[rsi+rax*8]
    lea rdi,[dump_ename]
    lea eax,[r13+'0']
    mov [rdi+3],al
    mov edx,8
    call dump_bytes
    add r12,LIBOS_LOG_ENTRY
    inc r13d
    cmp r13d,8
    jb .log
    mov rsi,[buf_host+8*D5]
    lea rdi,[dn_root]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,4096
    lea rdi,[dn_mid]
    mov edx,RADIX_LEAF*8
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,8192
    lea rdi,[dn_leaf0]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,8192+(FRAMES-1)*8
    lea rdi,[dn_leafn]
    mov edx,8
    call dump_bytes
    mov rsi,[buf_host+8*D6]
    lea rdi,[dn_sig]
    mov edx,32
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    lea rdi,[dn_qpte]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,128*8
    lea rdi,[dn_qpten]
    mov edx,8
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,0x1000
    lea rdi,[dn_cmdq]
    mov edx,64
    call dump_bytes
%if QUEUE_PREFILL
    mov rsi,[buf_host+8*D10]
    add rsi,0x2000
    lea rdi,[dn_cmd0]
    mov edx,1024
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,0x3000
    lea rdi,[dn_cmd1]
    mov edx,256
    call dump_bytes
%endif
    lea rsi,[cot_msg]
    lea rdi,[dn_cot]
    mov edx,COT_BYTES
    call dump_bytes
    say k_dump_end
    pop r13
    pop r12
    pop rbx
    ret

; dump_val(rdi = name, rax = value)
dump_val:
    push rax
    push rdi
    say k_dumpv
    pop rdi
    call puts
    say k_space
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    ret

; dump_bytes(rdi = name, rsi = source, edx = length), 16 bytes per line.
dump_bytes:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    xor ebx,ebx
.line:
    cmp ebx,r14d
    jae .done
    lea rdi,[dump_line]
    mov rsi,r12
.name:
    lodsb
    test al,al
    jz .named
    stosb
    jmp .name
.named:
    mov al,' '
    stosb
    mov eax,ebx
    mov ecx,4
    call hex_into
    mov al,' '
    stosb
    xor ecx,ecx
.byte:
    lea eax,[rbx+rcx]
    cmp eax,r14d
    jae .end
    cmp ecx,16
    jae .end
    movzx eax,byte [r13+rax]
    push rcx
    mov ecx,2
    call hex_into
    pop rcx
    inc ecx
    jmp .byte
.end:
    mov word [rdi],10
    say k_dumpb
    lea rdi,[dump_line]
    call puts
    add ebx,16
    jmp .line
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; hex_into: the low ecx nibbles of eax at rdi, rdi advanced.
hex_into:
    lea r8,[hex_digits]
    add rdi,rcx
    push rdi
.d:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr eax,4
    dec ecx
    jnz .d
    pop rdi
    ret
%endif
