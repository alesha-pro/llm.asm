bits 64
default rel
%include "nvrm_consts.inc"
%include "sass_sm86.inc"

extern g_gpu, gpu_init, gpu_alloc, gpu_submit_compute, gpu_wait_u64, gpu_dma_copy
extern sys_write_str, sys_print_u64, sys_print_hex64

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

section .rodata
msg_banner: db "=== llm.asm GA100 (SM80) QMDV02_04 + I2F XU Smoke Test (0 libcuda) ===", 10, 0
msg_initok: db "[OK] NVRM/UVM 580 + Compute(0xC6C0) + Copy(0xC6B5) online! gpu_id=", 0
msg_nl:     db 10, 0
msg_sem:    db "[OK] QMDV02_04 RELEASE0 signaled! sem0=", 0
msg_tmout:  db "[FAIL] QMDV02_04 RELEASE0 timeout! sem0=", 0
msg_pass:   db "[PASS] ALL 256/256 SM80 I2F threads exact! out[0]=", 0
msg_o255:   db " out[255]=", 0
msg_fail:   db "[FAIL] tid=", 0
msg_got:    db " got=", 0
msg_exp:    db " exp=", 0

section .text
global _start
_start:
    xor     r15d, r15d
    cmp     qword [rsp], 2
    jb      .gpu_idx_ok
    mov     rax, [rsp + 16]
.parse_gpu:
    movzx   edx, byte [rax]
    sub     edx, "0"
    cmp     edx, 9
    ja      .gpu_idx_ok
    imul    r15d, r15d, 10
    add     r15d, edx
    inc     rax
    jmp     .parse_gpu
.gpu_idx_ok:
    lea     rdi, [rel msg_banner]
    call    sys_write_str
    mov     edi, r15d
    call    gpu_init
    test    rax, rax
    js      .err

    lea     rdi, [rel msg_initok]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 80]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str

    ; r12 = VRAM SASS
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax
    mov     rdi, r12
    lea     rsi, [rel sass_smoke_sm80]
    mov     rcx, SASS_SMOKE_SIZE
    rep     movsb
    sfence

    ; r13 = SYSMEM QMD(0) + cbuf0(0x100) + pb(0x1000) + sem(0x2000) + out_host(0x3000)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    ; r14 = VRAM out
    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    mov     r14, rax

    ; Zero 256B QMD
    mov     rdi, r13
    xor     eax, eax
    mov     rcx, 32
    rep     stosq

    ; QMDV02_04 fields:
    ; dw4: QMD_GROUP_ID(0x3f) | SM_GLOBAL_CACHING_ENABLE(1<<6) | SEMAPHORE_RELEASE_ENABLE0(1<<10) = 0x47f
    mov     dword [r13 + 4*4],  0x0000047f
    ; dw5: INVALIDATE_SHADER_DATA_CACHE(1<<29) | INVALIDATE_INSTRUCTION_CACHE(1<<30) | CONSTANT(1<<31)
    mov     dword [r13 + 5*4],  0xe0000000
    ; dw8: PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED = r12 >> 8
    mov     rax, r12
    shr     rax, 8
    mov     [r13 + 8*4], eax
    ; dw11: CWD_MEMBAR_TYPE=L1_SYSMEMBAR(1<<16) | RELEASE_MEMBAR_TYPE=FE_SYSMEMBAR(1<<14) | API_CALL_LIMIT | SAMPLER_INDEX
    mov     dword [r13 + 11*4], QMD_DW11_SYSMEMBAR
    ; dw12..14: grid (1, 1, 1)
    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 13*4], 1
    mov     dword [r13 + 14*4], 1
    ; dw17: shmem=0x400 | MIN_SM_CFG(9<<18) | MAX_SM_CFG(0x1a<<25)
    mov     dword [r13 + 17*4], (0x400 | (9 << 18) | (0x1a << 25))
    ; dw18: QMD_VERSION=4 | QMD_MAJOR_VERSION=2 (0x24) | block_x=256<<16
    mov     dword [r13 + 18*4], ((256 << 16) | 0x24)
    ; dw19: block_y=1 | block_z=1<<16
    mov     dword [r13 + 19*4], 0x00010001
    ; dw20: CBUF0_VALID(1) | regs(16<<8) | TARGET_SM_CFG(9<<17)
    mov     dword [r13 + 20*4], (1 | (16 << 8) | (9 << 17))
    ; dw23..25: RELEASE0 at r13+0x2000 (ONE_WORD = 1<<31 in dw24, 32-bit payload = 0x12345678 in dw25)
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 23*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_ONE_WORD
    mov     [r13 + 24*4], eax
    mov     dword [r13 + 25*4], 0x12345678
    ; dw29: LOCAL_MEM_LOW=0 | BARRIER_COUNT=1<<27
    mov     dword [r13 + 29*4], (1 << 27)
    ; dw30: LOCAL_MEM_HIGH=0
    mov     dword [r13 + 30*4], 0
    ; dw31: PREFETCH_ADDR_HI(0) | PREFETCH_SIZE(2<<9) | SASS_VERSION(0x80<<24)
    mov     dword [r13 + 31*4], ((2 << 9) | (QMD_SASS_SM80 << 24))
    ; dw32..33: CBUF0 = r13+0x100, size_sh4=0x30<<19 | INV(1<<18)
    lea     rax, [r13 + 0x100]
    mov     [r13 + 32*4], eax
    shr     rax, 32
    and     eax, 0x1ffff
    or      eax, ((0x30 << 19) | (1 << 18))
    mov     [r13 + 33*4], eax
    ; dw48..49: PROGRAM_ADDRESS = r12
    mov     [r13 + 48*4], r12d
    mov     rax, r12
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [r13 + 49*4], eax

    ; cbuf0 headers + args
    mov     rax, GPU_SHARED_MEM_WINDOW
    mov     [r13 + 0x100 + 0x18], rax
    mov     rax, GPU_LOCAL_MEM_WINDOW
    mov     [r13 + 0x100 + 0x20], rax
    mov     qword [r13 + 0x100 + 0x28], 0xfffdc0
    mov     [r13 + 0x100 + 0x160], r14
    mov     dword [r13 + 0x100 + 0x168], -200

    ; Pushbuffer at r13+0x1000
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx
    sfence

    lea     rdi, [r13 + 0x1000]
    mov     esi, 8
    call    gpu_submit_compute

    ; Wait for 32-bit RELEASE0 = 0x12345678
    mov     rcx, 5000000
.wlp:
    lfence
    mov     eax, [r13 + 0x2000]
    cmp     eax, 0x12345678
    je      .wdone
    pause
    dec     rcx
    jnz     .wlp
    lea     rdi, [rel msg_tmout]
    call    sys_write_str
    mov     edi, [r13 + 0x2000]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 3
    mov     eax, SYS_exit_group
    syscall
.wdone:
    lea     rdi, [rel msg_sem]
    call    sys_write_str
    mov     edi, [r13 + 0x2000]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str

    lea     rdi, [r13 + 0x3000]
    mov     rsi, r14
    mov     rdx, 1024
    call    gpu_dma_copy

    lea     r8, [r13 + 0x3000]
    xor     ecx, ecx
.vlp:
    cmp     ecx, 256
    jae     .pass
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 - 200]
    cvtsi2ss xmm0, edx
    movd    edx, xmm0
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    jmp     .vlp

.mismatch:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall

.pass:
    lea     rdi, [rel msg_pass]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_o255]
    call    sys_write_str
    mov     edi, [r8 + 255*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
.err:
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

section .sass alloc noexec nowrite align=256
sass_smoke_sm80:
    S_S2R             R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0          R2, 0x160, CTRL_ALU(2)
    S_MOV_C0          R3, 0x164, CTRL_ALU(2)
    S_MOV_C0          R4, 0x168, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I R6, R0, 4, R2, CTRL_WAIT(1, 1)
    S_IMAD_I          R5, R0, 3, R4, CTRL_ALU(6)
    S_I2F_S32         R8, R5, CTRL_WR(0, 2)
    S_STG_E           R6, 0, R8, CTRL_WAIT(1, 6)
    S_EXIT            PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
sass_smoke_sm80_end:
SASS_SMOKE_SIZE equ (sass_smoke_sm80_end - sass_smoke_sm80)
