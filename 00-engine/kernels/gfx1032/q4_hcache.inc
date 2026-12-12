; q4_hcache.inc - VRAM expert cache for the CPU expert layers (decode).
;
; Every expert layer from m_expv on keeps hc_C experts in VRAM slots (BAR-mapped,
; so the CPU repacks them straight into place). The layer's GPU table points
; cached experts at their slot and every other expert at hc_zero, a zero
; expert whose output is 0, so the GPU's routed GEMVs cover the hits and the
; CPU computes only the misses; A_OUT = GPU routed + CPU routed + shared.
;
; Picks follow the text: a decayed per-layer count picks what to keep. A miss
; whose count beats the coldest slot's replaces it, at most HC_U per token. The
; CPU uploads while it waits for the GPU, a 64 KB-ish chunk at a time, and
; only into layers the GPU cannot touch then: waiting for layer w's picks, the
; GPU is done with every layer below w - 1 and cannot pass layer w's barrier,
; so all layers but w - 1 and w are safe.


%ifndef GU_ROW
%define GU_ROW      1088                    ; IQ4_XS row of 2048
%define DN_ROW      288                     ; Q4_K row of 512
%endif

section .data
align 4
hc_decay:   dd 0.98
hc_admit:   dd 0.8
hc_one:     dd 1.0
hc_big:     dd 1.0e30

section .bss
alignb 32
hc_score:   resd Q_NL * 256                 ; decayed pick counts
hc_slot:    resb Q_NL * 256                 ; expert -> slot | HC_PEND | HC_NONE
alignb 2
hc_exp:     resw Q_NL * 256                 ; slot -> expert (0x7fff empty), bit 15: reserved
alignb 8
hc_base:    resq Q_NL                       ; the layer's slots (GPU VA == CPU VA)
hc_q:       resq HC_QMAX                    ; uploads: l | e << 8 | slot << 16 | chunk << 32
hc_qn:      resd 1
hc_budget:  resd 1                      ; uploads this layer may still start
hc_tok:     resd 1                      ; tokens served
hc_on:      resq 1
hc_C:       resq 1
hc_zero:    resq 1
hc_ups:     resq 1                          ; uploads done
hc_hits:    resq 1
hc_picks:   resq 1
hc_tsc:     resq 1

section .text

; hc_chunk(edi = layer, esi = expert, edx = slot, ecx = chunk): repack one
; chunk of the expert into its slot. Chunk 0 first unlinks the slot's old
; expert; the last chunk links the new one.
hc_chunk:
%ifdef HCSTAT
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     [hc_tsc], rax
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    call    hc_chunk_
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     [hc_tsc], rax
    ret
hc_chunk_:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15d, ecx
    imul    rbp, r14, HC_SLOT
    lea     rax, [hc_base]
    add     rbp, [rax + r12 * 8]            ; the slot
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    add     rbx, rax                        ; the layer
    test    r15d, r15d
    jnz     .rep
    mov     rcx, r12
    shl     rcx, 8
    add     rcx, r14
    lea     rax, [hc_exp]
    movzx   edx, word [rax + rcx * 2]
    mov     word [rax + rcx * 2], 0xffff    ; reserved, empty
    and     edx, 0x7fff
    cmp     edx, 0x7fff
    je      .rep
    mov     rax, [rbx + L_TAB]              ; old expert -> the zero expert
    mov     r8, [hc_zero]
    mov     [rax + rdx * 8], r8
    add     r8, GU_BLK
    mov     [rax + 2048 + rdx * 8], r8
    mov     rcx, r12
    shl     rcx, 8
    add     rcx, rdx
    lea     rax, [hc_slot]
    mov     byte [rax + rcx], HC_NONE
.rep:
    cmp     r15d, 16
    jae     .down
    ; 64 gate|up rows: dst rows 64c.., src rows 64 (c & 7) of gate (c < 8) or up
    mov     rsi, [rbx + L_CDESC]
    cmp     r15d, 8
    jb      .gate
    mov     rsi, [rbx + L_CDESC + 8]
.gate:
    imul    rax, r13, 512 * GU_ROW
    add     rsi, rax
    mov     eax, r15d
    and     eax, 7
    imul    eax, eax, 64 * GU_ROW
    add     rsi, rax
    mov     eax, r15d
    shl     eax, 6                          ; dst row
    mov     rdi, rax
    shl     rdi, 10
    add     rdi, rbp                        ; Q: row * 1024
    mov     rdx, rax
    shl     rdx, 6
    lea     rdx, [rbp + rdx + 1024 * 1024]  ; scales: row * 64
    mov     rcx, rax
    shl     rcx, 4
    lea     rcx, [rbp + rcx + 1024 * 1024 + 65536] ; d: row * 16
    mov     ebx, 64 * 8
.gb:
    call    kq_repack_iq4xs
    add     rsi, 136
    add     rdi, 128
    add     rdx, 8
    add     rcx, 2
    dec     ebx
    jnz     .gb
    jmp     .done
.down:
    ; 128 down rows: rows 128 (c - 16)..
    imul    rax, r13, 2048 * DN_ROW
    mov     rsi, [rbx + L_CDESC + 16]
    add     rsi, rax
    mov     eax, r15d
    sub     eax, 16
    shl     eax, 7                          ; row
    imul    r8d, eax, DN_ROW
    add     rsi, r8
    lea     r9, [rbp + GU_BLK]
    mov     rdi, rax
    shl     rdi, 8
    add     rdi, r9                         ; Q: row * 256
    mov     rdx, rax
    shl     rdx, 5
    lea     rdx, [r9 + rdx + 524288]        ; scales: row * 32
    mov     rcx, rax
    shl     rcx, 3
    lea     rcx, [r9 + rcx + 524288 + 65536] ; d: row * 8
    mov     ebx, 128 * 2
.db:
    call    kq_repack_q4k                   ; rdi += 128
    add     rsi, 144
    add     rdx, 16
    add     rcx, 4
    dec     ebx
    jnz     .db
.done:
    cmp     r15d, HC_CHUNKS - 1
    jne     .out
    sfence                                  ; the data before the table entry
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    mov     rax, [rax + rbx + L_TAB]
    mov     [rax + r13 * 8], rbp
    lea     rcx, [rbp + GU_BLK]
    mov     [rax + 2048 + r13 * 8], rcx
    mov     rcx, r12
    shl     rcx, 8
    lea     rax, [hc_slot]
    add     rax, rcx
    mov     [rax + r13], r14b
    add     rcx, r14
    lea     rax, [hc_exp]
    mov     [rax + rcx * 2], r13w
    inc     qword [hc_ups]
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_layer_init(edi = layer) -> rax = 0 | negative: the layer's slots hold
; experts 0 .. C-1, every other expert points at the zero expert
hc_layer_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     rdi, [hc_C]
    imul    rdi, rdi, HC_SLOT
    mov     esi, KA_PUBLIC
    call    kfd_alloc
    test    rax, rax
    js      .out
    lea     rcx, [hc_base]
    mov     [rcx + r12 * 8], rax
    imul    rbx, r12, L_SIZE
    lea     rax, [m_lw]
    add     rbx, rax
    mov     r14, r12
    shl     r14, 8                          ; l * 256
    xor     r13d, r13d
.e:                                         ; all experts: zero, none, score 0
    mov     rax, [rbx + L_TAB]
    mov     rcx, [hc_zero]
    mov     [rax + r13 * 8], rcx
    add     rcx, GU_BLK
    mov     [rax + 2048 + r13 * 8], rcx
    lea     rax, [hc_slot]
    add     rax, r14
    mov     byte [rax + r13], HC_NONE
    lea     rax, [hc_exp]
    lea     rcx, [r14 + r13]
    mov     word [rax + rcx * 2], 0x7fff
    lea     rax, [hc_score]
    mov     dword [rax + rcx * 4], 0
    inc     r13d
    cmp     r13d, 256
    jb      .e
    xor     r13d, r13d                      ; slot s <- expert s
.s:
    cmp     r13, [hc_C]
    jae     .ok
    xor     ebx, ebx
.c:
    mov     edi, r12d
    mov     esi, r13d
    mov     edx, r13d
    mov     ecx, ebx
    call    hc_chunk
    inc     ebx
    cmp     ebx, HC_CHUNKS
    jb      .c
    inc     r13d
    jmp     .s
.ok:
    xor     eax, eax
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; hc_pick(edi = layer) -> eax = mask of the picks in [m_hx] the GPU serves
hc_pick:
    cmp     rdi, [m_expv]
    jne     .nb
    inc     dword [hc_tok]                  ; first cache layer of the token
.nb:
    ; a layer starts an upload every HC_EVERY tokens, the layers in turn
    mov     eax, [hc_tok]
    add     eax, edi
    xor     edx, edx
    mov     ecx, HC_EVERY
    div     ecx
    xor     eax, eax
    test    edx, edx
    jnz     .nbud
    mov     eax, 1
.nbud:
    mov     [hc_budget], eax
    mov     rsi, [m_hx]
    mov     r8, rdi
    shl     r8, 8
    lea     rax, [hc_slot]
    add     r8, rax
    xor     eax, eax
    xor     ecx, ecx
.k:
    mov     edx, [rsi + 8192 + rcx * 4]
    and     edx, 255
    cmp     byte [r8 + rdx], HC_PEND
    jae     .m
    bts     eax, ecx
    inc     qword [hc_hits]
.m:
    inc     ecx
    cmp     ecx, 8
    jb      .k
    add     qword [hc_picks], 8
    ret

; hc_learn(edi = layer, esi = hit mask): decay and count the picks, queue the
; misses that beat the coldest slot
hc_learn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi
    mov     r13d, esi
    mov     r14, r12
    shl     r14, 8                          ; l * 256
    lea     rbx, [hc_score]
    lea     rbx, [rbx + r14 * 4]            ; this layer's scores
    vbroadcastss ymm1, [hc_decay]
    xor     ecx, ecx
.d:
    vmulps  ymm0, ymm1, [rbx + rcx * 4]
    vmovaps [rbx + rcx * 4], ymm0
    add     ecx, 8
    cmp     ecx, 256
    jb      .d
    vzeroupper
    mov     rsi, [m_hx]
    vmovss  xmm1, [hc_one]
    xor     ecx, ecx
.cnt:
    mov     edx, [rsi + 8192 + rcx * 4]
    and     edx, 255
    vaddss  xmm0, xmm1, [rbx + rdx * 4]
    vmovss  [rbx + rdx * 4], xmm0
    inc     ecx
    cmp     ecx, 8
    jb      .cnt
    xor     r15d, r15d                      ; pick k
.miss:
    bt      r13d, r15d
    jc      .next
    cmp     dword [hc_budget], 0
    je      .out
    cmp     dword [hc_qn], HC_QMAX
    jae     .out
    mov     rsi, [m_hx]
    mov     ebp, [rsi + 8192 + r15 * 4]
    and     ebp, 255                        ; expert
    lea     rax, [hc_slot]
    add     rax, r14
    cmp     byte [rax + rbp], HC_PEND       ; queued already (or cached)
    jbe     .next
    ; the coldest unreserved slot
    lea     r8, [hc_exp]
    lea     r8, [r8 + r14 * 2]
    mov     r9d, -1                         ; victim slot
    vmovss  xmm2, [hc_big]
    xor     ecx, ecx
.v:
    cmp     rcx, [hc_C]
    jae     .vd
    movzx   eax, word [r8 + rcx * 2]
    test    eax, 0x8000
    jnz     .vn
    vxorps  xmm0, xmm0, xmm0
    vsubss  xmm0, xmm0, [hc_one]             ; empty: -1
    cmp     eax, 0x7fff
    je      .vc
    vmovss  xmm0, [rbx + rax * 4]
.vc:
    vucomiss xmm0, xmm2
    jae     .vn
    vmovss  xmm2, xmm0
    mov     r9d, ecx
.vn:
    inc     ecx
    jmp     .v
.vd:
    test    r9d, r9d
    js      .next
    vmovss  xmm0, [rbx + rbp * 4]
    vmulss  xmm0, xmm0, [hc_admit]
    vucomiss xmm2, xmm0
    jae     .next
    or      word [r8 + r9 * 2], 0x8000      ; reserve the slot
    lea     rax, [hc_slot]
    add     rax, r14
    mov     byte [rax + rbp], HC_PEND
    mov     rax, r9
    shl     rax, 16
    or      rax, r12
    mov     rcx, rbp
    shl     rcx, 8
    or      rax, rcx                        ; l | e << 8 | slot << 16, chunk 0
    mov     ecx, [hc_qn]
    lea     rdx, [hc_q]
    mov     [rdx + rcx * 8], rax
    inc     dword [hc_qn]
    dec     dword [hc_budget]
.next:
    inc     r15d
    cmp     r15d, 8
    jb      .miss
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hc_work(edi = layer whose picks the CPU waits for) -> eax = 1 if it did a
; chunk: the first queued upload into a layer other than w - 1 and w
hc_work:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12d, edi
    xor     ebx, ebx
.f:
    cmp     ebx, [hc_qn]
    jae     .none
    lea     rax, [hc_q]
    mov     rax, [rax + rbx * 8]
    movzx   ecx, al                         ; its layer
    cmp     ecx, r12d
    je      .skip
    lea     edx, [rcx + 1]
    cmp     edx, r12d
    je      .skip
    mov     edi, ecx
    movzx   esi, ah
    mov     rdx, rax
    shr     rdx, 16
    movzx   edx, dx
    mov     rcx, rax
    shr     rcx, 32
    push    rcx
    push    rcx
    call    hc_chunk
    pop     rcx
    pop     rcx
    inc     ecx
    lea     rax, [hc_q]
    cmp     ecx, HC_CHUNKS
    jae     .fin
    mov     edx, ecx
    shl     rdx, 32
    mov     ecx, [rax + rbx * 8]
    or      rdx, rcx
    mov     [rax + rbx * 8], rdx            ; next chunk
    jmp     .did
.fin:
    dec     dword [hc_qn]                   ; done: the last entry takes its place
    mov     ecx, [hc_qn]
    mov     rdx, [rax + rcx * 8]
    mov     [rax + rbx * 8], rdx
.did:
    mov     eax, 1
    jmp     .out
.skip:
    inc     ebx
    jmp     .f
.none:
    xor     eax, eax
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
