; K=1 collects a local reference. Only probe on predictable text. K=2
; must win by 5% to stay on, and loses its lease at a 3% regression.
%define MTP_BASE_ROUNDS 16
%define MTP_PROBE_ROUNDS 8
%define MTP_LEASE_ROUNDS 128
%define MTP_BACKOFF 128

section .bss
alignb 8
mtp_proposals:     resq 1
mtp_started_ns:    resq 1
mtp_elapsed_ns:    resq 1
mtp_window_ns:     resq 1
mtp_reference_ns:  resq 1
mtp_window_tokens: resd 1
mtp_window_rounds: resd 1
mtp_cooldown:      resd 1
mtp_lease:         resd 1
mtp_width:         resd 1
mtp_baked_width:   resd 1
mtp_kv_only:       resb 1

section .text
mtp_policy_reset:
    mov qword [mtp_proposals],0
; Forward, mismatch or attention geometry change invalidates the comparison,
; but not chat counters or the actual shape of the cached graph.
mtp_policy_restart:
    mov dword [mtp_cooldown],0
    mov dword [mtp_lease],0
    mov qword [mtp_reference_ns],0
    mov dword [mtp_width],1
mtp_new_window:
    mov qword [mtp_window_ns],0
    mov dword [mtp_window_rounds],0
    mov dword [mtp_window_tokens],0
    ret

; EDI = committed tokens (1 + accepted). Only observe a drained queue.
; Cost includes draft, verify, KV repair, rollback and any graph rebuild.
mtp_policy_observe:
    cmp dword [mtp_cooldown],0
    je .measure
    dec dword [mtp_cooldown]
    ret
.measure:
    mov rax,[mtp_elapsed_ns]
    test rax,rax
    jle mtp_policy_restart
    add [mtp_window_ns],rax
    add [mtp_window_tokens],edi
    inc dword [mtp_window_rounds]
    mov ecx,[mtp_window_rounds]
    cmp dword [mtp_width],2
    je .wide
    cmp ecx,MTP_BASE_ROUNDS
    jb .done
    cmp dword [mtp_window_tokens],MTP_BASE_ROUNDS+14
    jb mtp_new_window
    mov rax,[mtp_window_ns]
    xor edx,edx
    mov ecx,[mtp_window_tokens]
    div rcx
    mov [mtp_reference_ns],rax
    mov dword [mtp_width],2
    jmp mtp_new_window
.wide:
    ; Stop a clearly losing probe halfway through. Compare sums rather
    ; than averaging per-round rates (a miss commits only one token).
    cmp ecx,MTP_PROBE_ROUNDS/2
    jb .done
    mov eax,[mtp_window_tokens]
    imul rax,[mtp_reference_ns]
    imul rdx,[mtp_window_ns],100
    cmp ecx,MTP_PROBE_ROUNDS
    jae .decide
    imul rax,115
    cmp rdx,rax
    ja .backoff
.done:
    ret
.decide:
    cmp dword [mtp_lease],0
    jne .renew
    imul rax,95
    cmp rdx,rax
    ja .backoff
    mov dword [mtp_lease],MTP_LEASE_ROUNDS
    jmp mtp_new_window
.renew:
    imul rax,103
    cmp rdx,rax
    jae .backoff
    sub dword [mtp_lease],MTP_PROBE_ROUNDS
    jnz mtp_new_window
    jmp mtp_policy_restart
.backoff:
    call mtp_policy_restart
    mov dword [mtp_cooldown],MTP_BACKOFF
    ret
