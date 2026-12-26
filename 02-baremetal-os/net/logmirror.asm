; ============================================================================
; logmirror.asm - /log: a copy of the console on the network (NET=1 builds)
;
; Every byte the console prints (the screen and COM1 get the same bytes) is also
; kept in a ring here, and whenever the kernel waits at the prompt the ring is
; sent as UDP datagrams to a receiver (tools/loghost.py, or `nc -u -l`). Nothing
; is sent while a reply is being generated, so decode is not touched: the text
; arrives when the prompt comes back. The ring holds the boot banner too, so a
; receiver named at the prompt still gets everything from power-on, as long as
; less than 16 KiB was printed before.
;
; /log                        usage, then the state: receiver, bytes sent, dropped
; /log host=a.b.c.d port=N    the receiver (port 5556 unless changed); either or both
; /log off                    forget the receiver (the ring keeps filling)
; The boot options log_host= log_port= are the same settings as defaults. The
; network itself is started by /net start; /log only uses it, and does not renew
; a DHCP lease (/net and /tlog do when they are used).
; Trusted LAN only: plain UDP, nothing is authenticated or encrypted.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   void logmirror_putc(uint8 ch /*dil*/)    keep one console byte; clobbers rax, rcx only
;   void logmirror_flush(void)               send what the ring holds, when a receiver is
;                                            set and the network is started (the console's
;                                            wait loop calls it)
;   int  logmirror_cmd(char *line /*rdi*/)   the /log command: eax = 1 handled (it writes
;                                            into the line), 0 not ours
;   int  logmirror_opt(const char *key /*rdi*/, const char *val /*rsi*/)
;                                            log_host= log_port=: eax = 1 taken, 2 ours but
;                                            the value was bad, 0 not ours
; ============================================================================

bits 64
default rel

global logmirror_putc
global logmirror_flush
global logmirror_flush_all
global logmirror_cmd
global logmirror_opt
extern str_eq
extern parse_u64
extern net_parse_ip
extern net_print
extern net_print_u
extern net_print_ip
extern netcmd_up
extern net_udp_send
extern net_arp_probe
extern net_deadline
extern net_expired
extern net_poll

%define puts net_print
%define putu net_print_u
%define pip net_print_ip

%define RING_BYTES      16384           ; a power of two
%define RING_MASK       (RING_BYTES - 1)
%define DGRAM_MAX       1400            ; bytes per datagram (net_udp_send takes up to 1472)
%define DEFAULT_PORT    5556
%define RETRY_MS        1000            ; after a failed send, leave the network alone this long
%define SETTLE_MS       1000            ; a line without its newline yet waits this long for more
%define DRAIN_MS        500             ; /reboot, /halt: retry a full transmit queue this long
%define GRACE_MS        50              ; ... then give the card this long to put the last frame on the wire
%define COALESCE_BYTES  1024            ; ... unless this much is waiting

section .text

; ---------------------------------------------------------------------------
; logmirror_putc: ring[head++] = ch; when the ring is full the oldest byte goes
; ---------------------------------------------------------------------------
logmirror_putc:
    mov     eax, [rel g_head]
    mov     ecx, eax
    sub     ecx, [rel g_tail]
    cmp     ecx, RING_BYTES
    jb      .room
    inc     dword [rel g_tail]
    inc     dword [rel g_dropped]
.room:
    and     eax, RING_MASK
    lea     rcx, [rel g_ring]
    mov     [rcx + rax], dil
    inc     dword [rel g_head]
    ret

; ---------------------------------------------------------------------------
; logmirror_flush_all: before /reboot and /halt, send everything the ring
; holds, prompt and all, without the settle wait. A full transmit queue is
; retried for up to DRAIN_MS with the stack polled in between; once the ring
; is empty the card gets GRACE_MS to put the last frame on the wire, since the
; drivers queue frames and do not report their transmission. A receiver whose
; address is not known yet loses the lines, as before: no ARP wait here.
; ---------------------------------------------------------------------------
logmirror_flush_all:
    push    rbx
    call    netcmd_up
    test    eax, eax
    jz      .out                        ; network not started: nothing can go
    mov     dword [rel g_force], 1
    mov     edi, DRAIN_MS
    call    net_deadline
    mov     rbx, rax
.again:
    call    logmirror_flush             ; sends what the card takes; a refused frame leaves the rest
    mov     eax, [rel g_head]
    cmp     eax, [rel g_tail]
    je      .drained
    cmp     dword [rel g_unresolved], 0
    jne     .forced_off                 ; address not cached: give up, do not loop on ARP requests
    call    net_poll
    mov     rdi, rbx
    call    net_expired
    test    eax, eax
    jz      .again
    jmp     .forced_off                 ; the queue stayed full for DRAIN_MS: the rest is lost
.drained:
    mov     edi, GRACE_MS
    call    net_deadline
    mov     rbx, rax
.grace:
    call    net_poll
    mov     rdi, rbx
    call    net_expired
    test    eax, eax
    jz      .grace
.forced_off:
    mov     dword [rel g_force], 0
.out:
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; logmirror_flush
; ---------------------------------------------------------------------------
logmirror_flush:
    cmp     dword [rel g_host], 0
    je      .r0
    cmp     dword [rel g_busy], 0       ; never from inside a send
    jne     .r0
    mov     eax, [rel g_head]
    cmp     eax, [rel g_tail]
    je      .r0
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes + 16: 16-byte aligned at calls
    mov     dword [rel g_busy], 1
    mov     rdi, [rel g_retry_at]       ; after a failure, wait before trying again
    test    rdi, rdi
    jz      .up
    cmp     dword [rel g_force], 0
    jne     .up
    call    net_expired
    test    eax, eax
    jz      .done
    mov     qword [rel g_retry_at], 0
.up:
    call    netcmd_up
    test    eax, eax
    jz      .done                       ; not started: keep the bytes
    ; Send whole lines at once: a complete line (newline last) or a kilobyte go now;
    ; a partial line (a prompt, a line being typed) waits SETTLE_MS after its last
    ; byte, so typing is not one datagram per keystroke.
    mov     eax, [rel g_head]
    cmp     eax, [rel g_head_seen]
    je      .settled
    mov     [rel g_head_seen], eax
    mov     edi, SETTLE_MS
    call    net_deadline
    mov     [rel g_settle], rax
.settled:
    mov     eax, [rel g_head]
    mov     r13d, eax                   ; send limit: all of it, unless a partial line is held back
    cmp     dword [rel g_force], 0
    jne     .send                       ; /reboot, /halt: everything, now
    mov     ecx, eax
    sub     ecx, [rel g_tail]
    cmp     ecx, COALESCE_BYTES
    jae     .send                       ; a kilobyte waiting: all of it
    dec     eax
    and     eax, RING_MASK
    lea     rdx, [rel g_ring]
    cmp     byte [rdx + rax], 10
    je      .send                       ; the newest byte ends a line: all of it
    mov     rdi, [rel g_settle]
    call    net_expired
    test    eax, eax
    jnz     .send                       ; the partial line has waited long enough: all of it
    ; Complete lines go now; only the trailing partial line (a prompt, a line being
    ; typed) waits. Find the last newline (at most COALESCE_BYTES back).
    mov     ecx, [rel g_head]
    mov     edx, [rel g_tail]
    lea     r8, [rel g_ring]
.back:
    cmp     ecx, edx
    je      .done                       ; no complete line waiting
    lea     eax, [rcx - 1]
    and     eax, RING_MASK
    cmp     byte [r8 + rax], 10
    je      .cut
    dec     ecx
    jmp     .back
.cut:
    mov     r13d, ecx                   ; up to and including that newline
.send:
    ; Never let net_udp_send resolve the receiver from inside the console's loop:
    ; its ARP wait (up to eight 250 ms rounds) would hold the keyboard. Ask the
    ; stack first; when the address is not cached yet it sends one ARP request and
    ; we keep the bytes, asking again after RETRY_MS. Every send passes here.
    mov     edi, [rel g_host]
    call    net_arp_probe
    cmp     eax, 1
    je      .resolved
    test    eax, eax
    jnz     .fail                       ; no route, or the card took no frame: counted
    mov     dword [rel g_unresolved], 1
    mov     edi, RETRY_MS
    call    net_deadline
    mov     [rel g_retry_at], rax
    jmp     .done
.resolved:
    mov     dword [rel g_unresolved], 0
.chunk:
    mov     eax, r13d
    mov     ebx, [rel g_tail]
    sub     eax, ebx                    ; bytes to send
    jz      .done
    cmp     eax, DGRAM_MAX
    jbe     .len
    mov     eax, DGRAM_MAX
.len:
    mov     r12d, eax
    lea     r8, [rel g_ring]
    lea     r9, [rel g_tx]
    xor     ecx, ecx                    ; copy ring[tail .. tail+len) (it may wrap)
.cp:
    lea     edx, [rbx + rcx]
    and     edx, RING_MASK
    mov     al, [r8 + rdx]
    mov     [r9 + rcx], al
    inc     ecx
    cmp     ecx, r12d
    jb      .cp
    mov     edi, [rel g_host]
    mov     esi, [rel g_port]
    mov     eax, DEFAULT_PORT           ; source port
    shl     eax, 16
    or      esi, eax
    lea     rdx, [rel g_tx]
    mov     ecx, r12d
    call    net_udp_send
    test    eax, eax
    jnz     .fail
    add     [rel g_tail], r12d
    add     [rel g_sent], r12d
    inc     dword [rel g_dgrams]
    jmp     .chunk
.fail:
    inc     dword [rel g_fails]
    mov     edi, RETRY_MS
    call    net_deadline
    mov     [rel g_retry_at], rax
.done:
    mov     dword [rel g_busy], 0
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
.r0:
    ret

; ---------------------------------------------------------------------------
; the two settings
; ---------------------------------------------------------------------------
set_host:                               ; rsi = "a.b.c.d" -> eax 1 / 2 (bad, unchanged)
    sub     rsp, 8
    call    net_parse_ip
    test    eax, eax
    jz      .bad
    mov     [rel g_host], eax
    mov     dword [rel g_unresolved], 0 ; a new receiver starts afresh: probe it at the next idle pass
    mov     qword [rel g_retry_at], 0
    cmp     dword [rel g_port], 0
    jne     .ok
    mov     dword [rel g_port], DEFAULT_PORT
.ok:
    mov     eax, 1
    add     rsp, 8
    ret
.bad:
    mov     eax, 2
    add     rsp, 8
    ret

set_port:                               ; rsi = "N" (1 to 5 digits, 1..65535) -> eax 1 / 2
    sub     rsp, 8
    xor     ecx, ecx
.dg:
    movzx   eax, byte [rsi + rcx]
    test    eax, eax
    jz      .dgend
    sub     eax, '0'
    cmp     eax, 9
    ja      .bad
    inc     ecx
    cmp     ecx, 5
    jbe     .dg
    jmp     .bad
.dgend:
    test    ecx, ecx
    jz      .bad
    mov     rdi, rsi
    call    parse_u64
    test    rax, rax
    jz      .bad
    cmp     rax, 65535
    ja      .bad
    mov     [rel g_port], eax
    mov     eax, 1
    add     rsp, 8
    ret
.bad:
    mov     eax, 2
    add     rsp, 8
    ret

; ---------------------------------------------------------------------------
; logmirror_opt: boot options log_host= log_port=
; ---------------------------------------------------------------------------
logmirror_opt:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rsi, [rel key_lhost]
    call    str_eq
    test    eax, eax
    jz      .p
    mov     rsi, r12
    call    set_host
    jmp     .r
.p: mov     rdi, rbx
    lea     rsi, [rel key_lport]
    call    str_eq
    test    eax, eax
    jz      .no
    mov     rsi, r12
    call    set_port
    jmp     .r
.no:
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; logmirror_cmd: /log [host=a.b.c.d] [port=N] [off]
; ---------------------------------------------------------------------------
logmirror_cmd:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; [rsp] = the byte that ended a word, [rsp+8] = value
    mov     rbx, rdi
    cmp     dword [rbx], '/log'
    jne     .no
    movzx   eax, byte [rbx + 4]
    test    al, al
    jz      .show
    cmp     al, ' '
    jne     .no
    lea     r12, [rbx + 5]
.word:
    cmp     byte [r12], ' '
    jne     .w1
    inc     r12
    jmp     .word
.w1:
    cmp     byte [r12], 0
    je      .show
    mov     r13, r12                    ; find the end of the word
.we:
    cmp     byte [r13], 0
    je      .wz
    cmp     byte [r13], ' '
    je      .wz
    inc     r13
    jmp     .we
.wz:
    mov     al, [r13]
    mov     [rsp], al
    mov     byte [r13], 0
    mov     rdi, r12                    ; "off"
    lea     rsi, [rel s_off]
    call    str_eq
    test    eax, eax
    jz      .kv
    mov     dword [rel g_host], 0
    jmp     .next
.kv:
    mov     rcx, r12                    ; key=value
.eq:
    cmp     byte [rcx], 0
    je      .unknown
    cmp     byte [rcx], '='
    je      .haveeq
    inc     rcx
    jmp     .eq
.haveeq:
    mov     byte [rcx], 0
    lea     rax, [rcx + 1]
    mov     [rsp + 8], rax
    mov     rdi, r12
    lea     rsi, [rel s_host]
    call    str_eq
    test    eax, eax
    jz      .kport
    mov     rsi, [rsp + 8]
    call    set_host
    jmp     .kr
.kport:
    mov     rdi, r12
    lea     rsi, [rel s_port]
    call    str_eq
    test    eax, eax
    jz      .unknown
    mov     rsi, [rsp + 8]
    call    set_port
.kr:
    cmp     eax, 2
    jne     .next
    lea     rsi, [rel s_c_bad]
    call    puts
    mov     rsi, r12
    call    puts
    lea     rsi, [rel s_nl]
    call    puts
    jmp     .handled
.unknown:
    lea     rsi, [rel s_c_unknown]
    call    puts
    mov     rsi, r12
    call    puts
    lea     rsi, [rel s_nl]
    call    puts
    lea     rsi, [rel s_usage]
    call    puts
    jmp     .handled
.next:
    mov     al, [rsp]
    test    al, al
    jz      .show
    lea     r12, [r13 + 1]
    jmp     .word
.show:
    lea     rsi, [rel s_usage]
    call    puts
    lea     rsi, [rel s_state]
    call    puts
    mov     edi, [rel g_host]
    test    edi, edi
    jz      .unset
    call    pip
    lea     rsi, [rel s_colon]
    call    puts
    mov     esi, [rel g_port]
    call    putu
    cmp     dword [rel g_unresolved], 0
    je      .counts
    lea     rsi, [rel s_unresolved]
    call    puts
    jmp     .counts
.unset:
    lea     rsi, [rel s_notset]
    call    puts
.counts:
    lea     rsi, [rel s_sent]
    call    puts
    mov     esi, [rel g_sent]
    call    putu
    lea     rsi, [rel s_in]
    call    puts
    mov     esi, [rel g_dgrams]
    call    putu
    lea     rsi, [rel s_dgrams]
    call    puts
    mov     esi, [rel g_fails]
    call    putu
    lea     rsi, [rel s_failed]
    call    puts
    mov     eax, [rel g_head]
    sub     eax, [rel g_tail]
    mov     esi, eax
    call    putu
    lea     rsi, [rel s_held]
    call    puts
    mov     esi, [rel g_dropped]
    call    putu
    lea     rsi, [rel s_dropped]
    call    puts
.handled:
    mov     eax, 1
    jmp     .ret
.no:
    xor     eax, eax
.ret:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
key_lhost:  db "log_host", 0
key_lport:  db "log_port", 0
s_host:     db "host", 0
s_port:     db "port", 0
s_off:      db "off", 0
s_colon:    db ":", 0
s_nl:       db 10, 0
s_usage:    db "Usage: /log [host=a.b.c.d] [port=N] [off]   (a copy of the console, UDP, trusted LAN only)", 10, 0
s_state:    db "Console log: receiver ", 0
s_notset:   db "not set", 0
s_sent:     db "; sent ", 0
s_in:       db " bytes in ", 0
s_dgrams:   db " datagrams, ", 0
s_failed:   db " failed; ring holds ", 0
s_unresolved: db " (hardware address not known yet, asking)", 0
s_held:     db " bytes, ", 0
s_dropped:  db " dropped", 10, 0
s_c_unknown: db "Unknown option: ", 0
s_c_bad:    db "Bad value for: ", 0

section .bss
alignb 16
g_ring:     resb RING_BYTES
g_tx:       resb DGRAM_MAX
g_head:     resd 1                  ; free-running byte counters: head - tail = bytes waiting
g_tail:     resd 1
g_host:     resd 1                  ; receiver address, 0 = none
g_port:     resd 1                  ; DEFAULT_PORT once a host is set, unless port= said otherwise
g_busy:     resd 1
g_sent:     resd 1
g_dgrams:   resd 1
g_fails:    resd 1
g_dropped:  resd 1
g_retry_at: resq 1
g_unresolved: resd 1                ; 1 while the receiver's (or gateway's) MAC is not cached
g_force:    resd 1                  ; 1 inside logmirror_flush_all
g_settle:   resq 1                  ; TSC deadline after which a partial line is sent anyway
g_head_seen: resd 1                 ; g_head at the last flush call: a change restarts the wait
