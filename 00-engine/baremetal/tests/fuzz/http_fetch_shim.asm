; tests/fuzz/http_fetch_shim.asm -- host fuzz shim for the real http_get code
; (net/http_fetch.inc, with net/http_buf.inc's JSON escaper). hfetch_fuzz_url enters
; hf_parse_url. hfetch_fuzz_resp feeds a server's bytes to hf_consume in two pieces, ends
; the stream with hf_eof and formats the tool response with hf_format into the caller's
; buffer. Every buffer the parser writes is followed by a zeroed canary zone that the C side
; verifies is still zero. hf_fetch is assembled but not entered: DNS and TCP are stubbed.
bits 64
default rel
global hfetch_fuzz_url, hfetch_fuzz_resp
global hf_host, hf_host_len, hf_path, hf_path_len, hf_port
global hf_phase, hf_err, hf_status, hf_body_len, hf_hdr_len, hf_truncated
global cz_ctype, cz_location, cz_hdr, cz_body
%define DNS_E_NAME      1               ; mirrors net/dns.inc
%define DNS_E_TIMEOUT   2
%define DNS_E_NXDOMAIN  3
%define DNS_E_NOADDR    4
%define DNS_E_NOSERVER  7
%define DNS_E_DOWN      8
%define TCPC_EST        2               ; mirrors net/tcp_client.inc
%define TCPC_PEER_FIN   3
%define HF_HDR_CAP      4096            ; net/http_fetch.inc's defaults, needed before it
%define HF_BODY_CAP     8192

section .data
%include "net/http_fetch_data.inc"

section .bss
alignb 64
net_up:          resb 1
alignb 8
net_ip:          resd 1
net_mask:        resd 1
tcpc_place:      resq 1
tcpc_skip:       resq 1
hf_host:         resq 1
hf_path:         resq 1
hf_clen:         resq 1
hf_got:          resq 1
hf_host_len:     resd 1
hf_path_len:     resd 1
hf_port:         resd 1
hf_status:       resd 1
hf_hdr_len:      resd 1
hf_body_len:     resd 1
hf_chunk_left:   resd 1
hf_phase:        resb 1
hf_err:          resb 1
hf_truncated:    resb 1
hf_chunked:      resb 1
hf_chunk_digits: resb 1
hf_chunk_ext:    resb 1
hf_dns_err:      resb 1
alignb 64
hf_req:          resb 1472
alignb 64
hf_ctype:        resb 64
cz_ctype:        resb 256
alignb 64
hf_location:     resb 256
cz_location:     resb 256
alignb 64
hf_hdr:          resb HF_HDR_CAP
cz_hdr:          resb 256
alignb 64
hf_body:         resb HF_BODY_CAP
cz_body:         resb 256
alignb 64

section .text
dns_resolve:
tcpc_connect:
tcpc_send:
tcpc_pump:
tcpc_close:
net_now_ms:
    xor eax,eax
    ret

%include "net/http_buf.inc"
%include "net/http_fetch.inc"

; int hfetch_fuzz_url(const void* url /rdi/, unsigned long len /rsi/) -> HF_* code
hfetch_fuzz_url:
    jmp hf_parse_url

; unsigned long hfetch_fuzz_resp(const void* resp /rdi/, unsigned long len /rsi/,
;     unsigned long split /rdx/, void* out /rcx/, unsigned long out_cap /r8/)
;     -> bytes of JSON written to out
hfetch_fuzz_resp:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov rbx,rdx
    mov r15,rcx
    lea r14,[rcx+r8]                    ; hf_format's bound
    call hf_reset
    cmp rbx,r13
    cmova rbx,r13
    mov rdi,r12
    mov esi,ebx
    call hf_consume
    test eax,eax
    jz .end
    lea rdi,[r12+rbx]
    mov rsi,r13
    sub rsi,rbx
    call hf_consume
.end:
    call hf_eof
    xor eax,eax
    cmp byte [hf_phase],HF_P_DONE
    je .format
    movzx eax,byte [hf_err]
.format:
    mov rdi,r15
    call hf_format
    mov rax,rdi
    sub rax,r15
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
