; tests/fuzz/dns_shim.asm -- host fuzz shim for the real DNS codec (net/dns.inc).
; dns_fuzz_parse enters dns_parse_reply with the id the message itself carries, so every
; input gets past the transaction check and into the name and record walk. dns_fuzz_build
; enters dns_build_query, writing into dns_fuzz_out, which is followed by a zeroed canary
; zone that the C side verifies is still zero. The resolver (dns_resolve, net_dns_rx) is
; assembled but not entered: its transmit path, poll and clock are stubbed.
bits 64
default rel
global dns_fuzz_parse, dns_fuzz_build
global dns_fuzz_out, cz_dnsout

section .bss
alignb 64
net_up:        resb 1
dns_state:     resb 1
dns_result:    resb 1
alignb 4
net_dns:       resd 1
net_gw:        resd 1
dns_server:    resd 1
dns_ip:        resd 1
dns_id:        resw 1
dns_port:      resw 1
alignb 64
dns_buf:       resb 512
alignb 64
dns_fuzz_out:  resb 271                 ; the longest query dns_build_query can write
cz_dnsout:     resb 256
alignb 64

section .data
fuzz_qname: db 7,"example",3,"com",0

section .text
net_udp_send:
net_poll_rx_only:
net_now_ms:
    xor eax,eax
    ret

%include "net/dns.inc"

; int dns_fuzz_parse(const void* msg /rdi/, unsigned long len /rsi/) -> DNS_* code
dns_fuzz_parse:
    xor edx,edx
    cmp rsi,2
    jb .call
    movzx edx,word [rdi]
    rol dx,8
.call:
    lea rcx,[fuzz_qname]
    jmp dns_parse_reply

; int dns_fuzz_build(const void* name /rdi/, unsigned long len /rsi/) -> length / 0
dns_fuzz_build:
    lea rdx,[dns_fuzz_out]
    mov ecx,0x1234
    jmp dns_build_query
