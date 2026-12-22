; Host test of net/http_fetch.inc: the URL parser, the response consumer at
; every split of its input, the UTF-8 and JSON-size helpers, and whole fetches
; on the real ARP / IPv4 / UDP / DNS / TCP client code. The stub NIC is the
; other end: it answers DNS queries and plays a TCP server that takes one
; request and sends one response. Inputs end at a PROT_NONE page, so a read
; past them faults. Exits 0 on success. On a failure it exits 1 and names the
; check on stderr: check N is the Nth `require` from the top of this file.
bits 64
default rel
global _start

%define NET_DNS 1
%define NET_TCP_CLIENT 1
%define NET_HTTP_FETCH 1
%define TCPC_SYN_TRIES 3

%macro say 1+
%endmacro
%macro field 2+
%endmacro
%macro reserve_align 1
    alignb %1
%endmacro

%include "net/tcp_layout.inc"

section .text
%include "net/eth_arp.inc"
%include "net/ipv4_icmp.inc"
%include "net/udp_dhcp.inc"
%include "net/dns.inc"
%include "net/tcp_client.inc"
%include "net/http_buf.inc"
%include "net/http_fetch.inc"

%assign CHECKS 0
%macro require 1
%assign CHECKS CHECKS+1
    %1 %%ok
    mov eax,CHECKS
    jmp failed
%%ok:
%endmacro

%macro str 2+
%1: db %2
%1_len equ $-%1
%endmacro

; same label, len: [rdi .. rdi+len) holds exactly the label's bytes
%macro same 2
    lea rsi,[%1]
    mov ecx,%2
    repe cmpsb
    require je
%endmacro

; url_is url, code: hf_parse_url on the URL, ending at the guard page
%macro url_is 2
    lea rsi,[%1]
    mov edx,%1_len
    call abut
    mov rdi,rax
    mov esi,%1_len
    call hf_parse_url
    cmp eax,%2
    require je
%endmacro

; url_parts host, port, path: what the last hf_parse_url found
%macro url_parts 3
    cmp dword [hf_host_len],%1_len
    require je
    mov rdi,[hf_host]
    same %1, %1_len
    cmp dword [hf_port],%2
    require je
    cmp dword [hf_path_len],%3_len
    require je
    mov rdi,[hf_path]
    same %3, %3_len
%endmacro

; serve response, segment size, mode: what the stub server does next
%macro serve 3
    lea rax,[%1]
    mov [srv_resp],rax
    mov dword [srv_resp_len],%1_len
    mov dword [srv_seg],%2
    mov dword [srv_mode],%3
%endmacro

; fetch url -> eax = HF_* code, with the stub's counters cleared first
%macro fetch 1
    call stub_reset
    lea rdi,[%1]
    mov esi,%1_len
    call hf_fetch
%endmacro

; format_is code, room, label: hf_format for that fetch result, into a buffer
; of room bytes that ends at the guard page, writes exactly the label's text
%macro format_is 3
    mov eax,%1
    mov ecx,%2
    call format
    cmp eax,%3_len
    require je
    mov rdi,[fmt_out]
    same %3, %3_len
%endmacro

; body_is label: the fetched body
%macro body_is 1
    cmp dword [hf_body_len],%1_len
    require je
    lea rdi,[hf_body]
    same %1, %1_len
%endmacro

%define SRV_NORMAL    0                 ; SYN-ACK, the response, FIN
%define SRV_DEAF      1                 ; no answer to the SYN
%define SRV_REFUSE    2                 ; RST to the SYN
%define SRV_SILENT    3                 ; takes the request, sends nothing
%define SRV_NOFIN     4                 ; the response, then keeps the connection open
%define SRV_RST_MID   5                 ; one segment of the response, then RST

%define CASE_SIZE 40                    ; a row of the cases table
%define RXQ_N    64
%define RXQ_SLOT 1600

%define OUR_IP   0x7244a8c0             ; 192.168.68.114 (NBO)
%define DNS_IP   0x3544a8c0             ; 192.168.68.53
%define GW_IP    0x0144a8c0             ; 192.168.68.1
%define LAN_IP   0x1444a8c0             ; 192.168.68.20
%define ANS_IP   0x22d8b85d             ; 93.184.216.34
%define FROZEN   (1 << 40)              ; TSC ticks per ms: no timeout ever expires
%define INSTANT  1                      ; every timeout expires at once

_start:
    cld
    mov eax,9                           ; two pages, the second unreadable
    xor edi,edi
    mov esi,8192
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    syscall
    test rax,rax
    require jns
    mov [guard],rax
    lea rdi,[rax+4096]
    mov esi,4096
    xor edx,edx
    mov eax,10
    syscall
    test eax,eax
    require jz

    ; ---- hf_parse_url --------------------------------------------------
    url_is u_bare, HF_OK
    url_parts h_example, 80, p_none
    url_is u_slash, HF_OK
    url_parts h_example, 80, p_slash
    url_is u_full, HF_OK                ; scheme in capitals, a port, a query; the fragment goes
    url_parts h_Example, 8080, p_full
    url_is u_query, HF_OK
    url_parts h_h, 80, p_query
    url_is u_ip, HF_OK
    url_parts h_ip, 1, p_slash
    url_is u_maxport, HF_OK
    url_parts h_h, 65535, p_slash
    url_is u_https, HF_E_HTTPS
    url_is u_HTTPS, HF_E_HTTPS
    lea rbx,[bad_urls]
.bad_url:
    mov rsi,[rbx]
    test rsi,rsi
    jz .bad_url_done
    mov edx,[rbx+8]
    call abut
    mov rdi,rax
    mov esi,[rbx+8]
    call hf_parse_url
    cmp eax,HF_E_URL
    require je
    add rbx,16
    jmp .bad_url
.bad_url_done:
    ; the longest URL taken, and one byte more
    lea rdi,[long_url]
    mov al,'a'
    mov ecx,HF_URL_MAX+1
    rep stosb
    mov rax,'http://h'
    mov [long_url],rax
    mov byte [long_url+8],'/'
    lea rdi,[long_url]
    mov esi,HF_URL_MAX
    call hf_parse_url
    cmp eax,HF_OK
    require je
    cmp dword [hf_path_len],HF_URL_MAX-8
    require je
    lea rdi,[long_url]
    mov esi,HF_URL_MAX+1
    call hf_parse_url
    cmp eax,HF_E_URL
    require je

    ; ---- hf_consume: one piece, every two-piece split, byte by byte ----
    lea rbx,[cases]
.case:
    cmp qword [rbx],0
    je .cases_done
    xor ebp,ebp                         ; split point; 0 = one piece
.split:
    call hf_reset
    mov rsi,[rbx]
    mov edx,ebp
    test ebp,ebp
    jnz .first
    mov edx,[rbx+8]
.first:
    call abut
    mov rdi,rax
    mov esi,edx
    call hf_consume
    test ebp,ebp
    jz .fed
    test eax,eax
    jz .fed
    mov rsi,[rbx]
    add rsi,rbp
    mov edx,[rbx+8]
    sub edx,ebp
    call abut
    mov rdi,rax
    mov esi,edx
    call hf_consume
.fed:
    call check_case
    inc ebp
    cmp ebp,[rbx+8]
    jb .split
    ; byte by byte
    call hf_reset
    xor ebp,ebp
.byte:
    mov rsi,[rbx]
    add rsi,rbp
    mov edx,1
    call abut
    mov rdi,rax
    mov esi,1
    call hf_consume
    test eax,eax
    jz .bytes_fed
    inc ebp
    cmp ebp,[rbx+8]
    jb .byte
.bytes_fed:
    call check_case
    add rbx,CASE_SIZE
    jmp .case
.cases_done:

    ; header fields land where they belong
    call hf_reset
    lea rdi,[r_redirect]
    mov esi,r_redirect_len
    call hf_consume
    call hf_eof
    cmp dword [hf_status],301
    require je
    lea rdi,[hf_location]
    same x_location, x_location_len+1   ; with its NUL
    call hf_reset
    lea rdi,[r_plain]
    mov esi,r_plain_len
    call hf_consume
    lea rdi,[hf_ctype]
    same x_ctype, x_ctype_len+1
    cmp byte [hf_location],0            ; hf_reset cleared the last one
    require je

    ; a header that never ends is refused once the buffer is full
    call hf_reset
    lea rdi,[big]
    mov al,'x'
    mov ecx,HF_HDR_CAP+64
    rep stosb
    mov rax,'HTTP/1.1'
    mov [big],rax
    mov dword [big+8],' 200'
    mov word [big+12],0x0a0d
    lea rdi,[big]
    mov esi,HF_HDR_CAP+64
    call hf_consume
    test eax,eax
    require jz
    cmp byte [hf_phase],HF_P_FAIL
    require je
    cmp byte [hf_err],HF_E_HEADER
    require je

    ; a body of exactly HF_BODY_CAP bytes is whole; one more byte is cut
    lea rsi,[close_hdr]
    mov ecx,close_hdr_len
    call make_big
    mov dword [big_len],HF_BODY_CAP
    call feed_big
    cmp byte [hf_phase],HF_P_DONE
    require je
    cmp dword [hf_body_len],HF_BODY_CAP
    require je
    cmp byte [hf_truncated],0
    require je
    mov dword [big_len],HF_BODY_CAP+1
    call feed_big
    cmp byte [hf_phase],HF_P_DONE
    require je
    cmp dword [hf_body_len],HF_BODY_CAP
    require je
    cmp byte [hf_truncated],1
    require je
    lea rsi,[hf_body]                   ; and it is the start of what was sent
    mov rdi,[big_body]
    mov ecx,HF_BODY_CAP
    repe cmpsb
    require je

    ; ---- hf_utf8_clean -------------------------------------------------
    lea rsi,[t_utf8]
    mov edx,t_utf8_len
    call abut
    mov rbx,rax
    mov rdi,rax
    mov esi,t_utf8_len
    call hf_utf8_clean
    mov rdi,rbx
    same x_utf8, t_utf8_len

    ; ---- hf_json_fit ---------------------------------------------------
    ; "ab\n" + quote + 0x01 + e-acute costs 1 1 2 2 6 2 = 14 bytes as JSON
    lea rsi,[t_fit]
    mov edx,t_fit_len
    mov ecx,100
    call hf_json_fit
    cmp eax,t_fit_len
    require je
    xor ebx,ebx
.fit:
    lea rsi,[t_fit]
    mov edx,t_fit_len
    movzx ecx,byte [fit_room+rbx]
    call hf_json_fit
    cmp al,[fit_want+rbx]
    require je
    inc ebx
    cmp ebx,fit_cases
    jb .fit

    lea rsi,[t_fit]                     ; a character cut off at the end is left out
    mov edx,t_fit_len-1
    mov ecx,100
    call hf_json_fit
    cmp eax,t_fit_len-2
    require je

    ; ---- hf_err_text: every code has a message -------------------------
    mov ebx,1
.text:
    mov byte [hf_dns_err],DNS_E_NXDOMAIN
    mov eax,ebx
    call hf_err_text
    cmp byte [rsi],'A'
    require jae
    inc ebx
    cmp ebx,HF_E_LAST
    jbe .text
    mov byte [hf_dns_err],DNS_E_NXDOMAIN
    mov eax,HF_E_DNS
    call hf_err_text
    mov rdi,rsi
    same x_nx, x_nx_len+1

    ; ---- hf_fetch ------------------------------------------------------
    mov dword [net_mac+0],0x33221100
    mov word [net_mac+4],0x5544
    mov dword [net_ip],OUR_IP
    mov dword [net_mask],0x00ffffff
    mov dword [net_gw],GW_IP
    mov dword [net_dns],DNS_IP
    mov byte [net_up],1
    lea rbx,[net_arp_table]
    mov dword [rbx+0],DNS_IP
    mov dword [rbx+4],0xccbbaa02
    mov word [rbx+8],0x35dd
    mov word [rbx+10],1
    mov dword [rbx+ARP_ENTRY_SIZE+0],GW_IP
    mov dword [rbx+ARP_ENTRY_SIZE+4],0xccbbaa02
    mov word [rbx+ARP_ENTRY_SIZE+8],0x01dd
    mov word [rbx+ARP_ENTRY_SIZE+10],1
    mov dword [rbx+2*ARP_ENTRY_SIZE+0],LAN_IP
    mov dword [rbx+2*ARP_ENTRY_SIZE+4],0xccbbaa02
    mov word [rbx+2*ARP_ENTRY_SIZE+8],0x14dd
    mov word [rbx+2*ARP_ENTRY_SIZE+10],1
    mov rax,FROZEN
    mov [net_tsc_per_ms],rax
    lea rax,[d_a]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_a_len

    ; a name, through DNS and the gateway, to port 80
    serve r_plain, 1400, SRV_NORMAL
    fetch u_page
    cmp eax,HF_OK
    require je
    cmp dword [hf_status],200
    require je
    body_is x_hello
    cmp byte [hf_truncated],0
    require je
    cmp dword [udp_count],1             ; one DNS query
    require je
    cmp dword [syn_count],1
    require je
    cmp dword [srv_ip],ANS_IP           ; the address DNS gave
    require je
    cmp word [srv_port_be],0x5000       ; port 80
    require je
    cmp dword [req_len],x_req_page_len
    require je
    lea rdi,[req_cap]
    same x_req_page, x_req_page_len
    mov eax,[fin_count]                 ; the client closed its side
    add eax,[rst_count]
    require jnz
    cmp byte [tcpc_state],TCPC_CLOSED
    require je
    format_is HF_OK, 4096, j_plain

    ; an address and a port: no DNS, and the port goes in the Host header
    serve r_plain, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    cmp dword [udp_count],0
    require je
    cmp dword [srv_ip],LAN_IP
    require je
    cmp word [srv_port_be],0x401f       ; port 8000
    require je
    cmp dword [req_len],x_req_lan_len
    require je
    lea rdi,[req_cap]
    same x_req_lan, x_req_lan_len
    body_is x_hello

    ; a chunked response in 7-byte segments
    serve r_chunked, 7, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    body_is x_hello
    cmp byte [hf_truncated],0
    require je

    ; no length: the body ends when the server closes
    serve r_close, 9, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    body_is x_hello

    ; the length is reached and the server keeps the connection open
    serve r_plain, 1400, SRV_NOFIN
    fetch u_lan
    cmp eax,HF_OK
    require je
    body_is x_hello
    mov eax,[fin_count]
    add eax,[rst_count]
    require jnz

    ; 103 Early Hints followed by 200 OK in one segment and split
    serve r_early, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    cmp dword [hf_status],200
    require je
    cmp byte [hf_location],0            ; interim 103 Location must not leak into 200
    require je
    body_is x_hello
    serve r_early, 7, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    cmp dword [hf_status],200
    require je
    body_is x_hello
    ; 101 Switching Protocols is rejected
    serve r_upgrade, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_E_HEADER
    require je

    ; a redirect is reported, not followed
    serve r_redirect, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    cmp dword [hf_status],301
    require je
    cmp dword [syn_count],1
    require je
    format_is HF_OK, 4096, j_redirect

    ; what the model gets: quotes, backslashes, control bytes and bad UTF-8 made safe
    serve r_nasty, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    format_is HF_OK, 4096, j_nasty
    ; a short buffer: the body is cut at a whole character and the object still closes
    serve r_nasty, 1400, SRV_NORMAL
    fetch u_lan
    format_is HF_OK, j_nasty_cut_room, j_nasty_cut
    ; no room at all for the tail: nothing is written past the buffer
    mov ebp,1
.tiny:
    serve r_nasty, 1400, SRV_NORMAL
    fetch u_lan
    xor eax,eax
    mov ecx,ebp
    call format
    cmp eax,ebp
    require jbe
    inc ebp
    cmp ebp,200
    jb .tiny

    ; a body longer than the buffer: the start of it, and the server is cut off
    lea rsi,[big_hdr]
    mov ecx,big_hdr_len
    call make_big
    lea rax,[big]
    mov [srv_resp],rax
    mov dword [srv_resp_len],big_hdr_len+20000
    mov dword [srv_seg],1400
    mov dword [srv_mode],SRV_NORMAL
    fetch u_lan
    cmp eax,HF_OK
    require je
    cmp dword [hf_body_len],HF_BODY_CAP
    require je
    cmp byte [hf_truncated],1
    require je
    lea rsi,[hf_body]
    mov rdi,[big_body]
    mov ecx,HF_BODY_CAP
    repe cmpsb
    require je
    cmp dword [rst_count],0
    require jne
    cmp byte [tcpc_state],TCPC_CLOSED
    require je

    ; not HTTP
    serve r_ssh, 1400, SRV_NORMAL
    fetch u_lan
    cmp eax,HF_E_HEADER
    require je
    cmp byte [tcpc_state],TCPC_CLOSED
    require je

    ; the server resets the connection part of the way through
    serve r_close, 20, SRV_RST_MID
    fetch u_lan
    cmp eax,HF_E_RESET
    require je

    ; connection refused
    serve r_plain, 1400, SRV_REFUSE
    fetch u_lan
    cmp eax,HF_E_CONNECT
    require je
    cmp dword [req_len],0
    require je

    ; nothing sent that should not be: https, a bad URL, a name DNS does not know
    fetch u_https
    cmp eax,HF_E_HTTPS
    require je
    cmp dword [tx_count],0
    require je
    fetch u_space
    cmp eax,HF_E_URL
    require je
    cmp dword [tx_count],0
    require je
    lea rax,[d_nx]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_nx_len
    fetch u_page
    cmp eax,HF_E_DNS
    require je
    cmp byte [hf_dns_err],DNS_E_NXDOMAIN
    require je
    cmp dword [syn_count],0
    require je
    format_is HF_E_DNS, 4096, j_nx

    ; addresses that are never fetched: this machine, loopback, 0.0.0.0, multicast, broadcast
    lea rbx,[bad_addrs]
.bad_addr:
    mov rsi,[rbx]
    test rsi,rsi
    jz .bad_addr_done
    call stub_reset
    mov rdi,[rbx]
    mov esi,[rbx+8]
    call hf_fetch
    cmp eax,HF_E_ADDR
    require je
    cmp dword [tx_count],0
    require je
    add rbx,16
    jmp .bad_addr
.bad_addr_done:
    ; and a name that resolves to one of them (loopback, 0.0.0.0/8, subnet broadcast)
    lea rax,[d_loop]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_loop_len
    fetch u_page
    cmp eax,HF_E_ADDR
    require je
    cmp dword [syn_count],0
    require je
    lea rax,[d_zero2]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_zero2_len
    fetch u_page
    cmp eax,HF_E_ADDR
    require je
    cmp dword [syn_count],0
    require je
    lea rax,[d_sbcast]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_sbcast_len
    fetch u_page
    cmp eax,HF_E_ADDR
    require je
    cmp dword [syn_count],0
    require je
    lea rax,[d_a]
    mov [dns_tmpl],rax
    mov dword [dns_tmpl_len],d_a_len

    ; the link is down
    mov byte [net_up],0
    fetch u_lan
    cmp eax,HF_E_DOWN
    require je
    cmp dword [tx_count],0
    require je
    mov byte [net_up],1

    ; timeouts, with a clock that runs out at once
    mov qword [net_tsc_per_ms],INSTANT
    serve r_plain, 1400, SRV_DEAF       ; no SYN-ACK: TCPC_SYN_TRIES SYNs
    fetch u_lan
    cmp eax,HF_E_CONNECT
    require je
    cmp dword [syn_count],TCPC_SYN_TRIES
    require je
    serve r_plain, 1400, SRV_SILENT     ; the request is taken, nothing comes back
    fetch u_lan
    cmp eax,HF_E_TIMEOUT
    require je
    cmp dword [req_len],x_req_lan_len
    require je
    cmp byte [tcpc_state],TCPC_CLOSED
    require je

    xor edi,edi
    mov eax,60
    syscall

; format(eax = fetch result, ecx = room) -> eax = bytes hf_format wrote into
; [fmt_out], a buffer of room bytes that ends at the guard page. r14 is set
; as agent_exec_tool sets it: 4 bytes before the end. Keeps rbx, rbp.
format:
    push r14
    mov rdi,[guard]
    add rdi,4096
    mov r14,rdi
    sub rdi,rcx
    mov [fmt_out],rdi
    sub r14,4
    cmp r14,rdi
    jae .bound
    mov r14,rdi
.bound:
    call hf_format
    sub rdi,[fmt_out]
    mov eax,edi
    pop r14
    ret

; check_case: the response at rbx was fed (hf_eof not yet called). Its row
; says how the fetch should have come out.
check_case:
    call hf_eof
    mov eax,[rbx+12]                    ; expected phase
    cmp [hf_phase],al
    require je
    cmp al,HF_P_FAIL
    je .fail
    mov eax,[rbx+16]
    cmp [hf_status],eax
    require je
    mov eax,[rbx+20]
    cmp [hf_truncated],al
    require je
    mov eax,[rbx+32]
    cmp [hf_body_len],eax
    require je
    lea rdi,[hf_body]
    mov rsi,[rbx+24]
    mov ecx,eax
    repe cmpsb
    require je
    ret
.fail:
    cmp byte [hf_err],HF_E_HEADER
    require je
    ret

; make_big(rsi = header, ecx = its length): the header, then 20000 bytes of
; a pattern, in big. [big_body] is where the pattern starts.
make_big:
    lea rdi,[big]
    mov [big_hdr_n],ecx
    rep movsb
    mov [big_body],rdi
    xor ecx,ecx
.fill:
    mov eax,ecx
    imul eax,eax,31
    shr eax,3
    and al,0x3f
    add al,'0'
    stosb
    inc ecx
    cmp ecx,20000
    jb .fill
    ret

; feed_big: the header and [big_len] bytes of body in one piece, then the end
feed_big:
    call hf_reset
    lea rdi,[big]
    mov esi,[big_len]
    add esi,[big_hdr_n]
    call hf_consume
    jmp hf_eof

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

; abut(rsi = bytes, edx = length) -> rax = a copy that ends at the guard
; page. Keeps rdx, rbx, rbp.
abut:
    mov rax,[guard]
    add rax,4096
    mov ecx,edx
    sub rax,rcx
    mov rdi,rax
    rep movsb
    ret

; ---- stub NIC --------------------------------------------------------------
stub_reset:
    xor eax,eax
    mov [tx_count],eax
    mov [udp_count],eax
    mov [syn_count],eax
    mov [fin_count],eax
    mov [rst_count],eax
    mov [req_len],eax
    mov [rxq_head],eax
    mov [rxq_tail],eax
    mov dword [srv_seq],0x1000
    ret

; rxq_slot -> rbx = the next frame to fill, with its Ethernet header and the
; fixed part of its IPv4 header written. Exits the test when the queue is full.
rxq_slot:
    mov eax,[rxq_tail]
    cmp eax,RXQ_N
    jb .room
    mov eax,999                         ; the test's queue is too small
    jmp failed
.room:
    imul eax,eax,RXQ_SLOT
    lea rbx,[rxq_buf]
    add rbx,rax
    mov eax,[net_mac+0]
    mov [rbx+0],eax
    mov ax,[net_mac+4]
    mov [rbx+4],ax
    mov dword [rbx+6],0xccbbaa02
    mov word [rbx+10],0x99dd
    mov word [rbx+12],0x0008
    mov word [rbx+14],0x0045            ; IPv4, 20-byte header
    mov dword [rbx+18],0x00400000       ; id 0, DF
    mov byte [rbx+22],64
    mov word [rbx+24],0
    mov eax,[net_ip]
    mov [rbx+30],eax
    ret

; rxq_push: rbx = frame, ecx = IPv4 payload length; [rbx+23] and [rbx+26] set
rxq_push:
    push rcx
    lea eax,[ecx+20]
    rol ax,8
    mov [rbx+16],ax
    lea rdi,[rbx+14]
    mov esi,20
    call net_cksum
    mov [rbx+24],ax
    pop rcx
    mov eax,[rxq_tail]
    lea rdx,[rxq_len]
    add ecx,34
    mov [rdx+rax*4],ecx
    inc dword [rxq_tail]
    ret

net_rx_poll:                            ; rdi = buffer -> eax = length / 0
    mov eax,[rxq_head]
    cmp eax,[rxq_tail]
    jae .none
    inc dword [rxq_head]
    lea rdx,[rxq_len]
    mov ecx,[rdx+rax*4]
    imul eax,eax,RXQ_SLOT
    lea rsi,[rxq_buf]
    add rsi,rax
    mov eax,ecx
    rep movsb
    ret
.none:
    xor eax,eax
    ret

net_tx_send:                            ; rdi = frame, esi = length
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rcx
    push rdx
    push rsi
    push rdi
    mov r12,rdi
    inc dword [tx_count]
    cmp word [r12+12],0x0008
    jne .done
    cmp byte [r12+23],17
    je .udp
    cmp byte [r12+23],6
    jne .done
    call srv_tcp
    jmp .done
.udp:
    inc dword [udp_count]
    cmp word [r12+36],0x3500            ; to port 53
    jne .done
    cmp qword [dns_tmpl],0
    je .done
    call rxq_slot
    mov byte [rbx+23],17
    mov eax,[r12+30]
    mov [rbx+26],eax
    mov word [rbx+34],0x3500
    mov ax,[r12+34]
    mov [rbx+36],ax
    mov r13d,[dns_tmpl_len]
    lea eax,[r13d+8]
    rol ax,8
    mov [rbx+38],ax
    mov word [rbx+40],0
    lea rdi,[rbx+42]
    mov rsi,[dns_tmpl]
    mov ecx,r13d
    rep movsb
    mov ax,[r12+42]                     ; the query's id
    mov [rbx+42],ax
    lea ecx,[r13d+8]
    call rxq_push
.done:
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    mov eax,1
    ret

; srv_tcp: r12 = a frame the client sent. The server's half of the connection.
srv_tcp:
    movzx ebx,byte [r12+47]             ; flags
    mov r13d,[r12+38]
    bswap r13d                          ; the client's sequence number
    movzx r14d,word [r12+16]
    rol r14w,8
    sub r14d,20
    movzx eax,byte [r12+46]
    shr eax,4
    shl eax,2
    sub r14d,eax                        ; payload length
    lea r15,[r12+34+rax]                ; payload
    test bl,TCP_RST
    jz .not_rst
    inc dword [rst_count]
    ret
.not_rst:
    test bl,TCP_SYN
    jz .not_syn
    inc dword [syn_count]
    mov eax,[r12+30]
    mov [srv_ip],eax
    mov ax,[r12+36]
    mov [srv_port_be],ax
    mov ax,[r12+34]
    mov [cl_port_be],ax
    cmp dword [srv_mode],SRV_DEAF
    je .ret
    lea eax,[r13d+1]
    mov [srv_ack],eax
    mov edi,TCP_RST | TCP_ACK
    cmp dword [srv_mode],SRV_REFUSE
    je .ctl
    mov edi,TCP_SYN | TCP_ACK
    call .ctl
    inc dword [srv_seq]
    ret
.not_syn:
    test r14d,r14d
    jz .no_data
    mov eax,[req_len]                   ; keep the request
    lea edx,[eax+r14d]
    cmp edx,2048
    ja .ret
    mov [req_len],edx
    lea rdi,[req_cap]
    add rdi,rax
    mov rsi,r15
    mov ecx,r14d
    rep movsb
    lea eax,[r13d+r14d]
    mov [srv_ack],eax
    mov edi,TCP_ACK
    call .ctl
    cmp dword [srv_mode],SRV_SILENT
    je .ret
    mov r13,[srv_resp]
    mov r14d,[srv_resp_len]
.seg:
    test r14d,r14d
    jz .sent
    mov edx,[srv_seg]
    cmp edx,r14d
    cmova edx,r14d
    mov r15d,edx
    mov edi,TCP_PSH | TCP_ACK
    mov rsi,r13
    call srv_send
    add r13,r15
    sub r14d,r15d
    cmp dword [srv_mode],SRV_RST_MID
    jne .seg
    mov edi,TCP_RST | TCP_ACK
    jmp .ctl
.sent:
    cmp dword [srv_mode],SRV_NOFIN
    je .ret
    mov edi,TCP_FIN | TCP_ACK
    jmp .ctl
.no_data:
    test bl,TCP_FIN
    jz .ret
    inc dword [fin_count]
.ret:
    ret
.ctl:                                   ; edi = flags, no payload
    xor esi,esi
    xor edx,edx
    ; fall through

; srv_send(edi = flags, rsi = payload, edx = length): queue one segment
srv_send:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13,rsi
    mov r14d,edx
    call rxq_slot
    mov byte [rbx+23],6
    mov eax,[srv_ip]
    mov [rbx+26],eax
    mov ax,[srv_port_be]
    mov [rbx+34],ax
    mov ax,[cl_port_be]
    mov [rbx+36],ax
    mov eax,[srv_seq]
    bswap eax
    mov [rbx+38],eax
    mov eax,[srv_ack]
    bswap eax
    mov [rbx+42],eax
    mov byte [rbx+46],0x50
    mov [rbx+47],r12b
    mov word [rbx+48],0xffff
    mov dword [rbx+50],0
    lea rdi,[rbx+54]
    mov rsi,r13
    mov ecx,r14d
    rep movsb
    mov edi,[srv_ip]
    mov esi,[net_ip]
    mov dl,6
    lea rcx,[rbx+34]
    lea r8d,[r14d+20]
    call net_pseudo_cksum
    mov [rbx+50],ax
    lea ecx,[r14d+20]
    call rxq_push
    add [srv_seq],r14d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

net_tcp_rx:                             ; edi = source IP, rsi = segment, edx = length
    TCPC_HOOK
    ret

http_init_token:
net_init:
net_link_status:
net_tcp_dispatch_http:
net_tcp_init:
net_tcp_tick:
nl:
print_dec:
puts:
    xor eax,eax
    ret
k_eth_bcast:    db 0xff,0xff,0xff,0xff,0xff,0xff
k_net_dhcp_tag:
k_net_down:
k_net_stat_tag:
k_net_up:       db 0

section .data
%include "net/http_fetch_data.inc"
align 8
fail_msg:  db "test_http_fetch: check "
fail_num:  db "   0 failed",10
fail_msg_len equ $-fail_msg

; ---- URLs --------------------------------------------------------------
str u_bare,    "http://example.com"
str u_slash,   "http://example.com/"
str u_full,    "HTTP://Example.COM:8080/a/b?x=1#frag"
str u_query,   "http://h?x=1"
str u_ip,      "http://10.0.0.5:1/"
str u_maxport, "http://h:65535/"
str u_https,   "https://example.com/"
str u_HTTPS,   "HTTPS://example.com/"
str u_page,    "http://example.com/index.html?q=1"
str u_lan,     "http://192.168.68.20:8000"
str u_space,   "http://exa mple.com/"

str h_example, "example.com"
str h_Example, "Example.COM"
str h_h,       "h"
str h_ip,      "10.0.0.5"
p_none:
p_none_len equ 0
str p_slash,   "/"
str p_full,    "/a/b?x=1"
str p_query,   "?x=1"

str b_ftp,     "ftp://example.com/"
str b_noscheme,"example.com/index.html"
str b_nohost,  "http://"
str b_nohost2, "http:///index.html"
str b_port0,   "http://h:0/"
str b_port_hi, "http://h:65536/"
str b_port_al, "http://h:80a/"
str b_port_no, "http://h:/"
str b_port_6,  "http://h:000080/"
str b_user,    "http://user@h/"
str b_v6,      "http://[::1]/"
str b_pathsp,  "http://h/a b"
str b_crlf,    "http://h/",13,10,"X: y"
str b_tab,     "http://h/",9
str b_utf8,    "http://h/",0xc3,0xa9
str b_del,     "http://h/",0x7f
str b_short,   "http:/"
align 8
bad_urls:
    dq b_ftp,      b_ftp_len
    dq b_noscheme, b_noscheme_len
    dq b_nohost,   b_nohost_len
    dq b_nohost2,  b_nohost2_len
    dq b_port0,    b_port0_len
    dq b_port_hi,  b_port_hi_len
    dq b_port_al,  b_port_al_len
    dq b_port_no,  b_port_no_len
    dq b_port_6,   b_port_6_len
    dq b_user,     b_user_len
    dq b_v6,       b_v6_len
    dq u_space,    u_space_len
    dq b_pathsp,   b_pathsp_len
    dq b_crlf,     b_crlf_len
    dq b_tab,      b_tab_len
    dq b_utf8,     b_utf8_len
    dq b_del,      b_del_len
    dq b_short,    b_short_len
    dq u_bare,     0                    ; empty
    dq 0

str a_self,    "http://192.168.68.114:8080/"
str a_loop,    "http://127.0.0.1/"
str a_loop2,   "http://127.9.9.9:8080/"
str a_zero,    "http://0.0.0.0/"
str a_zero2,   "http://0.1.2.3/"
str a_multi,   "http://224.0.0.1/"
str a_bcast,   "http://255.255.255.255/"
str a_sbcast,  "http://192.168.68.255/"
align 8
bad_addrs:
    dq a_self,   a_self_len
    dq a_loop,   a_loop_len
    dq a_loop2,  a_loop2_len
    dq a_zero,   a_zero_len
    dq a_zero2,  a_zero2_len
    dq a_multi,  a_multi_len
    dq a_bcast,  a_bcast_len
    dq a_sbcast, a_sbcast_len
    dq 0

; ---- responses ---------------------------------------------------------
str x_hello,   "Hello, world!"
x_empty:
x_empty_len equ 0
str x_ctype,   "text/html; charset=UTF-8"
          db 0
str x_location,"https://example.com/"
          db 0
str x_nx,      "Host name not found"
          db 0

str r_plain,   "HTTP/1.1 200 OK",13,10,"Content-Type:  text/html; charset=UTF-8 ",13,10,"Content-Length: 13",13,10,13,10,"Hello, world!"
str r_chunked, "HTTP/1.1 200 OK",13,10,"Transfer-Encoding: chunked",13,10,13,10,"5",13,10,"Hello",13,10,"8;ext=1",13,10,", world!",13,10,"0",13,10,13,10
str r_close,   "HTTP/1.0 200 OK",13,10,"Server: x",13,10,13,10,"Hello, world!"
str r_case,    "HTTP/1.1 404 Not Found",13,10,"content-LENGTH:13",13,10,"X-Content-Length: 99",13,10,13,10,"Hello, world!"
str r_extra,   "HTTP/1.1 200 OK",13,10,"Content-Length: 13",13,10,13,10,"Hello, world!EXTRA"
str r_nobody,  "HTTP/1.1 204 No Content",13,10,"Content-Length: 13",13,10,13,10
str r_zero,    "HTTP/1.1 200 OK",13,10,"Content-Length: 0",13,10,13,10
str r_short,   "HTTP/1.1 200 OK",13,10,"Content-Length: 99",13,10,13,10,"Hello, world!"
str r_chunk_x, "HTTP/1.1 200 OK",13,10,"TRANSFER-ENCODING: gzip, Chunked",13,10,"Content-Length: 3",13,10,13,10,"D",13,10,"Hello, world!",13,10,"0",13,10,13,10
str r_chunk_bad,"HTTP/1.1 200 OK",13,10,"Transfer-Encoding: chunked",13,10,13,10,"5",13,10,"Hello",13,10,"zz",13,10,"junk"
str r_chunk_cut,"HTTP/1.1 200 OK",13,10,"Transfer-Encoding: chunked",13,10,13,10,"d",13,10,"Hello"
str r_redirect,"HTTP/1.1 301 Moved Permanently",13,10,"Location: https://example.com/",13,10,"Content-Length: 0",13,10,13,10
str r_early,   "HTTP/1.1 103 Early Hints",13,10,"Link: </a.css>; rel=preload",13,10,"Content-Type: text/ignored",13,10,"Location: http://ignored/",13,10,13,10,"HTTP/1.1 200 OK",13,10,"Content-Type: text/plain",13,10,"Content-Length: 13",13,10,13,10,"Hello, world!"
str r_upgrade, "HTTP/1.1 101 Switching Protocols",13,10,"Upgrade: websocket",13,10,13,10
str r_ssh,     "SSH-2.0-OpenSSH_9.6",13,10,13,10
str r_badver,  "HTTP/2.0 200 OK",13,10,13,10
str r_badcode, "HTTP/1.1 2x0 OK",13,10,13,10
str r_code4,   "HTTP/1.1 2000 OK",13,10,13,10
str r_code0,   "HTTP/1.1 099 OK",13,10,13,10
str r_cut_hdr, "HTTP/1.1 200 OK",13,10,"Content-Le"
str r_nasty,   "HTTP/1.1 200 OK",13,10,"Content-Type: text/plain",13,10,13,10,'a"b\',10,0xff,0xc3,0xa9,1,"z"
str x_hello5,  "Hello"

; response, length, phase, status, truncated, body, body length
%macro case 6
    dq %1
    dd %1_len, %2, %3, %4
    dq %5
    dd %6, 0
%endmacro
align 8
cases:
    case r_plain,     HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_chunked,   HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_close,     HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_case,      HF_P_DONE, 404, 0, x_hello,  x_hello_len
    case r_extra,     HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_nobody,    HF_P_DONE, 204, 0, x_empty,  0
    case r_zero,      HF_P_DONE, 200, 0, x_empty,  0
    case r_short,     HF_P_DONE, 200, 1, x_hello,  x_hello_len
    case r_chunk_x,   HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_chunk_bad, HF_P_DONE, 200, 1, x_hello5, x_hello5_len
    case r_chunk_cut, HF_P_DONE, 200, 1, x_hello5, x_hello5_len
    case r_redirect,  HF_P_DONE, 301, 0, x_empty,  0
    case r_early,     HF_P_DONE, 200, 0, x_hello,  x_hello_len
    case r_upgrade,   HF_P_FAIL, 0,   0, x_empty,  0
    case r_ssh,       HF_P_FAIL, 0,   0, x_empty,  0
    case r_badver,    HF_P_FAIL, 0,   0, x_empty,  0
    case r_badcode,   HF_P_FAIL, 0,   0, x_empty,  0
    case r_code4,     HF_P_FAIL, 0,   0, x_empty,  0
    case r_code0,     HF_P_FAIL, 0,   0, x_empty,  0
    case r_cut_hdr,   HF_P_FAIL, 0,   0, x_empty,  0
    dq 0

str big_hdr,   "HTTP/1.1 200 OK",13,10,"Content-Length: 20000",13,10,13,10
str close_hdr, "HTTP/1.0 200 OK",13,10,13,10

str x_req_page,"GET /index.html?q=1 HTTP/1.1",13,10,"Host: example.com",13,10,"User-Agent: llm.asm",13,10,"Accept: */*",13,10,"Connection: close",13,10,13,10
str x_req_lan, "GET / HTTP/1.1",13,10,"Host: 192.168.68.20:8000",13,10,"User-Agent: llm.asm",13,10,"Accept: */*",13,10,"Connection: close",13,10,13,10

; ---- what http_get returns ---------------------------------------------
str j_plain,   '{"ok":true,"status":200,"content_type":"text/html; charset=UTF-8","body":"Hello, world!","bytes":13,"truncated":false}'
str j_redirect,'{"ok":true,"status":301,"content_type":"","location":"https://example.com/","body":"","bytes":0,"truncated":false}'
str j_nasty,   '{"ok":true,"status":200,"content_type":"text/plain","body":"a\"b\\\n?',0xc3,0xa9,'\u0001z","bytes":10,"truncated":false}'
; the same with room for 10 bytes of body text: the first six characters take
; 9, and the 2-byte e-acute after them does not fit
str j_pre,     '{"ok":true,"status":200,"content_type":"text/plain","body":"'
str j_nasty_cut,'{"ok":true,"status":200,"content_type":"text/plain","body":"a\"b\\\n?","bytes":6,"truncated":true}'
j_nasty_cut_room equ j_pre_len+10+HF_JSON_TAIL+4   ; + the room kept for the tail + r14's margin
str j_nx,      '{"ok":false,"error":"Host name not found"}'

; ---- UTF-8 -------------------------------------------------------------
; good 2-, 3- and 4-byte characters stay; a lone continuation byte, a lead
; byte with no continuation, an overlong lead (C0), a lead past U+10FFFF (F5),
; and a 3-byte character cut off at the end each become '?', byte for byte
str t_utf8,    "a",0xc3,0xa9,0xe2,0x82,0xac,0xf0,0x9f,0x98,0x80,"b",0x80,"c",0xc3,"d",0xc0,0xaf,0xf5,0x80,0x80,0x80,"e",0xe2,0x82
x_utf8:   db   "a",0xc3,0xa9,0xe2,0x82,0xac,0xf0,0x9f,0x98,0x80,"b","?","c","?","d","?","?","?","?","?","?","e","?","?"

; ---- JSON size ---------------------------------------------------------
str t_fit,     "ab",10,'"',1,0xc3,0xa9
; room -> the longest prefix that fits: costs 1 1 2 2 6 (2 for the pair)
fit_room: db 0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15
fit_want: db 0, 1, 2, 2, 3, 3, 4, 4,  5,  5,  7,  7
fit_cases equ $-fit_want

; ---- DNS replies (the id comes from the query) ------------------------
%define QUESTION db 7,"example",3,"com",0, 0,1, 0,1
d_a:
    db 0,0, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
d_a_len equ $-d_a
d_nx:
    db 0,0, 0x81,0x83, 0,1, 0,0, 0,0, 0,0
    QUESTION
d_nx_len equ $-d_nx
d_loop:
    db 0,0, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 127,0,0,1
d_loop_len equ $-d_loop
d_zero2:
    db 0,0, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 0,1,2,3
d_zero2_len equ $-d_zero2
d_sbcast:
    db 0,0, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 192,168,68,255
d_sbcast_len equ $-d_sbcast

section .bss
alignb 8
%include "net/net_state.inc"
guard:        resq 1
fmt_out:      resq 1
big_body:     resq 1
srv_resp:     resq 1
dns_tmpl:     resq 1
srv_resp_len: resd 1
srv_seg:      resd 1
srv_mode:     resd 1
srv_seq:      resd 1
srv_ack:      resd 1
srv_ip:       resd 1
dns_tmpl_len: resd 1
tx_count:     resd 1
udp_count:    resd 1
syn_count:    resd 1
fin_count:    resd 1
rst_count:    resd 1
req_len:      resd 1
rxq_head:     resd 1
rxq_tail:     resd 1
big_len:      resd 1
big_hdr_n:    resd 1
srv_port_be:  resw 1
cl_port_be:   resw 1
timer_port:   resw 1
alignb 8
rxq_len:      resd RXQ_N
req_cap:      resb 2048
long_url:     resb HF_URL_MAX+16
big:          resb 24000
rxq_buf:      resb RXQ_N * RXQ_SLOT
