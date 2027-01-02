; Host test of net/dns.inc: the query builder, the reply parser, the IPv4
; literal parser, the resolver on the real ARP / IPv4 / UDP code with a stub
; NIC, and the DHCP DNS-server option. Parser inputs end at a PROT_NONE page,
; so a read past the message faults. Exits 0 on success. On a failure it
; exits 1 and names the check on stderr: check N is the Nth `require` from
; the top of this file.
bits 64
default rel
global _start

%define NET_DNS 1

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

%assign CHECKS 0
%macro require 1
%assign CHECKS CHECKS+1
    %1 %%ok
    mov eax,CHECKS
    jmp failed
%%ok:
%endmacro

; parse_is buf, len, code: the reply, ending at the guard page, parses to code
%macro parse_is 3
    lea rsi,[%1]
    mov edx,%2
    call abut
    mov rdi,rax
    mov esi,%2
    mov edx,0x1234
    lea rcx,[x_query+12]
    call dns_parse_reply
    cmp eax,%3
    require je
%endmacro

; resolve name, len -> eax = DNS_* code, edx = address
%macro resolve 2
    mov dword [tx_count],0
    lea rdi,[%1]
    mov esi,%2
    call dns_resolve
%endmacro

; reply_with template, len: the stub NIC answers the next query with it
%macro reply_with 2
    lea rax,[%1]
    mov [rx_tmpl],rax
    mov dword [rx_tmpl_len],%2
    mov dword [rx_armed],1
    mov dword [rx_id_xor],0
    mov dword [rx_src_xor],0
    mov dword [rx_port_xor],0
    mov dword [rx_cksum_mode],0
%endmacro

%define OUR_IP   0x7244a8c0             ; 192.168.68.114 (NBO)
%define DNS_IP   0x3544a8c0             ; 192.168.68.53
%define GW_IP    0x0144a8c0             ; 192.168.68.1
%define ANS_IP   0x22d8b85d             ; 93.184.216.34
%define CNAME_IP 0x04030201             ; 1.2.3.4

_start:
    cld
    ; two pages, the second unreadable
    mov eax,9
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

    ; ---- net_parse_ipv4 ------------------------------------------------
    lea rsi,[s_ip_ok]
    mov edx,s_ip_ok_len
    call abut
    mov rdi,rax
    mov esi,s_ip_ok_len
    call net_parse_ipv4
    cmp eax,1
    require je
    cmp edx,0x0a01a8c0                  ; 192.168.1.10
    require je
    lea rbx,[bad_ips]
.bad_ip:
    mov rsi,[rbx]
    test rsi,rsi
    jz .bad_ip_done
    mov edx,[rbx+8]
    call abut
    mov rdi,rax
    mov esi,[rbx+8]
    call net_parse_ipv4
    test eax,eax
    require jz
    add rbx,16
    jmp .bad_ip
.bad_ip_done:

    ; ---- dns_build_query -----------------------------------------------
    lea rsi,[n_example]
    mov edx,n_example_len
    call abut
    mov rdi,rax
    mov esi,n_example_len
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    cmp eax,x_query_len
    require je
    lea rsi,[q_out]
    lea rdi,[x_query]
    mov ecx,x_query_len
    repe cmpsb
    require je
    ; a trailing dot is the same name
    lea rdi,[n_example_dot]
    mov esi,n_example_dot_len
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    cmp eax,x_query_len
    require je
    lea rsi,[q_out]
    lea rdi,[x_query]
    mov ecx,x_query_len
    repe cmpsb
    require je

    lea rbx,[bad_names]
.bad_name:
    mov rsi,[rbx]
    test rsi,rsi
    jz .bad_name_done
    mov edx,[rbx+8]
    call abut
    mov rdi,rax
    mov esi,[rbx+8]
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    test eax,eax
    require jz
    add rbx,16
    jmp .bad_name
.bad_name_done:

    ; 253 bytes in labels of 63, 63, 63 and 61: the longest name there is
    lea rdi,[long_name]
    mov al,'a'
    mov ecx,256
    rep stosb
    mov byte [long_name+63],'.'
    mov byte [long_name+127],'.'
    mov byte [long_name+191],'.'
    lea rdi,[q_out]
    mov al,0xee
    mov ecx,512
    rep stosb
    lea rdi,[long_name]
    mov esi,253
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    cmp eax,12+255+4
    require je
    cmp byte [q_out+12+255+4],0xee      ; nothing written past the message
    require je
    lea rdi,[long_name]
    mov esi,254                         ; one byte too long
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    test eax,eax
    require jz
    mov byte [long_name+63],'a'         ; first label is now 127 bytes
    lea rdi,[long_name]
    mov esi,200
    lea rdx,[q_out]
    mov ecx,0x1234
    call dns_build_query
    test eax,eax
    require jz

    ; ---- dns_parse_reply -----------------------------------------------
    parse_is r_a, r_a_len, DNS_OK
    cmp edx,ANS_IP
    require je
    parse_is r_cname, r_cname_len, DNS_OK
    cmp edx,CNAME_IP
    require je
    parse_is r_aaaa, r_aaaa_len, DNS_E_NOADDR
    parse_is r_nx, r_nx_len, DNS_E_NXDOMAIN
    parse_is r_servfail, r_servfail_len, DNS_E_SERVER
    parse_is r_query, r_query_len, DNS_E_BAD       ; a query, not a reply
    parse_is r_badlabel, r_badlabel_len, DNS_E_BAD
    parse_is r_rdlen, r_rdlen_len, DNS_E_BAD       ; RDLENGTH runs past the end
    parse_is r_two_q, r_two_q_len, DNS_E_BAD       ; two questions
    ; question matching & answer owner / CNAME chain validation
    parse_is r_wrong_qname, r_wrong_qname_len, DNS_E_BAD
    parse_is r_wrong_qname_nx, r_wrong_qname_nx_len, DNS_E_BAD
    parse_is r_wrong_qtype, r_wrong_qtype_len, DNS_E_BAD
    parse_is r_wrong_qclass, r_wrong_qclass_len, DNS_E_BAD
    parse_is r_case_a, r_case_a_len, DNS_OK
    cmp edx,ANS_IP
    require je
    parse_is r_unrelated_a, r_unrelated_a_len, DNS_E_NOADDR
    parse_is r_unrelated_cname, r_unrelated_cname_len, DNS_E_NOADDR
    parse_is r_cname_ooo, r_cname_ooo_len, DNS_OK
    cmp edx,CNAME_IP
    require je
    parse_is r_ptr_loop, r_ptr_loop_len, DNS_E_BAD
    parse_is r_cname_bad_rd, r_cname_bad_rd_len, DNS_E_BAD
    ; another transaction's reply
    lea rsi,[r_a]
    mov edx,r_a_len
    call abut
    mov rdi,rax
    mov esi,r_a_len
    mov edx,0x1235
    lea rcx,[x_query+12]
    call dns_parse_reply
    cmp eax,DNS_E_BAD
    require je
    ; every proper prefix of a good reply is refused, without reading past it
    xor ebp,ebp
.prefix_a:
    lea rsi,[r_a]
    mov edx,ebp
    call abut
    mov rdi,rax
    mov esi,ebp
    mov edx,0x1234
    lea rcx,[x_query+12]
    call dns_parse_reply
    cmp eax,DNS_OK
    require jne
    inc ebp
    cmp ebp,r_a_len
    jb .prefix_a
    xor ebp,ebp
.prefix_c:
    lea rsi,[r_cname]
    mov edx,ebp
    call abut
    mov rdi,rax
    mov esi,ebp
    mov edx,0x1234
    lea rcx,[x_query+12]
    call dns_parse_reply
    cmp eax,DNS_OK
    require jne
    inc ebp
    cmp ebp,r_cname_len
    jb .prefix_c

    ; ---- dns_resolve ---------------------------------------------------
    mov dword [net_mac+0],0x33221100
    mov word [net_mac+4],0x5544
    mov dword [net_ip],OUR_IP
    mov dword [net_mask],0x00ffffff
    mov dword [net_gw],GW_IP
    mov dword [net_dns],DNS_IP
    mov dword [net_arp_table+0],DNS_IP
    mov dword [net_arp_table+4],0xccbbaa02
    mov word [net_arp_table+8],0xeedd
    mov word [net_arp_table+10],1
    mov dword [net_arp_table+ARP_ENTRY_SIZE+0],GW_IP
    mov dword [net_arp_table+ARP_ENTRY_SIZE+4],0xccbbaa02
    mov word [net_arp_table+ARP_ENTRY_SIZE+8],0x01dd
    mov word [net_arp_table+ARP_ENTRY_SIZE+10],1
    mov qword [net_tsc_per_ms],1        ; every timeout is over at once

    ; the link is down: no query
    mov byte [net_up],0
    resolve n_example, n_example_len
    cmp eax,DNS_E_DOWN
    require je
    cmp dword [tx_count],0
    require je
    mov byte [net_up],1

    ; an address needs no query
    resolve s_ip_ok, s_ip_ok_len
    cmp eax,DNS_OK
    require je
    cmp edx,0x0a01a8c0
    require je
    cmp dword [tx_count],0
    require je

    ; not a host name: no query
    resolve n_space, n_space_len
    cmp eax,DNS_E_NAME
    require je
    cmp dword [tx_count],0
    require je

    ; one query to the DHCP server's resolver, answered
    reply_with r_a, r_a_len
    resolve n_example, n_example_len
    cmp eax,DNS_OK
    require je
    cmp edx,ANS_IP
    require je
    cmp dword [tx_count],1
    require je
    cmp dword [tx_cap+30],DNS_IP        ; IPv4 destination
    require je
    cmp byte [tx_cap+23],17             ; UDP
    require je
    cmp word [tx_cap+36],0x3500         ; destination port 53
    require je
    movzx eax,word [tx_cap+34]
    rol ax,8
    cmp eax,49152                       ; an ephemeral source port
    require jae
    cmp dword [tx_len],14+20+8+x_query_len
    require je
    lea rsi,[tx_cap+44]                 ; the question, after the id
    lea rdi,[x_query+2]
    mov ecx,x_query_len-2
    repe cmpsb
    require je

    ; a CNAME chain ending in an address
    reply_with r_cname, r_cname_len
    resolve n_example, n_example_len
    cmp eax,DNS_OK
    require je
    cmp edx,CNAME_IP
    require je

    ; the server's verdict comes back as it is, without a retry
    reply_with r_nx, r_nx_len
    resolve n_example, n_example_len
    cmp eax,DNS_E_NXDOMAIN
    require je
    cmp dword [tx_count],1
    require je

    ; silence: DNS_TRIES queries, then a timeout
    mov dword [rx_armed],0
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je
    cmp dword [tx_count],DNS_TRIES
    require je

    ; replies that are not ours are ignored: wrong id, wrong sender, wrong port,
    ; wrong question, and corrupted nonzero UDP checksum
    reply_with r_a, r_a_len
    mov dword [rx_id_xor],0x0100
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je
    reply_with r_a, r_a_len
    mov dword [rx_src_xor],0x01000000   ; 192.168.68.52
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je
    reply_with r_a, r_a_len
    mov dword [rx_port_xor],0x0100
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je
    reply_with r_wrong_qname, r_wrong_qname_len
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je
    ; valid nonzero UDP checksum is accepted; corrupted nonzero checksum is dropped
    reply_with r_a, r_a_len
    mov dword [rx_cksum_mode],1
    resolve n_example, n_example_len
    cmp eax,DNS_OK
    require je
    cmp edx,ANS_IP
    require je
    reply_with r_a, r_a_len
    mov dword [rx_cksum_mode],2
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je

    ; a reply that turns up when nothing is waiting changes nothing
    reply_with r_a, r_a_len
    call net_poll_rx_only
    cmp dword [rx_armed],0              ; it was delivered
    require je
    cmp byte [dns_state],DNS_IDLE
    require je
    mov dword [rx_armed],0
    resolve n_example, n_example_len
    cmp eax,DNS_E_TIMEOUT
    require je

    ; no DNS server from DHCP: ask the gateway
    mov dword [net_dns],0
    reply_with r_a, r_a_len
    resolve n_example, n_example_len
    cmp eax,DNS_OK
    require je
    cmp dword [tx_cap+30],GW_IP
    require je
    ; neither: no query
    mov dword [net_gw],0
    resolve n_example, n_example_len
    cmp eax,DNS_E_NOSERVER
    require je
    cmp dword [tx_count],0
    require je

    ; ---- DHCP option 6 -------------------------------------------------
    ; Server A's OFFER is selected, then an ignored OFFER from server B carries
    ; a different DNS server, then server A's ACK omits option 6: A's DNS wins.
    mov dword [dhcp_xid],0x44332211
    mov dword [dhcp_offered_dns],0
    mov dword [net_dns],0
    mov byte [dhcp_state],DHCP_STATE_DISCOVER
    mov eax,[net_mac+0]
    mov [dhcp_offer_a+28],eax
    mov [dhcp_offer_b+28],eax
    mov [dhcp_ack_nodns+28],eax
    mov [dhcp_ack+28],eax
    mov ax,[net_mac+4]
    mov [dhcp_offer_a+32],ax
    mov [dhcp_offer_b+32],ax
    mov [dhcp_ack_nodns+32],ax
    mov [dhcp_ack+32],ax
    mov edi,GW_IP
    lea rsi,[dhcp_offer_a]
    mov edx,dhcp_offer_a_len
    call net_dhcp_rx
    cmp byte [dhcp_state],DHCP_STATE_REQUEST
    require je
    cmp dword [dhcp_offered_dns],0x08080808
    require je
    ; ignored second OFFER from another server must not clobber dhcp_offered_dns
    mov edi,DNS_IP
    lea rsi,[dhcp_offer_b]
    mov edx,dhcp_offer_b_len
    call net_dhcp_rx
    cmp byte [dhcp_state],DHCP_STATE_REQUEST
    require je
    cmp dword [dhcp_offered_dns],0x08080808
    require je
    ; ACK without option 6 commits the accepted OFFER's DNS server
    mov edi,GW_IP
    lea rsi,[dhcp_ack_nodns]
    mov edx,dhcp_ack_nodns_len
    call net_dhcp_rx
    cmp byte [dhcp_state],DHCP_STATE_BOUND
    require je
    cmp dword [net_dns],0x08080808
    require je

    ; ACK with option 6 overrides an offered DNS server with the first ACK server
    mov dword [dhcp_xid],0x44332211
    mov dword [dhcp_offered_dns],0x09090909
    mov dword [net_dns],0
    mov byte [dhcp_state],DHCP_STATE_REQUEST
    mov edi,GW_IP
    lea rsi,[dhcp_ack]
    mov edx,dhcp_ack_len
    call net_dhcp_rx
    cmp byte [dhcp_state],DHCP_STATE_BOUND
    require je
    cmp dword [net_ip],0x6444a8c0       ; 192.168.68.100
    require je
    cmp dword [net_gw],GW_IP
    require je
    cmp dword [net_dns],0x08080808      ; the first of the two servers
    require je

    xor edi,edi
    mov eax,60
    syscall

; failed(eax = check number): "test_dns: check N failed" on stderr, exit 1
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

; abut(rsi = bytes, edx = length) -> rax = a copy that ends at the guard page
abut:
    mov rax,[guard]
    add rax,4096
    mov ecx,edx
    sub rax,rcx
    mov rdi,rax
    rep movsb
    ret

; ---- stub NIC --------------------------------------------------------------
net_tx_send:                            ; rdi = frame, esi = length
    push rcx
    push rsi
    push rdi
    mov [tx_len],esi
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[tx_cap]
    rep movsb
    inc dword [tx_count]
    pop rdi
    pop rsi
    pop rcx
    mov eax,1
    ret

; net_rx_poll(rdi = buffer, esi = capacity) -> eax = frame length / 0. When
; armed, and a query has gone out, answers it once with the template.
net_rx_poll:
    cmp dword [rx_armed],0
    je .none
    cmp dword [tx_count],0
    je .none
    mov dword [rx_armed],0
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,[rx_tmpl_len]
    mov eax,[tx_cap+6]                  ; Ethernet: back to the sender
    mov [rbx+0],eax
    mov ax,[tx_cap+10]
    mov [rbx+4],ax
    mov eax,[tx_cap+0]
    mov [rbx+6],eax
    mov ax,[tx_cap+4]
    mov [rbx+10],ax
    mov word [rbx+12],0x0008
    mov word [rbx+14],0x0045            ; IPv4, 20-byte header
    lea eax,[r12d+28]
    rol ax,8
    mov [rbx+16],ax
    mov dword [rbx+18],0x00400000       ; id 0, DF
    mov byte [rbx+22],64
    mov byte [rbx+23],17
    mov word [rbx+24],0
    mov eax,[tx_cap+30]
    xor eax,[rx_src_xor]
    mov [rbx+26],eax
    mov eax,[tx_cap+26]
    mov [rbx+30],eax
    lea rdi,[rbx+14]
    mov esi,20
    call net_cksum
    mov [rbx+24],ax
    mov word [rbx+34],0x3500            ; UDP: from port 53
    mov ax,[tx_cap+34]
    xor ax,[rx_port_xor]
    mov [rbx+36],ax
    lea eax,[r12d+8]
    rol ax,8
    mov [rbx+38],ax
    mov word [rbx+40],0
    lea rdi,[rbx+42]
    mov rsi,[rx_tmpl]
    mov ecx,r12d
    rep movsb
    mov ax,[tx_cap+42]                  ; the query's id
    xor ax,[rx_id_xor]
    mov [rbx+42],ax
    cmp dword [rx_cksum_mode],0
    je .rx_ck_done
    mov edi,[rbx+26]
    mov esi,[rbx+30]
    mov dl,IP_PROTO_UDP
    lea rcx,[rbx+34]
    lea r8d,[r12d+8]
    call net_pseudo_cksum
    test ax,ax
    jnz .rx_ck_nz
    mov ax,0xffff
.rx_ck_nz:
    cmp dword [rx_cksum_mode],2
    jne .rx_ck_store
    xor ax,0x0001                       ; corrupt checksum (guaranteed nonzero if != 1; handle 1 -> 2)
    test ax,ax
    jnz .rx_ck_store
    mov ax,0x0002
.rx_ck_store:
    mov [rbx+40],ax
.rx_ck_done:
    lea eax,[r12d+42]
    pop r12
    pop rbx
    ret
.none:
    xor eax,eax
    ret

net_tcp_rx:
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
align 8
%macro str 2+
%1: db %2
%1_len equ $-%1
%endmacro

fail_msg:  db "test_dns: check "
fail_num:  db "   0 failed",10
fail_msg_len equ $-fail_msg

str s_ip_ok,       "192.168.1.10"
str s_ip_256,      "256.1.1.1"
str s_ip_three,    "1.2.3"
str s_ip_five,     "1.2.3.4.5"
str s_ip_dot,      "1.2.3."
str s_ip_gap,      "1..2.3"
str s_ip_long,     "1.2.3.0004"
str s_ip_alpha,    "1.2.3.a"
str s_ip_sp,       "1.2.3.4 "

str n_example,     "example.com"
str n_example_dot, "example.com."
str n_space,       "exa mple.com"
str n_gap,         "a..b"
str n_lead,        ".example.com"
str n_slash,       "example.com/x"
str n_colon,       "example.com:80"
str n_dot,         "."
str n_nul,         "exam",0,"ple.com"

align 8
bad_ips:
    dq s_ip_256,   s_ip_256_len
    dq s_ip_three, s_ip_three_len
    dq s_ip_five,  s_ip_five_len
    dq s_ip_dot,   s_ip_dot_len
    dq s_ip_gap,   s_ip_gap_len
    dq s_ip_long,  s_ip_long_len
    dq s_ip_alpha, s_ip_alpha_len
    dq s_ip_sp,    s_ip_sp_len
    dq n_example,  n_example_len
    dq s_ip_ok,    0                    ; empty
    dq 0
bad_names:
    dq n_space, n_space_len
    dq n_gap,   n_gap_len
    dq n_lead,  n_lead_len
    dq n_slash, n_slash_len
    dq n_colon, n_colon_len
    dq n_dot,   n_dot_len
    dq n_nul,   n_nul_len
    dq n_example, 0                     ; empty
    dq 0

%define QUESTION db 7,"example",3,"com",0, 0,1, 0,1

x_query:
    db 0x12,0x34, 0x01,0x00, 0,1, 0,0, 0,0, 0,0    ; RD, one question
    QUESTION
x_query_len equ $-x_query

r_a:
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_a_len equ $-r_a

r_cname:                                ; example.com CNAME www.cdn.example.com, then its A
    db 0x12,0x34, 0x81,0x80, 0,1, 0,2, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,5, 0,1, 0,0,1,0x2c, 0,10, 3,"www",3,"cdn",0xc0,0x0c
    db 0xc0,0x29, 0,1, 0,1, 0,0,1,0x2c, 0,4, 1,2,3,4
r_cname_len equ $-r_cname

r_aaaa:
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,28, 0,1, 0,0,1,0x2c, 0,16
    times 16 db 0x20
r_aaaa_len equ $-r_aaaa

r_nx:
    db 0x12,0x34, 0x81,0x83, 0,1, 0,0, 0,0, 0,0
    QUESTION
r_nx_len equ $-r_nx

r_servfail:
    db 0x12,0x34, 0x81,0x82, 0,1, 0,0, 0,0, 0,0
    QUESTION
r_servfail_len equ $-r_servfail

r_query:
    db 0x12,0x34, 0x01,0x00, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_query_len equ $-r_query

r_badlabel:                             ; an answer name with a reserved label type
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0x80,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_badlabel_len equ $-r_badlabel

r_rdlen:
    db 0x12,0x34, 0x81,0x80, 0,1, 0,2, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,16, 0,1, 0,0,1,0x2c, 0xff,0xff, 1,2,3,4
r_rdlen_len equ $-r_rdlen

r_two_q:
    db 0x12,0x34, 0x81,0x80, 0,2, 0,1, 0,0, 0,0
    QUESTION
    QUESTION
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_two_q_len equ $-r_two_q

r_wrong_qname:                          ; answer for other.com instead of example.com
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    db 5,"other",3,"com",0, 0,1, 0,1
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 6,6,6,6
r_wrong_qname_len equ $-r_wrong_qname

r_wrong_qname_nx:                       ; NXDOMAIN for other.com must not satisfy example.com
    db 0x12,0x34, 0x81,0x83, 0,1, 0,0, 0,0, 0,0
    db 5,"other",3,"com",0, 0,1, 0,1
r_wrong_qname_nx_len equ $-r_wrong_qname_nx

r_wrong_qtype:                          ; QTYPE=AAAA instead of A
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    db 7,"example",3,"com",0, 0,28, 0,1
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_wrong_qtype_len equ $-r_wrong_qtype

r_wrong_qclass:                         ; QCLASS=CH (3) instead of IN (1)
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    db 7,"example",3,"com",0, 0,1, 0,3
    db 0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_wrong_qclass_len equ $-r_wrong_qclass

r_case_a:                               ; mixed-case QNAME and owner name
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    db 7,"ExAmPlE",3,"CoM",0, 0,1, 0,1
    db 7,"EXAMPLE",3,"COM",0, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_case_a_len equ $-r_case_a

r_unrelated_a:                          ; question is example.com, A belongs to other.com
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 5,"other",3,"com",0, 0,1, 0,1, 0,0,1,0x2c, 0,4, 6,6,6,6
r_unrelated_a_len equ $-r_unrelated_a

r_unrelated_cname:                      ; unrelated CNAME + A must not satisfy example.com
    db 0x12,0x34, 0x81,0x80, 0,1, 0,2, 0,0, 0,0
    QUESTION
    db 5,"other",3,"com",0, 0,5, 0,1, 0,0,1,0x2c, 0,9, 3,"tgt",3,"com",0
    db 3,"tgt",3,"com",0, 0,1, 0,1, 0,0,1,0x2c, 0,4, 6,6,6,6
r_unrelated_cname_len equ $-r_unrelated_cname

r_cname_ooo:                            ; A appears before the CNAME that points to it
    db 0x12,0x34, 0x81,0x80, 0,1, 0,2, 0,0, 0,0
    QUESTION
    db 3,"www",3,"cdn",0xc0,0x0c, 0,1, 0,1, 0,0,1,0x2c, 0,4, 1,2,3,4
    db 0xc0,0x0c, 0,5, 0,1, 0,0,1,0x2c, 0,2, 0xc0,0x1d
r_cname_ooo_len equ $-r_cname_ooo

r_ptr_loop:                             ; answer owner compression pointer points to itself (offset 0x1d)
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x1d, 0,1, 0,1, 0,0,1,0x2c, 0,4, 93,184,216,34
r_ptr_loop_len equ $-r_ptr_loop

r_cname_bad_rd:                         ; CNAME RDATA has trailing garbage past the name
    db 0x12,0x34, 0x81,0x80, 0,1, 0,1, 0,0, 0,0
    QUESTION
    db 0xc0,0x0c, 0,5, 0,1, 0,0,1,0x2c, 0,4, 0xc0,0x0c, 0xaa,0xbb
r_cname_bad_rd_len equ $-r_cname_bad_rd

dhcp_offer_a:
    db 2,1,6,0
    dd 0x44332211                       ; xid
    times 8 db 0
    db 192,168,68,100                   ; yiaddr
    times 216 db 0
    dd DHCP_MAGIC_LE
    db 53,1,2                           ; DHCPOFFER
    db 54,4, 192,168,68,1
    db 1,4, 255,255,255,0
    db 3,4, 192,168,68,1
    db 6,4, 8,8,8,8
    db 255
dhcp_offer_a_len equ $-dhcp_offer_a

dhcp_offer_b:
    db 2,1,6,0
    dd 0x44332211                       ; xid
    times 8 db 0
    db 192,168,68,101                   ; yiaddr
    times 216 db 0
    dd DHCP_MAGIC_LE
    db 53,1,2                           ; DHCPOFFER (ignored in REQUEST state)
    db 54,4, 192,168,68,53
    db 6,4, 9,9,9,9
    db 255
dhcp_offer_b_len equ $-dhcp_offer_b

dhcp_ack_nodns:
    db 2,1,6,0
    dd 0x44332211                       ; xid
    times 8 db 0
    db 192,168,68,100                   ; yiaddr
    times 216 db 0
    dd DHCP_MAGIC_LE
    db 53,1,5                           ; DHCPACK without option 6
    db 1,4, 255,255,255,0
    db 3,4, 192,168,68,1
    db 255
dhcp_ack_nodns_len equ $-dhcp_ack_nodns

dhcp_ack:
    db 2,1,6,0
    dd 0x44332211                       ; xid
    times 8 db 0
    db 192,168,68,100                   ; yiaddr
    times 216 db 0                      ; siaddr, giaddr, chaddr (set by the test), sname, file
    dd DHCP_MAGIC_LE
    db 53,1,5
    db 1,4, 255,255,255,0
    db 3,4, 192,168,68,1
    db 6,8, 8,8,8,8, 1,1,1,1
    db 255
dhcp_ack_len equ $-dhcp_ack

section .bss
alignb 8
%include "net/net_state.inc"
guard:       resq 1
rx_tmpl:     resq 1
rx_tmpl_len: resd 1
rx_armed:    resd 1
rx_id_xor:   resd 1
rx_src_xor:  resd 1
rx_port_xor: resd 1
rx_cksum_mode: resd 1
tx_count:    resd 1
tx_len:      resd 1
timer_port:  resw 1
alignb 8
q_out:       resb 1024
long_name:   resb 256
tx_cap:      resb 2048
