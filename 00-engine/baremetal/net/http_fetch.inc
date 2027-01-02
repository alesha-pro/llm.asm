; ============================================================================
; net/http_fetch.inc - GET one plain-HTTP URL into a fixed buffer.
;
; For the agent's http_get tool: the start of a page, not a download. Needs
; NET_HTTP_FETCH, NET_DNS and NET_TCP_CLIENT defined, net/dns.inc and
; net/tcp_client.inc, and net/http_fetch_data.inc in the data section.
;
; hf_fetch(rdi = URL, esi = length) -> eax = HF_* code. On HF_OK: [hf_status],
;     the first [hf_body_len] bytes of the body in hf_body (at most
;     HF_BODY_CAP; [hf_truncated] says there was more, or that the body ended
;     early), and the Content-Type and Location headers in hf_ctype and
;     hf_location (empty when absent). Blocks: DNS, connect, then at most
;     HF_TIMEOUT_MS for the response. Redirects are reported, not followed.
;     Never connects to this machine, loopback, 0.0.0.0 or multicast.
; hf_parse_url(rdi = URL, esi = length) -> eax = HF_OK / HF_E_URL /
;     HF_E_HTTPS, and [hf_host], [hf_port], [hf_path] (pointers into the URL).
; hf_reset(), hf_consume(rdi = data, esi = length) -> eax = 1 more / 0 done
;     or failed, hf_eof(): the response parser. See [hf_phase], [hf_err].
; hf_utf8_clean(rdi = buffer, esi = length): every byte that is not part of
;     a well-formed UTF-8 character becomes '?'.
; hf_json_fit(rsi = text, edx = length, ecx = room) -> eax = the longest
;     prefix json_escape_append writes in at most room bytes, whole
;     characters only.
; hf_err_text(eax = HF_E_* code) -> rsi = a sentence for the model.
; hf_format(rdi = out, r14 = the end of out, eax = hf_fetch's result)
;     -> rdi = after the JSON object the tool returns: the status, headers
;     and body, or the error. Needs net/http_buf.inc. The body is cleaned
;     with hf_utf8_clean and cut to what fits, HF_JSON_TAIL bytes being kept
;     for the fields after it.
; ============================================================================

%define HF_OK          0
%define HF_E_URL       1                ; not http://host[:port][/path]
%define HF_E_HTTPS     2                ; there is no TLS
%define HF_E_DNS       3                ; [hf_dns_err] has the DNS_* code
%define HF_E_ADDR      4                ; an address that is never fetched
%define HF_E_CONNECT   5
%define HF_E_SEND      6
%define HF_E_TIMEOUT   7
%define HF_E_RESET     8
%define HF_E_HEADER    9                ; the reply is not HTTP/1.x
%define HF_E_DOWN      10
%define HF_E_LAST      10

%ifndef HF_URL_MAX
%define HF_URL_MAX     1024             ; the request must fit one segment (hf_req)
%endif
%ifndef HF_HDR_CAP
%define HF_HDR_CAP     4096
%endif
%ifndef HF_BODY_CAP
%define HF_BODY_CAP    8192
%endif
%ifndef HF_TIMEOUT_MS
%define HF_TIMEOUT_MS  15000
%endif

%define HF_JSON_TAIL   64               ; ","bytes":N,"truncated":false}

%define HF_P_HEADER    0
%define HF_P_BODY      1                ; to Content-Length, or to the end
%define HF_P_CH_SIZE   2                ; chunked: the size line
%define HF_P_CH_DATA   3
%define HF_P_CH_END    4                ; the CR LF after a chunk
%define HF_P_DONE      5
%define HF_P_FAIL      6

; Printable ASCII only, so nothing in the URL can add a line to the request.
hf_parse_url:
    mov r8,rdi
    mov r9d,esi
    cmp r9d,7
    jb .bad
    cmp r9d,HF_URL_MAX
    ja .bad
    xor ecx,ecx
.scan:
    movzx eax,byte [r8+rcx]
    cmp al,0x21
    jb .bad
    cmp al,0x7e
    ja .bad
    inc ecx
    cmp ecx,r9d
    jb .scan
    mov eax,[r8]
    or eax,0x20202020
    cmp eax,'http'
    jne .bad
    movzx eax,byte [r8+4]
    cmp al,':'
    je .http
    or al,0x20
    cmp al,'s'
    jne .bad
    cmp r9d,8
    jb .bad
    cmp byte [r8+5],':'
    jne .bad
    cmp word [r8+6],'//'
    jne .bad
    mov eax,HF_E_HTTPS
    ret
.http:
    cmp word [r8+5],'//'
    jne .bad
    lea rdi,[r8+7]                      ; cursor
    lea r10,[r8+r9]                     ; end
    mov [hf_host],rdi
.host:
    cmp rdi,r10
    jae .host_end
    movzx eax,byte [rdi]
    cmp al,':'
    je .host_end
    cmp al,'/'
    je .host_end
    cmp al,'?'
    je .host_end
    cmp al,'#'
    je .host_end
    cmp al,'-'
    je .host_ch
    cmp al,'.'
    je .host_ch
    cmp al,'_'
    je .host_ch
    lea edx,[eax-'0']
    cmp edx,9
    jbe .host_ch
    mov edx,eax
    or edx,0x20
    sub edx,'a'
    cmp edx,25
    ja .bad                             ; '@', '[', '%' ...
.host_ch:
    inc rdi
    jmp .host
.host_end:
    mov rax,rdi
    sub rax,[hf_host]
    jz .bad
    cmp rax,253
    ja .bad
    mov [hf_host_len],eax
    mov dword [hf_port],80
    cmp rdi,r10
    jae .path
    cmp byte [rdi],':'
    jne .path
    inc rdi
    xor eax,eax                         ; value
    xor ecx,ecx                         ; digits
.port:
    cmp rdi,r10
    jae .port_end
    movzx edx,byte [rdi]
    sub edx,'0'
    cmp edx,9
    ja .port_end
    inc ecx
    cmp ecx,5
    ja .bad
    imul eax,eax,10
    add eax,edx
    inc rdi
    jmp .port
.port_end:
    test ecx,ecx
    jz .bad
    test eax,eax
    jz .bad
    cmp eax,65535
    ja .bad
    mov [hf_port],eax
    cmp rdi,r10
    jae .path
    movzx edx,byte [rdi]
    cmp dl,'/'
    je .path
    cmp dl,'?'
    je .path
    cmp dl,'#'
    jne .bad
.path:
    mov [hf_path],rdi
    mov rax,rdi
.path_scan:
    cmp rax,r10
    jae .path_end
    cmp byte [rax],'#'                  ; the fragment is not sent
    je .path_end
    inc rax
    jmp .path_scan
.path_end:
    sub rax,rdi
    mov [hf_path_len],eax
    xor eax,eax
    ret
.bad:
    mov eax,HF_E_URL
    ret

hf_reset:
    xor eax,eax
    mov [hf_status],eax
    mov [hf_hdr_len],eax
    mov [hf_body_len],eax
    mov [hf_chunk_left],eax
    mov [hf_got],rax
    mov qword [hf_clen],-1
    mov byte [hf_phase],HF_P_HEADER
    mov [hf_err],al
    mov [hf_truncated],al
    mov [hf_chunked],al
    mov [hf_chunk_digits],al
    mov [hf_chunk_ext],al
    mov [hf_dns_err],al
    mov [hf_ctype],al
    mov [hf_location],al
    ret

; One byte at a time: the body is small and the framing is the hard part.
hf_consume:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
.next:
    movzx eax,byte [hf_phase]
    cmp al,HF_P_DONE
    jae .stop
    test r13d,r13d
    jz .more
    movzx ebx,byte [r12]
    inc r12
    dec r13d
    cmp al,HF_P_BODY
    je .body
    cmp al,HF_P_CH_DATA
    je .ch_data
    cmp al,HF_P_CH_SIZE
    je .ch_size
    cmp al,HF_P_CH_END
    je .ch_end
    mov ecx,[hf_hdr_len]                ; HF_P_HEADER
    cmp ecx,HF_HDR_CAP
    jae .hdr_fail
    lea rdx,[hf_hdr]
    mov [rdx+rcx],bl
    inc ecx
    mov [hf_hdr_len],ecx
    cmp ecx,4
    jb .next
    cmp dword [rdx+rcx-4],0x0a0d0a0d    ; CR LF CR LF
    jne .next
    call hf_parse_header
    test eax,eax
    jz .hdr_fail
    mov eax,[hf_status]
    cmp eax,101                         ; unsupported protocol upgrade
    je .hdr_fail
    cmp eax,200
    jae .final_hdr
    ; Interim 1xx (e.g. 100 Continue, 103 Early Hints): discard headers and
    ; keep reading for the final response under the existing fetch timeout.
    mov dword [hf_hdr_len],0
    mov dword [hf_status],0
    mov byte [hf_ctype],0
    mov byte [hf_location],0
    mov byte [hf_chunked],0
    mov qword [hf_clen],-1
    jmp .next
.final_hdr:
    cmp eax,204                         ; these have no body
    je .done
    cmp eax,304
    je .done
    cmp byte [hf_chunked],0
    je .plain
    mov byte [hf_phase],HF_P_CH_SIZE
    jmp .next
.plain:
    cmp qword [hf_clen],0
    je .done
    mov byte [hf_phase],HF_P_BODY
    jmp .next
.body:
    call .store
    cmp byte [hf_phase],HF_P_DONE
    je .stop
    inc qword [hf_got]
    mov rax,[hf_got]
    cmp rax,[hf_clen]                   ; -1 when there is no Content-Length
    jne .next
    jmp .done
.ch_data:
    call .store
    cmp byte [hf_phase],HF_P_DONE
    je .stop
    dec dword [hf_chunk_left]
    jnz .next
    mov byte [hf_phase],HF_P_CH_END
    jmp .next
.ch_end:
    cmp bl,13
    je .next
    cmp bl,10
    jne .ch_bad
    mov dword [hf_chunk_left],0
    mov byte [hf_chunk_digits],0
    mov byte [hf_chunk_ext],0
    mov byte [hf_phase],HF_P_CH_SIZE
    jmp .next
.ch_size:
    cmp bl,13
    je .next
    cmp bl,10
    jne .ch_char
    cmp byte [hf_chunk_digits],0
    je .ch_bad
    cmp dword [hf_chunk_left],0
    je .done                            ; the last chunk; trailers are not read
    mov byte [hf_phase],HF_P_CH_DATA
    jmp .next
.ch_char:
    cmp byte [hf_chunk_ext],0
    jne .next
    cmp bl,';'
    je .ch_ext
    cmp bl,' '
    je .ch_ext
    cmp bl,9
    je .ch_ext
    lea eax,[ebx-'0']
    cmp eax,9
    jbe .ch_hex
    mov eax,ebx
    or eax,0x20
    sub eax,'a'
    cmp eax,5
    ja .ch_bad
    add eax,10
.ch_hex:
    inc byte [hf_chunk_digits]
    cmp byte [hf_chunk_digits],7
    ja .ch_bad
    mov ecx,[hf_chunk_left]
    shl ecx,4
    or ecx,eax
    mov [hf_chunk_left],ecx
    jmp .next
.ch_ext:
    cmp byte [hf_chunk_digits],0
    je .ch_bad
    mov byte [hf_chunk_ext],1
    jmp .next
.ch_bad:                                ; keep what was decoded so far
    mov byte [hf_truncated],1
.done:
    mov byte [hf_phase],HF_P_DONE
    jmp .stop
.hdr_fail:
    mov byte [hf_err],HF_E_HEADER
    mov byte [hf_phase],HF_P_FAIL
.stop:
    xor eax,eax
    jmp .ret
.more:
    mov eax,1
.ret:
    pop r13
    pop r12
    pop rbx
    ret
; bl -> the body. A byte that does not fit ends the fetch, truncated.
.store:
    mov ecx,[hf_body_len]
    cmp ecx,HF_BODY_CAP
    jae .full
    lea rdx,[hf_body]
    mov [rdx+rcx],bl
    inc ecx
    mov [hf_body_len],ecx
    ret
.full:
    mov byte [hf_truncated],1
    mov byte [hf_phase],HF_P_DONE
    ret

; hf_eof: the server closed its side.
hf_eof:
    movzx eax,byte [hf_phase]
    cmp al,HF_P_DONE
    jae .ret
    cmp al,HF_P_HEADER
    jne .body
    mov byte [hf_err],HF_E_HEADER
    mov byte [hf_phase],HF_P_FAIL
    ret
.body:
    cmp al,HF_P_BODY
    jne .cut                            ; a chunked body ends with its 0 chunk
    cmp qword [hf_clen],-1
    je .done                            ; no length: this is the end
.cut:
    mov byte [hf_truncated],1
.done:
    mov byte [hf_phase],HF_P_DONE
.ret:
    ret

; hf_parse_header: hf_hdr holds [hf_hdr_len] bytes ending CR LF CR LF
;     -> eax = 1 and the status and header fields set / eax = 0.
hf_parse_header:
    push rbx
    push r12
    push r13
    lea r12,[hf_hdr]
    mov r13d,[hf_hdr_len]
    cmp r13d,16                         ; "HTTP/1.1 200" CR LF CR LF
    jb .bad
    add r13,r12                         ; end
    mov rax,[r12]
    mov rcx,0x00ffffffffffffff
    and rax,rcx
    mov rcx,'HTTP/1.'
    cmp rax,rcx
    jne .bad
    movzx eax,byte [r12+7]
    sub eax,'0'
    cmp eax,9
    ja .bad
    cmp byte [r12+8],' '
    jne .bad
    xor eax,eax
    mov ecx,9
.code:
    movzx edx,byte [r12+rcx]
    sub edx,'0'
    cmp edx,9
    ja .bad
    imul eax,eax,10
    add eax,edx
    inc ecx
    cmp ecx,12
    jb .code
    movzx edx,byte [r12+12]
    sub edx,'0'
    cmp edx,9
    jbe .bad                            ; a fourth digit
    cmp eax,100
    jb .bad
    mov [hf_status],eax
    mov rbx,r12
.eol:                                   ; the buffer ends CR LF CR LF: there is one
    cmp word [rbx],0x0a0d
    je .line
    inc rbx
    jmp .eol
.line:
    add rbx,2
    cmp rbx,r13
    jae .ok
    cmp word [rbx],0x0a0d
    je .ok
    lea rdi,[k_hf_h_clen]
    call hf_hdr_is
    test eax,eax
    jz .not_clen
    xor eax,eax
    xor ecx,ecx
.clen:
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .clen_end
    inc ecx
    cmp ecx,18
    ja .eol                             ; absurd: as if it were not there
    imul rax,rax,10
    add rax,rdx
    inc rsi
    jmp .clen
.clen_end:
    test ecx,ecx
    jz .eol
    mov [hf_clen],rax
    jmp .eol
.not_clen:
    lea rdi,[k_hf_h_te]
    call hf_hdr_is
    test eax,eax
    jz .not_te
.te:                                    ; "chunked" anywhere in the value
    cmp byte [rsi],13
    je .eol
    xor ecx,ecx
.te_ch:
    movzx eax,byte [rsi+rcx]
    or eax,0x20
    lea rdx,[k_hf_chunked]
    cmp al,[rdx+rcx]
    jne .te_next
    inc ecx
    cmp ecx,7
    jb .te_ch
    mov byte [hf_chunked],1
    jmp .eol
.te_next:
    inc rsi
    jmp .te
.not_te:
    lea rdi,[k_hf_h_ctype]
    call hf_hdr_is
    test eax,eax
    jz .not_ctype
    lea rdi,[hf_ctype]
    mov ecx,63
    call hf_copy_value
    jmp .eol
.not_ctype:
    lea rdi,[k_hf_h_loc]
    call hf_hdr_is
    test eax,eax
    jz .eol
    lea rdi,[hf_location]
    mov ecx,255
    call hf_copy_value
    jmp .eol
.ok:
    mov eax,1
    jmp .ret
.bad:
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; hf_hdr_is(rbx = a header line, rdi = the name in lower case with its ':')
;     -> eax = 1 and rsi = the value, after blanks / eax = 0. The line ends
;     CR LF, which no name contains, so the compare stops inside it.
hf_hdr_is:
    mov rsi,rbx
.ch:
    movzx eax,byte [rdi]
    test al,al
    jz .blanks
    movzx edx,byte [rsi]
    lea ecx,[edx-'A']
    cmp ecx,25
    ja .cmp
    or edx,0x20
.cmp:
    cmp eax,edx
    jne .no
    inc rdi
    inc rsi
    jmp .ch
.blanks:
    cmp byte [rsi],' '
    je .skip
    cmp byte [rsi],9
    jne .yes
.skip:
    inc rsi
    jmp .blanks
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; hf_copy_value(rsi = value, rdi = destination, ecx = most bytes): printable
; ASCII up to the end of the line, without trailing blanks, NUL-terminated.
hf_copy_value:
    mov rdx,rdi
.ch:
    test ecx,ecx
    jz .trim
    movzx eax,byte [rsi]
    cmp al,0x20
    jb .trim
    cmp al,0x7e
    ja .trim
    mov [rdi],al
    inc rsi
    inc rdi
    dec ecx
    jmp .ch
.trim:
    cmp rdi,rdx
    je .end
    cmp byte [rdi-1],' '
    jne .end
    dec rdi
    jmp .trim
.end:
    mov byte [rdi],0
    ret

hf_utf8_clean:
    mov esi,esi
    lea r8,[rdi+rsi]                    ; end
.next:
    cmp rdi,r8
    jae .ret
    movzx eax,byte [rdi]
    cmp al,0x80
    jb .one
    mov r9d,0x80                        ; what the second byte may be
    mov r10d,0xbf
    cmp al,0xc2
    jb .bad                             ; a continuation byte, or an overlong lead
    mov ecx,1                           ; continuation bytes
    cmp al,0xe0
    jb .seq
    mov ecx,2
    jne .not_e0
    mov r9d,0xa0                        ; E0: no overlong forms
.not_e0:
    cmp al,0xed
    jne .not_ed
    mov r10d,0x9f                       ; ED: no surrogates
.not_ed:
    cmp al,0xf0
    jb .seq
    mov ecx,3
    jne .not_f0
    mov r9d,0x90                        ; F0: no overlong forms
.not_f0:
    cmp al,0xf4
    ja .bad                             ; past U+10FFFF
    jne .seq
    mov r10d,0x8f
.seq:
    lea rax,[rdi+rcx]
    cmp rax,r8
    jae .bad                            ; cut off at the end
    movzx eax,byte [rdi+1]
    cmp eax,r9d
    jb .bad
    cmp eax,r10d
    ja .bad
    mov edx,2
.cont:
    cmp edx,ecx
    ja .good
    movzx eax,byte [rdi+rdx]
    and eax,0xc0
    cmp eax,0x80
    jne .bad
    inc edx
    jmp .cont
.good:
    lea rdi,[rdi+rcx+1]
    jmp .next
.bad:
    mov byte [rdi],'?'
.one:
    inc rdi
    jmp .next
.ret:
    ret

; The costs are json_escape_append's (net/http_openai.inc): 2 for a quote, a
; backslash, LF, CR and TAB, 6 for the other control bytes, else 1 a byte.
hf_json_fit:
    xor eax,eax                         ; bytes taken
    mov r8d,ecx                         ; room left
.next:
    cmp eax,edx
    jae .ret
    movzx r9d,byte [rsi+rax]
    mov r10d,1                          ; cost
    mov r11d,1                          ; bytes in this character
    cmp r9d,0x80
    jae .multi
    cmp r9d,'"'
    je .two
    cmp r9d,'\'
    je .two
    cmp r9d,10
    je .two
    cmp r9d,13
    je .two
    cmp r9d,9
    je .two
    cmp r9d,0x20
    jae .take
    mov r10d,6
    jmp .take
.two:
    mov r10d,2
    jmp .take
.multi:
    cmp r9d,0xc0
    jb .take
    mov r11d,2
    cmp r9d,0xe0
    jb .whole
    mov r11d,3
    cmp r9d,0xf0
    jb .whole
    mov r11d,4
.whole:
    mov r10d,r11d
    lea r9d,[eax+r11d]
    cmp r9d,edx
    ja .ret
.take:
    cmp r10d,r8d
    ja .ret
    sub r8d,r10d
    add eax,r11d
    jmp .next
.ret:
    ret

%macro hf_text 2
    lea rsi,[%2]
    cmp eax,%1
    je .ret
%endmacro

hf_err_text:
    cmp eax,HF_E_DNS
    jne .fetch
    movzx eax,byte [hf_dns_err]
    hf_text DNS_E_NXDOMAIN, k_hf_d_nx
    hf_text DNS_E_NOADDR,   k_hf_d_noaddr
    hf_text DNS_E_TIMEOUT,  k_hf_d_timeout
    hf_text DNS_E_NAME,     k_hf_d_name
    hf_text DNS_E_NOSERVER, k_hf_d_noserver
    lea rsi,[k_hf_d_server]
    ret
.fetch:
    hf_text HF_E_URL,     k_hf_e_url
    hf_text HF_E_HTTPS,   k_hf_e_https
    hf_text HF_E_ADDR,    k_hf_e_addr
    hf_text HF_E_CONNECT, k_hf_e_connect
    hf_text HF_E_SEND,    k_hf_e_send
    hf_text HF_E_TIMEOUT, k_hf_e_timeout
    hf_text HF_E_RESET,   k_hf_e_reset
    hf_text HF_E_HEADER,  k_hf_e_header
    hf_text HF_E_DOWN,    k_hf_e_down
    lea rsi,[k_hf_e_other]
.ret:
    ret

hf_format:
    push rbx
    test eax,eax
    jz .ok
    call hf_err_text
    mov rbx,rsi
    lea rsi,[k_hf_j_err]
    call http_buf_puts
    mov rsi,rbx
    call http_buf_puts
    lea rsi,[k_hf_j_err_end]
    call http_buf_puts
    pop rbx
    ret
.ok:
    lea rsi,[k_hf_j_status]
    call http_buf_puts
    mov eax,[hf_status]
    call http_buf_u64
    lea rsi,[k_hf_j_ctype]
    call http_buf_puts
    lea rsi,[hf_ctype]
    call .zstr
    cmp byte [hf_location],0
    je .body
    lea rsi,[k_hf_j_loc]
    call http_buf_puts
    lea rsi,[hf_location]
    call .zstr
.body:
    lea rsi,[k_hf_j_body]
    call http_buf_puts
    push rdi
    lea rdi,[hf_body]
    mov esi,[hf_body_len]
    call hf_utf8_clean
    pop rdi
    mov rcx,r14
    sub rcx,rdi
    sub rcx,HF_JSON_TAIL
    jg .room
    xor ecx,ecx
.room:
    lea rsi,[hf_body]
    mov edx,[hf_body_len]
    call hf_json_fit
    mov ebx,eax                         ; body bytes that fit
    cmp ebx,[hf_body_len]
    je .whole
    mov byte [hf_truncated],1
.whole:
    lea rsi,[hf_body]
    mov edx,ebx
    call json_escape_append
    lea rsi,[k_hf_j_bytes]
    call http_buf_puts
    mov eax,ebx
    call http_buf_u64
    lea rsi,[k_hf_j_trunc]
    call http_buf_puts
    lea rsi,[k_hf_j_true]
    cmp byte [hf_truncated],0
    jne .flag
    lea rsi,[k_hf_j_false]
.flag:
    call http_buf_puts
    pop rbx
    ret
.zstr:                                  ; rsi = a header value: escaped
    xor edx,edx
.zlen:
    cmp byte [rsi+rdx],0
    je .zout
    inc edx
    jmp .zlen
.zout:
    jmp json_escape_append

; hf_cat(rdi = destination, rsi = zstr) -> rdi after the copy (no NUL)
hf_cat:
    mov al,[rsi]
    test al,al
    jz .ret
    mov [rdi],al
    inc rsi
    inc rdi
    jmp hf_cat
.ret:
    ret

; Segments ahead of a gap are not kept: the server sends them again.
hf_place:
    xor eax,eax
hf_skip:
    ret

hf_fetch:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    call hf_reset
    mov rdi,r12
    mov esi,r13d
    call hf_parse_url
    test eax,eax
    jnz .ret
    mov eax,HF_E_DOWN
    cmp byte [net_up],0
    je .ret
    mov rdi,[hf_host]
    mov esi,[hf_host_len]
    call dns_resolve
    test eax,eax
    jz .resolved
    mov [hf_dns_err],al
    cmp eax,DNS_E_DOWN
    mov eax,HF_E_DOWN
    je .ret
    mov eax,HF_E_DNS
    jmp .ret
.resolved:
    mov ebx,edx                         ; the server (NBO: bl = first octet)
    mov eax,HF_E_ADDR
    test bl,bl                          ; 0.0.0.0/8 ("this network")
    jz .ret
    cmp ebx,[net_ip]
    je .ret
    cmp bl,127                          ; 127.0.0.0/8 (loopback)
    je .ret
    cmp bl,224                          ; 224.0.0.0/4 (multicast) + 240.0.0.0/4 + 255.255.255.255
    jae .ret
    mov ecx,[net_mask]
    test ecx,ecx
    jz .addr_ok
    mov edx,ecx
    bswap edx
    cmp edx,0xfffffffe                  ; /31 and /32 have no subnet broadcast
    jae .addr_ok
    not ecx
    or ecx,[net_ip]                     ; subnet-directed broadcast (net_ip | ~net_mask)
    cmp ebx,ecx
    je .ret
.addr_ok:
    ; GET <path> HTTP/1.1, Host: <host>[:port], Connection: close. With the
    ; URL at most HF_URL_MAX bytes this is under 1460 bytes: one segment.
    lea rdi,[hf_req]
    lea rsi,[k_hf_get]
    call hf_cat
    mov rsi,[hf_path]
    mov ecx,[hf_path_len]
    test ecx,ecx
    jz .slash
    cmp byte [rsi],'/'
    je .path
.slash:
    mov byte [rdi],'/'
    inc rdi
.path:
    rep movsb
    lea rsi,[k_hf_host]
    call hf_cat
    mov rsi,[hf_host]
    mov ecx,[hf_host_len]
    rep movsb
    mov eax,[hf_port]
    cmp eax,80
    je .tail
    mov byte [rdi],':'
    inc rdi
    mov ecx,10
    xor r8d,r8d
.dec:
    xor edx,edx
    div ecx
    push rdx
    inc r8d
    test eax,eax
    jnz .dec
.dec_out:
    pop rax
    add al,'0'
    mov [rdi],al
    inc rdi
    dec r8d
    jnz .dec_out
.tail:
    lea rsi,[k_hf_tail]
    call hf_cat
    lea rax,[hf_req]
    sub rdi,rax
    mov r14d,edi                        ; request length
    lea rax,[hf_place]
    mov [tcpc_place],rax
    lea rax,[hf_skip]
    mov [tcpc_skip],rax
    mov edi,ebx
    mov esi,[hf_port]
    lea rdx,[hf_consume]
    call tcpc_connect
    test eax,eax
    mov eax,HF_E_CONNECT
    jz .ret
    mov r15d,HF_E_SEND
    lea rdi,[hf_req]
    mov esi,r14d
    call tcpc_send
    test eax,eax
    jz .close
    call net_now_ms
    lea r13,[rax+HF_TIMEOUT_MS]
.pump:
    call tcpc_pump
    mov ebx,eax                         ; connection state
    cmp byte [hf_phase],HF_P_DONE
    jae .settled
    cmp ebx,TCPC_PEER_FIN
    jne .open
    call hf_eof
    jmp .settled
.open:
    mov r15d,HF_E_RESET
    cmp ebx,TCPC_EST
    jne .close
    mov r15d,HF_E_TIMEOUT
    call net_now_ms
    cmp rax,r13
    jae .close
    pause
    jmp .pump
.settled:
    xor r15d,r15d
    cmp byte [hf_phase],HF_P_DONE
    je .close
    movzx r15d,byte [hf_err]
.close:
    call tcpc_close
    mov eax,r15d
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
