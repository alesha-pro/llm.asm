; net/http_fetch_data.inc - strings of net/http_fetch.inc
k_hf_get:        db 'GET ',0
k_hf_host:       db ' HTTP/1.1',13,10,'Host: ',0
k_hf_tail:       db 13,10,'User-Agent: llm.asm',13,10,'Accept: */*',13,10,'Connection: close',13,10,13,10,0
k_hf_h_clen:     db 'content-length:',0
k_hf_h_te:       db 'transfer-encoding:',0
k_hf_h_ctype:    db 'content-type:',0
k_hf_h_loc:      db 'location:',0
k_hf_chunked:    db 'chunked'
; what the model is told when a fetch fails
k_hf_e_url:      db 'Not a URL this can fetch. Use http://host[:port]/path',0
k_hf_e_https:    db 'https is not supported: there is no TLS. Only http:// URLs can be fetched',0
k_hf_e_addr:     db 'That address is not allowed',0
k_hf_e_connect:  db 'Could not connect to the server',0
k_hf_e_send:     db 'The connection was lost while sending the request',0
k_hf_e_timeout:  db 'The server did not answer in time',0
k_hf_e_reset:    db 'The server closed the connection early',0
k_hf_e_header:   db 'The reply was not HTTP',0
k_hf_e_down:     db 'The network link is down',0
k_hf_e_other:    db 'The fetch failed',0
k_hf_d_nx:       db 'Host name not found',0
k_hf_d_noaddr:   db 'The host has no IPv4 address',0
k_hf_d_timeout:  db 'The DNS server did not answer',0
k_hf_d_name:     db 'Not a valid host name',0
k_hf_d_noserver: db 'There is no DNS server',0
k_hf_d_server:   db 'The DNS server failed',0
; the tool response (hf_format)
k_hf_j_err:      db '{"ok":false,"error":"',0
k_hf_j_err_end:  db '"}',0
k_hf_j_status:   db '{"ok":true,"status":',0
k_hf_j_ctype:    db ',"content_type":"',0
k_hf_j_loc:      db '","location":"',0
k_hf_j_body:     db '","body":"',0
k_hf_j_bytes:    db '","bytes":',0
k_hf_j_trunc:    db ',"truncated":',0
k_hf_j_true:     db 'true}',0
k_hf_j_false:    db 'false}',0
