; net/tcp_client_state.inc - state of net/tcp_client.inc (TCPC_RANGES).
; Starts on an 8-byte boundary.
tcpc_state: resb 1
tcpc_ack_due: resb 1
tcpc_rport: resw 1
tcpc_lport: resw 1
resw 1
tcpc_rip: resd 1
tcpc_snd_nxt: resd 1
tcpc_snd_una: resd 1
tcpc_rcv_nxt: resd 1
tcpc_unacked: resd 1
tcpc_delivered: resq 1
tcpc_ooo: resq 1
tcpc_consumer: resq 1
tcpc_place: resq 1
tcpc_skip: resq 1
tcpc_nranges: resd 1
tcpc_snd_len: resd 1
tcpc_ranges: resq 2 * TCPC_RANGES
tcpc_seg_buf: resb 2048
