; BM-B test seam state (QEMU only), see bmb_sim.inc.
sim_state: resd 1
sim_ticks: resd 1
sim_wpr2: resd 1
sim_qhead: resd 1
sim_qtail: resd 1
sim_mhead: resd 1
sim_mtail: resd 1
sim_fmcerr: resd 1
sim_mb0: resd 1
sim_cpuctl: resd 1
sim_ememc: resd 1
sim_wr_idx: resd 1
sim_rd_idx: resd 1
sim_falcon_os: resd 1
sim_doorbells: resd 1
sim_tx_seq: resd 1
sim_rpc_seq: resd 1
sim_unknown: resd 1
sim_res: resd 1
sim_flush_lo: resd 1
sim_flush_hi: resd 1
sim_flush_seq: resd 1                   ; 0 none, 1 HI, 2 HI then LO, 0xFF out of order
sim_fsp_writes: resd 1
%if BMB_STEP >= 7
sim_b8_io: resd 1                       ; BAR0 accesses from phase 8 on
sim_b8_hash: resd 1
%endif
%ifdef BMB_PROBE
sim_quiet_io: resd 1                    ; BAR0 reads + writes while silent
%endif
%if BMB_STEP >= 8
sim_rm_rpcs: resd 1
sim_body_len: resd 1
sim_nobj: resd 1
sim_objs: resd 8
%endif
sim_flush_good: resb 1
alignb 16
sim_emem: resb 1024
dump_line: resb 128
sim_wire: resb 65536
%if BMB_STEP >= 8
sim_body: resb 4096
%endif
