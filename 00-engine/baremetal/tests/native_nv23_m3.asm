; ============================================================================
; tests/native_nv23_m3.asm - Host ELF64 shared library harness for Navi 23 M3
;
; Exports SysV x86-64 functions from:
;   - drivers/amd_navi23/navi23_sdma.inc  (SDMA v5.2 ring & packet builders)
;   - drivers/amd_navi23/navi23_mec.inc   (GFX10.3 MQD & PM4 compute builders)
; ============================================================================

bits 64
default rel

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_m3_regs.inc"

section .text
global nv23_sdma_ring_write
global nv23_sdma_emit_nop
global nv23_sdma_emit_copy_linear
global nv23_sdma_emit_fence64
global nv23_sdma_commit_wptr
global nv23_mqd_init
global nv23_pm4_emit_acquire_mem
global nv23_pm4_fill_dispatch
global nv23_pm4_emit_release_mem64
global nv23_mec_ring_write
global nv23_mec_ring_emit_ib
global nv23_mec_ring_emit_release_mem64
global nv23_mec_commit_wptr

%include "drivers/amd_navi23/navi23_sdma.inc"
%include "drivers/amd_navi23/navi23_mec.inc"
