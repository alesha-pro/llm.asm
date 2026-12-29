; ============================================================================
; tests/native_nv23_m2.asm - Host ELF64 shared library harness for Navi 23 M2
;
; Exports SysV x86-64 functions from:
;   - drivers/amd_navi23/navi23_ucode.inc  (SOS/TA/RLC/MEC/SDMA parsers)
;   - drivers/amd_navi23/navi23_psp.inc    (PSP v11.0 cmd_resp & rb_frame builders)
;   - drivers/amd_navi23/navi23_gpuvm.inc  (GFX10 4-level GPUVM & Context0 GART)
; ============================================================================

bits 64
default rel

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"

section .text
global nv23_parse_sos_fw
global nv23_parse_ta_fw
global nv23_parse_rlc_fw
global nv23_parse_mec_fw
global nv23_parse_sdma_fw
global nv23_parse_smc_fw
global nv23_psp_build_load_toc
global nv23_psp_build_setup_tmr
global nv23_psp_build_load_asd
global nv23_psp_build_load_ip_fw
global nv23_psp_build_autoload_rlc
global nv23_psp_build_destroy_tmr
global nv23_psp_build_rb_frame
global nv23_vm_init
global nv23_vm_map
global nv23_vm_walk
global nv23_gart_map

%include "drivers/amd_navi23/navi23_ucode.inc"
%include "drivers/amd_navi23/navi23_psp.inc"
%include "drivers/amd_navi23/navi23_gpuvm.inc"
