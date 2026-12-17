; ============================================================================
; gpu_strings.inc - Per-target GPU names for console, HUD, web UI and agent text
;
; Selected by the target's BAREMETAL_DEFINES (targets/*.mk). Use as db operands:
;     db `Bare-Metal `, GPU_CARD, ` LLM Online\r\n`,0
; The runtime HUD name/arch come from the PCI table (drivers/*/pci_ids.inc);
; these are the build's fixed strings and fallbacks.
; ============================================================================
%ifndef GPU_STRINGS_INC
%define GPU_STRINGS_INC

%ifdef GPU_TARGET_AD10X
%define GPU_CARD     'RTX 4090'
%define GPU_CHIP     'AD102'
%define GPU_ARCH     'Ada'
%define GPU_SM       'SM89'
%define GPU_COMPUTE  '0xC9C0'
%define GPU_PCI_ID   '10de:2684'
%define GPU_FW_NAME  'Loaded R610 ELF GSP.DAT'
%define GPU_SELFTEST `R610 / GMMUv2 / Radix3 selftest PASS\r\n`
%elifdef GPU_TARGET_RDNA3
%define GPU_CARD     'RX 7900 XTX'
%define GPU_CHIP     'gfx1100'
%define GPU_ARCH     'RDNA3'
%define GPU_SM       'gfx11'
%define GPU_COMPUTE  'MEC10'
%define GPU_PCI_ID   '1002:744c'
%define GPU_FW_NAME  'Loaded gfx1100 PSP/ME/MEC/SDMA blobs'
%define GPU_SELFTEST `RDNA3 VRAM sizing / allocator selftest PASS\r\n`
%else
%define GPU_CARD     'RTX 3090'
%define GPU_CHIP     'GA102'
%define GPU_ARCH     'Ampere'
%define GPU_SM       'SM86'
%define GPU_COMPUTE  '0xC7C0'
%define GPU_PCI_ID   '10de:2204'
%define GPU_FW_NAME  'Loaded R610 ELF GSP.DAT'
%define GPU_SELFTEST `R610 / GMMUv2 / Radix3 selftest PASS\r\n`
%endif

%endif
