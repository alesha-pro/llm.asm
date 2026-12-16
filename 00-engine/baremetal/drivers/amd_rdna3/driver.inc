; ============================================================================
; drivers/amd_rdna3/driver.inc - AMD RDNA 3 (gfx1100) bare-metal driver package
;
; Included once from loader.asm when the build names -DGPU_TARGET_RDNA3 (see
; gpu_profile.inc). This is the only place the RDNA3 object list lives: a new
; GPU adds its own directory plus a target file and never edits the base.
;
; Order matters: register offsets before the code that encodes them, strings
; before the probe that prints them, and the HAL last because it uses both.
;
; The base contract this package has to satisfy:
;
;   gpu_probe          loader.asm entry, after the PCI scan
;   gpu_pci_id_table   hal/gpu_ops.inc gpu_match_pci_id        (pci_ids.inc)
;   driver_*           hal/gpu_ops.inc, the 8 HAL entry points (rdna3_hal.inc)
;   fw_sections        loader.asm load_file() ELF range parser
;
; gfx1100 firmware is embedded in the image (build/gfx1100_blobs.inc, emitted
; by tests/extract_amd_rdna3_blobs.py), so this build carries no FAT payload
; entries and load_file() never reaches fw_sections. The contract still has to
; resolve, and it reports "not an ELF payload" honestly rather than pretending
; to parse a PSP image as one.
;
; See drivers/template/README.md and 00-engine/PORTING_GPU.md.
; ============================================================================

; --- Base contract: ELF payload section ranges ------------------------------
fw_sections:
    xor eax,eax                   ; 0 = no usable ranges -> load_file fails
    ret

; gpu_pci_id_table itself lives in data.inc, which selects pci_ids.inc by the
; same build flag; including it here too would define the table twice.
%include "drivers/amd_rdna3/rdna3_regs.inc"
%include "drivers/amd_rdna3/rdna3_strings.inc"
%include "drivers/amd_rdna3/rdna3_probe.inc"
%include "drivers/amd_rdna3/rdna3_hal.inc"
