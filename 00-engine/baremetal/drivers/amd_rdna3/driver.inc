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
; The access layer before anything that addresses a register: it defines the
; rd_reg_read/rd_reg_write resolvers and the RLOAD/RSTORE macros every other
; file in this package uses.
%include "drivers/amd_rdna3/rdna3_access.inc"
%include "drivers/amd_rdna3/rdna3_discovery.inc"
; The VMID 0 aperture before anything that names a GPU VA: rdna3_probe sizes
; VRAM, rdna3_gmc turns that into the depth-0 system-aperture domain both hubs
; need, and only then can a queue or a buffer be addressed.
%include "drivers/amd_rdna3/rdna3_gmc.inc"
%include "drivers/amd_rdna3/rdna3_probe.inc"
; The queue before the HAL, because driver_submit_compute enqueues into the
; ring rdna3_queue allocates, and the smoke kernel before the probe tail that
; calls it.
%include "drivers/amd_rdna3/rdna3_queue.inc"
; The kernel object comes from the kernel pack rather than a second copy here.
; NASM resolves %include relative to the primary file (baremetal/loader.asm),
; which is the same way data.inc reaches ../kernels/sm86/dense/sass_sm86.inc.
; rdna3.inc is self-contained and defines no name this package already uses.
%include "../kernels/gfx1100/rdna3.inc"
%include "drivers/amd_rdna3/rdna3_smoke.inc"
%include "drivers/amd_rdna3/rdna3_hal.inc"
