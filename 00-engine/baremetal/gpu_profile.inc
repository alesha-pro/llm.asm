; ============================================================================
; gpu_profile.inc - which GPU code this image was built for
;
; The base reaches its GPU through build flags, exactly like gpu_strings.inc
; does for the per-target names. A target file passes one -DGPU_TARGET_* (see
; targets/*.mk -> BAREMETAL_DEFINES):
;
;   -DGPU_TARGET_GA10X / _AD10X / _GB20X   NVIDIA, GA10x driver sources
;   -DGPU_TARGET_POLARIS                   AMD Polaris driver package
;   -DGPU_TARGET_<any other name>          that GPU's own driver package
;   (no -DGPU_TARGET_* at all)             the default driver, as below
;
; This file turns those flags into two macros, and the base guards its regions
; on them in place. They are deliberately two, not one, because the base already
; carries two different things and a GPU drops out of them independently:
;
;   GPU_HAS_GA10X_HELPERS
;       The four GA10x host/in-image helper objects (r610_rpc, radix3,
;       vbios_fwsec, gmmu_v2), tests/shared.inc and the SM86 SASS blobs. The
;       base included these unconditionally, before any GPU flag existed, and
;       the AMD Polaris image still links and runs them: its selftest is the
;       R610/GMMUv2/Radix3 selftest. So Polaris sets this macro. Dropping it
;       there would delete 26 KiB of code and turn that selftest into a stub
;       that passes without testing anything.
;
;   GPU_HAS_NVIDIA_DRIVER
;       The NVIDIA driver proper: ga10x_probe/m1/m2/m3/qwen35, the GA10x PCI
;       table, the FAT payload manifest and the GA102 bindata. Polaris does not
;       set this - it already had its own driver package and its own PCI table,
;       which is why loader.asm already said %ifndef GPU_TARGET_POLARIS.
;
; Both default on when a build names no driver flag. That default is what
; loader.asm, data.inc and console.inc did before any driver flag existed, so
; every target that built an image beforehand still builds the same image.
;
; A new GPU opts out of both by naming itself with -DGPU_TARGET_*, and supplies
; its driver under drivers/<name>/ - no base file is edited, and no other
; vendor's code or data lands in the image.
;
; Include this before anything that guards on it.
; ============================================================================
%ifndef GPU_PROFILE_INC
%define GPU_PROFILE_INC

; Every NVIDIA SKU family in this image uses the GA10x driver sources: Ada and
; Blackwell reuse them (see targets/nvidia-ad10x.mk and targets/nvidia-gb20x.mk).
%ifdef GPU_TARGET_GA10X
    %define GPU_HAS_GA10X_HELPERS
    %define GPU_HAS_NVIDIA_DRIVER
%endif
%ifdef GPU_TARGET_AD10X
    %define GPU_HAS_GA10X_HELPERS
    %define GPU_HAS_NVIDIA_DRIVER
%endif
%ifdef GPU_TARGET_GB20X
    %define GPU_HAS_GA10X_HELPERS
    %define GPU_HAS_NVIDIA_DRIVER
%endif

; Polaris keeps the GA10x helpers the base has always linked, and brings its own
; driver package and PCI table, so it takes the first macro and not the second.
%ifdef GPU_TARGET_POLARIS
    %define GPU_HAS_GA10X_HELPERS
%endif

; A build that names no GPU driver at all gets both, matching the pre-flag
; behaviour of the base. Any -DGPU_TARGET_* names a driver package of its own,
; so such a build must not get the NVIDIA driver. GPU_TARGET_NAMED is derived by
; baremetal/Makefile from whether a flag was passed, which is what keeps this
; file from having to list every GPU that will ever exist.
%ifndef GPU_TARGET_NAMED
    %ifndef GPU_HAS_GA10X_HELPERS
        %define GPU_HAS_GA10X_HELPERS
    %endif
    %ifndef GPU_HAS_NVIDIA_DRIVER
        %define GPU_HAS_NVIDIA_DRIVER
    %endif
%endif

%endif
