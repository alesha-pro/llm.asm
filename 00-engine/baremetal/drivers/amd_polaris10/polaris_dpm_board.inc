; DPM captures, one per card (tools/polaris_dpm_capture.py); M4 picks the
; one whose PCI address matches the card it brings up. -1 ends the list.
pol_dpm_boards:
%include "drivers/amd_polaris10/polaris_dpm_b0100.inc"
%include "drivers/amd_polaris10/polaris_dpm_b0200.inc"
    dd -1

; SCLK DPM levels M4 may use, per board (bus, devfn, levels); boards not
; listed use all of theirs. Card 2 hangs compute under sustained load at its
; top level (1411 MHz, L2 busy, no waves) within a few minutes of chat; at
; level 6 (1300 MHz) the same load runs clean.
pol_dpm_sclk_caps:
    dd 2, 0, 7
    dd -1
