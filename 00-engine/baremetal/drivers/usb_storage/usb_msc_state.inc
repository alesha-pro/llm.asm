; drivers/usb_storage/usb_msc_state.inc - state of drivers/usb_storage/usb_msc.inc
msc_io:             resq 1              ; 128 bytes the transport can reach: CBW +0, CSW +32, sense +64
msc_buf:            resq 1              ; 4 KiB the transport can reach: the data of one command
msc_blocks:         resq 1              ; 512-byte blocks on the disk
msc_part_lba:       resq 1              ; the partition msc_find_part chose: first block
msc_part_secs:      resq 1              ;   and its length in blocks
msc_part_is_data:   resb 1              ; 1 = LLM_ASM_DATA partition, 0 = boot partition
; Where the firmware loaded this image from (the loader fills these before
; ExitBootServices): the partition's first block, its GPT unique GUID or the
; MBR disk signature, and which of the two (0 = not booted from a partition).
boot_part_start:    resq 1
boot_part_sig:      resb 16
boot_part_sigtype:  resb 1              ; 1 = MBR signature (4 bytes), 2 = GPT GUID
msc_ready:          resb 1              ; msc_attach succeeded
msc_dead:           resb 1              ; the device stopped answering: no more I/O
msc_silent:         resb 1              ; timeouts since the last command that completed
msc_nosync:         resb 1              ; the disk has no SYNCHRONIZE CACHE: msc_flush does not send it
msc_sense:          resb 3              ; sense key, ASC, ASCQ of the last failed command
msc_tag:            resd 1
msc_name:           resb 28             ; "vendor product" from INQUIRY, NUL-terminated
msc_sec:            resb 512            ; msc_find_part's sector
