; drivers/usb_storage/fat_state.inc - state of drivers/usb_storage/fat.inc
fat_stamp:          resd 1              ; DOS date << 16 | DOS time for what is written (0: 2026-01-01)
; the volume, from its boot sector (sectors count from the start of the partition)
fat_total:          resd 1              ; sectors; nothing at or past this is read or written
fat_spc:            resd 1              ; sectors per cluster
fat_fat_lba:        resd 1              ; first sector of the first FAT
fat_fatsz:          resd 1              ; sectors in one FAT
fat_nfats:          resd 1
fat_root_lba:       resd 1              ; FAT16: the root directory
fat_root_secs:      resd 1
fat_root_clus:      resd 1              ; FAT32: the root directory's first cluster
fat_data_lba:       resd 1              ; sector of cluster 2
fat_clusters:       resd 1              ; clusters 2 .. fat_clusters+1 exist
fat_fsinfo:         resd 1              ; FAT32: the FSInfo sector, 0 = none
; where the calls work
fat_dir:            resd 1              ; first cluster of the directory, 0 = the root
fat_hint:           resd 1              ; where the search for a free cluster starts
fat_delta:          resd 1              ; clusters freed less clusters taken since FSInfo was written
fat_sdelta:         resd 1              ; the same, for changes in fat_fsec that are not written yet
; the FAT sector held, and written to every FAT when another is wanted
fat_fsec_no:        resd 1              ; its number within the FAT, -1 = none
; the directory sector held
fat_dsec_lba:       resd 1              ; its sector, -1 = none
; the cluster of the directory chain last reached, to walk on from
fat_dc_start:       resd 1              ; of which chain (its first cluster), 0 = none
fat_dc_idx:         resd 1              ; how far along
fat_dc_clus:        resd 1
; fat_dir_find's answers
fat_found_idx:      resd 1              ; the entry's number in the directory
fat_free_idx:       resd 1              ; the first entry that can be taken, -1 = none
fat_dir_ents:       resd 1              ; entries looked at
fat_old_clus:       resd 1
fat_old_len:        resd 1
fat_io_sec:         resd 1
fat_io_left:        resd 1
fat_ok:             resb 1              ; fat_mount succeeded
fat_type:           resb 1              ; 16 or 32
fat_fsec_dirty:     resb 1
fat_free_end:       resb 1              ; fat_free_idx is the entry that ends the directory
fat_name11:         resb 11             ; the name as a directory holds it
fat_newent:         resb 32
fat_fsec:           resb 512
fat_dsec:           resb 512
fat_bounce:         resb 512            ; the last sector of a file; a cluster of zeros; FSInfo
