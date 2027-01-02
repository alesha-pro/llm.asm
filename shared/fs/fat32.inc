; fat32.inc - sizes and result codes of fat32.asm, shared with its callers
%define FAT32_MAXEXT    64              ; fragments a file may have
%define FF_SECTORS      0               ; qword
%define FF_NEXT         8               ; dword (+4 unused)
%define FF_EXT          16              ; FAT32_MAXEXT x { u32 lba, u32 sectors }
%define FAT32_FILE_SIZE (FF_EXT + FAT32_MAXEXT * 8)
%define FAT32_WORK_SIZE 1696            ; scratch memory for one fat32_find call
%define DIR_MAXCLUS     4096            ; longest root directory followed

; what fat32_find returns
%define FAT32_OK        0               ; found: the sectors may be read and written
%define FAT32_NOVOL     1               ; no FAT32 volume
%define FAT32_NOFILE    2               ; no such file
%define FAT32_UNUSABLE  3               ; the file or the filesystem is not safe to use
%define FAT32_READONLY  4               ; found, marked read-only: the sectors may only be read
%define FAT32_IOERR     -1              ; the read function failed
