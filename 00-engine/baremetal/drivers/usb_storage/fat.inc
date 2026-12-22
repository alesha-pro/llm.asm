; ============================================================================
; drivers/usb_storage/fat.inc - files on a FAT16 or FAT32 volume
;
; Whole files, with 8.3 names, in the root directory or in one directory below
; it, on the partition that drivers/usb_storage/usb_msc.inc found. Pure x86-64
; NASM, no section directives.
;
;   fat_mount()                              -> eax = FAT_OK or FAT_E_*
;   fat_cd(rsi = name, or 0 for the root, edi = 1 make it if missing) -> eax
;       Which directory the calls below work in. The name is looked up in the
;       root. After any failure it is the root.
;   fat_read(rsi = name, rdi = to, edx = room)   -> eax, edx = the file's size
;       FAT_E_BIG when the file is larger than the room (edx says how large).
;   fat_write(rsi = name, rdi = from, edx = bytes) -> eax
;       Makes the file, or replaces it.
;   fat_delete(rsi = name)                   -> eax
;   fat_list(rdi = to, ecx = room in records, esi = files to pass over first)
;       -> eax, edx = records
;       A record is 16 bytes: "NAME.EXT" padded with zeros to 12, then the
;       size. Files only. Fewer records than there was room for: that was the
;       last of them.
;   fat_err_text(eax = FAT_E_*)              -> rsi = a sentence
;
; A name is zero-terminated: 1 to 8 characters, and optionally a dot and 1 to
; 3 more, of A-Z 0-9 _ - ~. Lower case is taken as upper case.
;
; What is on the disk is not trusted. Before anything else fat_mount checks
; that the volume lies inside its partition, and no call reads or writes a
; sector outside the volume, whatever the FAT and the directories say. Chains
; that loop or leave the volume end the call with FAT_E_CORRUPT or at the
; file's size; none runs forever.
;
; Order of writing. A file is written in full, and its clusters are in the
; FAT, before a directory entry names it; a file that is replaced keeps its
; old clusters until the entry names the new ones; a file that is deleted
; loses its entry before its clusters. So if the power goes at any point the
; volume holds each file whole, as it was before the call or as it is after.
; What can be left over is clusters that are marked used and belong to no
; file, a free count in FSInfo that is behind, and a second FAT one sector
; behind the first. fsck.fat puts those right without touching a file, and
; this code works on such a volume as it is.
;
; Every call that changes the volume ends with msc_flush.
;
; Not done: FAT12, long names (entries of them are skipped, and deleted with
; their file), directories below the first level, removing a directory,
; FAT32 with one active FAT, the backup boot sector, the volume's "dirty" flag.
;
; From the includer: msc_read(rdi = block, esi = blocks, rdx = to) -> eax = 0
; or an error, msc_write(the same, rdx = from), where MSC_E_WP means
; write-protected, msc_flush(), [msc_part_lba], [msc_part_secs] (qwords).
; They may change any register but rbx, rbp, rsp and r12-r15, and so may the
; calls above.
; ============================================================================

%define FAT_OK            0
%define FAT_E_IO          1             ; the disk did not do it
%define FAT_E_NOFS        2             ; no FAT16/FAT32 volume this code takes
%define FAT_E_CORRUPT     3             ; the volume contradicts itself
%define FAT_E_NOTFOUND    4
%define FAT_E_FULL        5             ; not enough free clusters
%define FAT_E_NAME        6             ; not a name (see above)
%define FAT_E_BIG         7             ; the file is larger than the room given
%define FAT_E_TYPE        8             ; a directory where a file is wanted or the reverse; read-only
%define FAT_E_DIRFULL     9             ; the directory cannot take another entry
%define FAT_E_WP          10            ; the disk is write-protected
%define FAT_E_NOTMOUNTED  11
%define FAT_E_LAST        11

FAT_EOC           equ 0x0FFFFFFF        ; end of a chain, as fat_get gives it
FAT_X_END         equ 0x100             ; fat_dir_sec: the directory has no such sector
FAT_DIR_MAX_SECS  equ 4096              ; a directory is at most 65536 entries
FAT_STAMP_DEFAULT equ ((2026-1980)<<9 | 1<<5 | 1) << 16

; ----------------------------------------------------------------------------
; fat_rd(eax = sector, ecx = sectors, rdi = to) -> eax, ZF = 1 when it is 0
; fat_wr(the same, rdi = from)
; The one way to the disk: nothing outside the volume passes.
; ----------------------------------------------------------------------------
fat_rd:
    push rbx
    xor ebx,ebx
    jmp fat_io
fat_wr:
    push rbx
    mov ebx,1
fat_io:
    mov eax,eax
    mov ecx,ecx
    lea rdx,[rax+rcx]
    mov r8d,[fat_total]
    cmp rdx,r8
    ja .range
    mov rdx,rdi
    mov rdi,rax
    add rdi,[msc_part_lba]
    mov esi,ecx
    test ebx,ebx
    jnz .write
    call msc_read
    jmp .done
.write:
    call msc_write
.done:
    test eax,eax
    jz .out
    cmp eax,MSC_E_WP
    mov eax,FAT_E_IO
    jne .out
    mov eax,FAT_E_WP
.out:
    pop rbx
    test eax,eax
    ret
.range:
    mov eax,FAT_E_CORRUPT
    jmp .out

; ----------------------------------------------------------------------------
; fat_mount() -> eax
; ----------------------------------------------------------------------------
fat_mount:
    push rbx
    push r12
    push r13
    mov byte [fat_ok],0
    mov dword [fat_fsec_no],-1
    mov byte [fat_fsec_dirty],0
    mov dword [fat_dsec_lba],-1
    mov dword [fat_dc_start],0
    mov dword [fat_dir],0
    mov dword [fat_delta],0
    mov dword [fat_sdelta],0
    mov rax,[msc_part_secs]             ; until the boot sector is believed: the partition
    mov edx,0xFFFFFFFF
    cmp rax,rdx
    jbe .part
    mov rax,rdx
.part:
    mov [fat_total],eax
    xor eax,eax
    mov ecx,1
    lea rdi,[fat_dsec]
    call fat_rd
    jz .have
    cmp eax,FAT_E_CORRUPT               ; a partition of no sectors
    jne .out
    jmp .nofs
.have:
    lea rbx,[fat_dsec]
    cmp word [rbx+510],0xAA55
    jne .nofs
    cmp word [rbx+11],512
    jne .nofs
    movzx eax,byte [rbx+13]             ; sectors per cluster: a power of two
    test eax,eax
    jz .nofs
    lea ecx,[rax-1]
    test eax,ecx
    jnz .nofs
    mov [fat_spc],eax
    movzx r12d,word [rbx+14]            ; reserved sectors: the first FAT follows
    test r12d,r12d
    jz .nofs
    mov [fat_fat_lba],r12d
    movzx eax,byte [rbx+16]
    dec eax
    cmp eax,1
    ja .nofs                            ; one FAT or two
    inc eax
    mov [fat_nfats],eax
    movzx r13d,word [rbx+19]            ; sectors in the volume
    test r13d,r13d
    jnz .total
    mov r13d,[rbx+32]
.total:
    cmp r13d,[fat_total]
    ja .nofs                            ; longer than its partition
    movzx eax,word [rbx+22]
    test eax,eax
    jnz .fatsz
    mov eax,[rbx+36]
.fatsz:
    mov [fat_fatsz],eax
    mov ecx,[fat_nfats]
    imul rax,rcx
    add rax,r12                         ; after the FATs: the FAT16 root directory
    mov [fat_root_lba],eax
    movzx ecx,word [rbx+17]
    add ecx,15
    shr ecx,4
    mov [fat_root_secs],ecx
    add rax,rcx                         ; and then cluster 2
    cmp rax,r13
    jae .nofs
    mov [fat_data_lba],eax
    mov [fat_total],r13d
    mov ecx,eax
    mov eax,r13d
    sub eax,ecx
    xor edx,edx
    div dword [fat_spc]
    mov [fat_clusters],eax
    cmp eax,4085
    jb .nofs                            ; FAT12
    cmp eax,65525
    jb .fat16
    cmp eax,0x0FFFFFF5
    jae .nofs
    cmp word [rbx+17],0                 ; FAT32: no fixed root directory,
    jne .nofs
    test byte [rbx+40],0x80             ; every FAT kept the same,
    jnz .nofs
    cmp word [rbx+42],0                 ; version 0
    jne .nofs
    mov byte [fat_type],32
    mov ecx,[rbx+44]
    cmp ecx,2
    jb .nofs
    lea edx,[rax+2]
    cmp ecx,edx
    jae .nofs
    mov [fat_root_clus],ecx
    movzx ecx,word [rbx+48]             ; BPB_FSInfo: usable only inside reserved sectors [1, BPB_RsvdSecCnt)
    cmp cx,0xFFFF
    je .no_fsinfo
    cmp ecx,1
    jb .no_fsinfo
    cmp ecx,[fat_fat_lba]
    jb .fsinfo_ok
.no_fsinfo:
    xor ecx,ecx
.fsinfo_ok:
    mov [fat_fsinfo],ecx
    mov ecx,7                           ; 128 entries in a sector
    jmp .cover
.fat16:
    cmp word [rbx+17],0
    je .nofs
    cmp word [rbx+22],0
    je .nofs
    mov byte [fat_type],16
    mov dword [fat_root_clus],0
    mov dword [fat_fsinfo],0
    mov ecx,8
.cover:
    mov edx,[fat_fatsz]                 ; the FAT has an entry for every cluster
    shl rdx,cl
    add eax,2
    cmp rdx,rax
    jb .nofs
    mov dword [fat_hint],2
    mov eax,[fat_fsinfo]
    test eax,eax
    jz .mounted
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_rd
    jnz .out
    call fat_fsinfo_is
    jne .mounted
    mov eax,[fat_bounce+492]            ; where the last free cluster was found
    mov [fat_hint],eax                  ; (fat_alloc does not trust it)
.mounted:
    mov byte [fat_ok],1
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret
.nofs:
    mov eax,FAT_E_NOFS
    jmp .out

; ZF = 1: fat_bounce holds an FSInfo sector
fat_fsinfo_is:
    cmp dword [fat_bounce],0x41615252
    jne .ret
    cmp dword [fat_bounce+484],0x61417272
    jne .ret
    cmp dword [fat_bounce+508],0xAA550000
.ret:
    ret

; fat_fsinfo_sync() -> eax, ZF: FSInfo's free count and hint brought up to date
fat_fsinfo_sync:
    cmp dword [fat_delta],0
    je .ok
    mov eax,[fat_fsinfo]
    test eax,eax
    jz .done
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_rd
    jnz .ret
    call fat_fsinfo_is
    jne .done
    mov eax,[fat_bounce+488]
    cmp eax,[fat_clusters]
    ja .unknown                         ; not known, or not possible: not known
    add eax,[fat_delta]
    cmp eax,[fat_clusters]
    jbe .count
.unknown:
    mov eax,-1
.count:
    mov [fat_bounce+488],eax
    mov eax,[fat_hint]
    mov [fat_bounce+492],eax
    mov eax,[fat_fsinfo]
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_wr
    jnz .ret
.done:
    mov dword [fat_delta],0
.ok:
    xor eax,eax
.ret:
    ret

; ----------------------------------------------------------------------------
; The FAT. One sector of it is held; a changed one is written to every FAT
; before another is read, and by fat_fflush.
; ----------------------------------------------------------------------------
; fat_fflush() -> eax, ZF
fat_fflush:
    xor eax,eax
    cmp byte [fat_fsec_dirty],0
    je .ret
    push rbx
    mov byte [fat_fsec_dirty],0
    xor ebx,ebx
.copy:
    mov eax,[fat_fatsz]
    imul eax,ebx
    add eax,[fat_fat_lba]
    add eax,[fat_fsec_no]
    mov ecx,1
    lea rdi,[fat_fsec]
    call fat_wr
    jnz .fail
    mov eax,[fat_sdelta]                ; on the disk: its clusters count
    add [fat_delta],eax
    mov dword [fat_sdelta],0
    inc ebx
    cmp ebx,[fat_nfats]
    jb .copy
    xor eax,eax
    jmp .out
.fail:                                  ; what was to be written is given up: the sector is
    mov dword [fat_fsec_no],-1          ; read again, or a later call would write it after all
    mov dword [fat_sdelta],0
    test eax,eax
.out:
    pop rbx
.ret:
    ret

; fat_fent(eax = cluster) -> eax, ZF; rsi = its entry
fat_fent:
    push rbx
    cmp eax,2
    jb .bad
    mov ecx,[fat_clusters]
    add ecx,2
    cmp eax,ecx
    jae .bad
    mov ebx,eax
    shl ebx,1
    cmp byte [fat_type],16
    je .offset
    shl ebx,1
.offset:
    mov eax,ebx
    shr eax,9
    cmp eax,[fat_fsec_no]
    je .held
    push rax
    call fat_fflush
    pop rcx
    jnz .out
    mov dword [fat_fsec_no],-1
    push rcx
    mov eax,[fat_fat_lba]
    add eax,ecx
    mov ecx,1
    lea rdi,[fat_fsec]
    call fat_rd
    pop rcx
    jnz .out
    mov [fat_fsec_no],ecx
.held:
    and ebx,511
    lea rsi,[fat_fsec]
    add rsi,rbx
    xor eax,eax
.out:
    pop rbx
    ret
.bad:
    mov eax,FAT_E_CORRUPT
    test eax,eax
    jmp .out

; fat_get(eax = cluster) -> eax, ZF; edx = its entry: 0 free, FAT_EOC the last
; of its chain, else the next (which may be no cluster)
fat_get:
    call fat_fent
    jnz .ret
    cmp byte [fat_type],16
    je .fat16
    mov edx,[rsi]
    and edx,0x0FFFFFFF
    cmp edx,0x0FFFFFF8
    jb .ok
    mov edx,FAT_EOC
    jmp .ok
.fat16:
    movzx edx,word [rsi]
    cmp edx,0xFFF8
    jb .ok
    mov edx,FAT_EOC
.ok:
    xor eax,eax
.ret:
    ret

; fat_set(eax = cluster, edx = entry) -> eax, ZF
fat_set:
    push rdx
    call fat_fent
    pop rdx
    jnz .ret
    cmp byte [fat_type],16
    je .fat16
    mov ecx,[rsi]                       ; the top four bits are not part of the entry
    and ecx,0xF0000000
    and edx,0x0FFFFFFF
    or edx,ecx
    mov [rsi],edx
    jmp .ok
.fat16:
    mov [rsi],dx
.ok:
    mov byte [fat_fsec_dirty],1
    xor eax,eax
.ret:
    ret

; fat_next(eax = cluster) -> eax, ZF; edx = the next of its chain, 0 = it is the last
fat_next:
    call fat_get
    jnz .ret
    cmp edx,FAT_EOC
    je .last
    cmp edx,2
    jb .bad
    mov ecx,[fat_clusters]
    add ecx,2
    cmp edx,ecx
    jae .bad
    xor eax,eax
    ret
.last:
    xor edx,edx
    xor eax,eax
    ret
.bad:
    mov eax,FAT_E_CORRUPT
    test eax,eax
.ret:
    ret

; fat_alloc(eax = the cluster it follows, 0 = none) -> eax, ZF; edx = a free
; cluster, now the last of a chain
fat_alloc:
    push rbx
    push r12
    push r13
    mov r12d,eax
    mov ebx,[fat_hint]
    mov r13d,[fat_clusters]
.scan:
    cmp ebx,2
    jb .wrap
    mov ecx,[fat_clusters]
    add ecx,2
    cmp ebx,ecx
    jb .look
.wrap:
    mov ebx,2
.look:
    mov eax,ebx
    call fat_get
    jnz .out
    test edx,edx
    jz .found
    inc ebx
    dec r13d
    jnz .scan
    mov eax,FAT_E_FULL
    test eax,eax
    jmp .out
.found:
    mov eax,ebx
    mov edx,FAT_EOC
    call fat_set
    jnz .out
    test r12d,r12d
    jz .taken
    mov eax,r12d
    mov edx,ebx
    call fat_set
    jnz .out
.taken:
    lea eax,[rbx+1]
    mov [fat_hint],eax
    dec dword [fat_sdelta]
    mov edx,ebx
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; fat_chain_len(eax = first cluster) -> eax, ZF; edx = clusters in use before the first free/non-cluster
; Used before replacing a file so reclaiming the old chain never walks into a newly allocated one.
; Uses Brent's cycle detection so a cyclic chain stops in O(mu + lambda) FAT reads instead of fat_clusters.
fat_chain_len:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebx,eax                         ; current cluster (hare)
    mov ebp,eax                         ; saved cluster (tortoise)
    mov r12d,[fat_clusters]
    xor r13d,r13d                       ; count
    mov r14d,1                          ; Brent power (1, 2, 4, ...)
    xor r15d,r15d                       ; steps since last tortoise teleport
.cluster:
    cmp ebx,2
    jb .done
    mov ecx,[fat_clusters]
    add ecx,2
    cmp ebx,ecx
    jae .done
    mov eax,ebx
    call fat_get
    jnz .out
    test edx,edx
    jz .done
    inc r13d
    mov ebx,edx
    cmp ebx,ebp                         ; cycle detected: every unique cluster in the loop is counted
    je .done
    inc r15d
    cmp r15d,r14d
    jne .next
    mov ebp,ebx
    shl r14d,1
    xor r15d,r15d
.next:
    dec r12d
    jnz .cluster
.done:
    xor eax,eax
    mov edx,r13d
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; fat_free_chain(eax = first cluster, or what a directory entry holds) -> eax, ZF
; fat_free_chain_n(eax = first cluster, edx = at most this many clusters) -> eax, ZF
; Ends at the first thing that is no cluster in use, or when the limit runs out.
fat_free_chain:
    mov edx,[fat_clusters]
fat_free_chain_n:
    push rbx
    push r12
    mov ebx,eax
    mov r12d,edx
    test r12d,r12d
    jz .done
.cluster:
    cmp ebx,2
    jb .done
    mov ecx,[fat_clusters]
    add ecx,2
    cmp ebx,ecx
    jae .done
    mov eax,ebx
    call fat_get
    jnz .out
    test edx,edx
    jz .done
    push rdx
    mov eax,ebx
    xor edx,edx
    call fat_set
    pop rdx
    jnz .out
    inc dword [fat_sdelta]
    mov ebx,edx
    dec r12d
    jnz .cluster
.done:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; fat_csec(eax = cluster) -> eax = its first sector
fat_csec:
    sub eax,2
    imul eax,[fat_spc]
    add eax,[fat_data_lba]
    ret

; fat_zero_cluster(eax = cluster) -> eax, ZF; fat_bounce is zeros afterwards
fat_zero_cluster:
    push rbx
    push r12
    call fat_csec
    mov ebx,eax
    lea rdi,[fat_bounce]
    xor eax,eax
    mov ecx,64
    rep stosq
    mov dword [fat_dsec_lba],-1
    mov r12d,[fat_spc]
.sector:
    mov eax,ebx
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_wr
    jnz .out
    inc ebx
    dec r12d
    jnz .sector
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Directories
; ----------------------------------------------------------------------------
; fat_dir_sec(eax = which sector of the directory) -> eax, ZF: 0 and fat_dsec
; holds it, FAT_X_END when the directory is shorter, or an error
fat_dir_sec:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,eax
    cmp ebx,FAT_DIR_MAX_SECS
    jae .end
    mov r12d,[fat_dir]
    test r12d,r12d
    jnz .chain
    cmp byte [fat_type],16
    jne .root32
    cmp ebx,[fat_root_secs]
    jae .end
    mov eax,[fat_root_lba]
    add eax,ebx
    jmp .load
.root32:
    mov r12d,[fat_root_clus]
.chain:
    mov eax,ebx
    xor edx,edx
    div dword [fat_spc]
    mov r13d,edx                        ; sector within the cluster
    mov r14d,eax                        ; which cluster of the chain
    mov r15d,r12d                       ; walk from the start, or from where the last walk got to
    xor ebx,ebx
    cmp r12d,[fat_dc_start]
    jne .walk
    cmp r14d,[fat_dc_idx]
    jb .walk
    mov ebx,[fat_dc_idx]
    mov r15d,[fat_dc_clus]
.walk:
    cmp ebx,r14d
    jae .there
    mov eax,r15d
    call fat_next
    jnz .out
    test edx,edx
    jz .end
    mov r15d,edx
    inc ebx
    jmp .walk
.there:
    mov [fat_dc_start],r12d
    mov [fat_dc_idx],ebx
    mov [fat_dc_clus],r15d
    mov eax,r15d
    call fat_csec
    add eax,r13d
.load:
    cmp eax,[fat_dsec_lba]
    je .ok
    push rax
    mov ecx,1
    lea rdi,[fat_dsec]
    call fat_rd
    pop rcx
    jnz .out
    mov [fat_dsec_lba],ecx
.ok:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.end:
    mov eax,FAT_X_END
    test eax,eax
    jmp .out

; fat_dir_ent(eax = which entry) -> eax, ZF; rsi = the entry, in fat_dsec.
; The entry is known to be there: a directory too short for it is corrupt.
fat_dir_ent:
    push rbx
    mov ebx,eax
    shr eax,4
    call fat_dir_sec
    jz .have
    cmp eax,FAT_X_END
    jne .out
    mov eax,FAT_E_CORRUPT
    test eax,eax
    jmp .out
.have:
    and ebx,15
    shl ebx,5
    lea rsi,[fat_dsec]
    add rsi,rbx
    xor eax,eax
.out:
    pop rbx
    ret

; fat_dsec_write() -> eax, ZF: fat_dsec back to where it came from
fat_dsec_write:
    mov eax,[fat_dsec_lba]
    mov ecx,1
    lea rdi,[fat_dsec]
    jmp fat_wr

; fat_dir_find() -> eax, ZF: looks for fat_name11 in the directory.
; 0: rsi = the entry (in fat_dsec), fat_found_idx its number.
; FAT_E_NOTFOUND: fat_free_idx = the first entry free to take (-1: none; with
; fat_free_end when it is the one that ends the directory), fat_dir_ents =
; how many entries were passed.
fat_dir_find:
    push rbx
    push r12
    mov dword [fat_free_idx],-1
    mov byte [fat_free_end],0
    xor ebx,ebx
.sector:
    mov eax,ebx
    shr eax,4
    call fat_dir_sec
    jz .have
    cmp eax,FAT_X_END
    jne .out
    jmp .none
.have:
    lea r12,[fat_dsec]
.entry:
    mov al,[r12]
    test al,al
    jz .end_mark
    cmp al,0xE5
    je .free
    test byte [r12+11],0x08
    jnz .next                           ; the volume's label, or part of a long name
    lea rsi,[fat_name11]
    mov rdi,r12
    mov ecx,11
    repe cmpsb
    jne .next
    mov [fat_found_idx],ebx
    mov rsi,r12
    xor eax,eax
    jmp .out
.free:
    cmp dword [fat_free_idx],-1
    jne .next
    mov [fat_free_idx],ebx
.next:
    add r12,32
    inc ebx
    test ebx,15
    jnz .entry
    jmp .sector
.end_mark:
    cmp dword [fat_free_idx],-1
    jne .none
    mov [fat_free_idx],ebx
    mov byte [fat_free_end],1
.none:
    mov [fat_dir_ents],ebx
    mov eax,FAT_E_NOTFOUND
    test eax,eax
.out:
    pop r12
    pop rbx
    ret

; fat_dir_add() -> eax, ZF: fat_newent into the directory, where the
; fat_dir_find just before (which did not find the name) saw room, or into a
; new cluster.
fat_dir_add:
    push rbx
    push r12
    mov ebx,[fat_free_idx]
    cmp ebx,-1
    jne .slot
    mov ebx,[fat_dir_ents]              ; every entry is taken: one more cluster
    cmp ebx,FAT_DIR_MAX_SECS*16
    jae .full
    mov r12d,[fat_dir]
    test r12d,r12d
    jnz .last
    cmp byte [fat_type],16
    je .full                            ; the FAT16 root directory is as long as it is
    mov r12d,[fat_root_clus]
.last:                                  ; (fat_dir_find reached the end, so there is one)
    mov eax,r12d
    call fat_next
    jnz .out
    test edx,edx
    jz .grow
    mov r12d,edx
    jmp .last
.grow:
    xor eax,eax
    call fat_alloc
    jnz .out
    push rdx
    mov eax,edx
    call fat_zero_cluster               ; empty before the directory has it
    jnz .grow_pop
    call fat_sync                       ; zeroed cluster durable before linking into dir chain
.grow_pop:
    pop rdx
    jnz .out
    mov eax,r12d
    call fat_set
    jnz .out
    call fat_fflush
    jnz .out
    call fat_sync                       ; dir chain extension durable before writing entry into it
    jnz .out
    mov byte [fat_free_end],0
.slot:
    cmp byte [fat_free_end],0
    je .put
    lea eax,[rbx+1]                     ; it was the entry that ends the directory: now the
    shr eax,4                           ; one after it is, if there is one, and must say so
    call fat_dir_sec                    ; before this one is written
    jz .end_mark
    cmp eax,FAT_X_END
    jne .out
    jmp .put
.end_mark:
    lea eax,[rbx+1]
    and eax,15
    shl eax,5
    lea rsi,[fat_dsec]
    add rsi,rax
    cmp byte [rsi],0
    je .put
    mov byte [rsi],0
    call fat_dsec_write
    jnz .out
    call fat_sync                       ; trailing end-of-dir sentinel durable before overwriting old one
    jnz .out
.put:
    mov eax,ebx
    call fat_dir_ent
    jnz .out
    mov rdi,rsi
    lea rsi,[fat_newent]
    mov ecx,32
    rep movsb
    call fat_dsec_write
.out:
    pop r12
    pop rbx
    ret
.full:
    mov eax,FAT_E_DIRFULL
    test eax,eax
    jmp .out

; fat_ent_clus(rsi = entry) -> eax = the first cluster it names
fat_ent_clus:
    movzx eax,word [rsi+26]
    movzx ecx,word [rsi+20]
    shl ecx,16
    or eax,ecx
    ret

; fat_ent_set(rdi = entry, edx = first cluster): that, and written now. Keeps rdi.
fat_ent_set:
    mov [rdi+26],dx
    shr edx,16
    mov [rdi+20],dx
    mov eax,[fat_stamp]
    test eax,eax
    jnz .stamp
    mov eax,FAT_STAMP_DEFAULT
.stamp:
    mov [rdi+22],eax
    ret

; fat_mkent(al = attributes, edx = first cluster, ecx = size): fat_newent for fat_name11
fat_mkent:
    push rax
    push rcx
    lea rdi,[fat_newent]
    lea rsi,[fat_name11]
    mov ecx,11
    rep movsb
    xor eax,eax
    mov ecx,21
    rep stosb
    pop rcx
    pop rax
    lea rdi,[fat_newent]
    mov [rdi+11],al
    mov [rdi+28],ecx
    jmp fat_ent_set

; fat_name(rsi = name) -> eax, ZF: fat_name11
fat_name:
    lea rdi,[fat_name11]
    mov ecx,11
    mov al,' '
    rep stosb
    lea rdi,[fat_name11]
    xor ecx,ecx                         ; characters in this part
    mov edx,8                           ; and how many it takes
    xor r8d,r8d                         ; 1: after the dot
.char:
    lodsb
    test al,al
    jz .end
    cmp al,'.'
    je .dot
    cmp ecx,edx
    jae .bad
    cmp al,'a'
    jb .upper
    cmp al,'z'
    ja .upper
    sub al,32
.upper:
    cmp al,'_'
    je .take
    cmp al,'-'
    je .take
    cmp al,'~'
    je .take
    cmp al,'0'
    jb .bad
    cmp al,'9'
    jbe .take
    cmp al,'A'
    jb .bad
    cmp al,'Z'
    ja .bad
.take:
    stosb
    inc ecx
    jmp .char
.dot:
    test r8d,r8d
    jnz .bad
    test ecx,ecx
    jz .bad
    inc r8d
    lea rdi,[fat_name11]
    add rdi,8
    xor ecx,ecx
    mov edx,3
    jmp .char
.end:
    test ecx,ecx                        ; "", "NAME." and ".EXT" are no names
    jz .bad
    xor eax,eax
    ret
.bad:
    mov eax,FAT_E_NAME
    test eax,eax
    ret

; fat_begin() -> eax, ZF: every call starts here. Keeps rsi, rdi, rcx, rdx.
fat_begin:
    mov dword [fat_dsec_lba],-1         ; a call that failed may have left it changed
    xor eax,eax
    cmp byte [fat_ok],1
    je .ret
    mov eax,FAT_E_NOTMOUNTED
    test eax,eax
.ret:
    ret

; fat_sync() -> eax, ZF: checked durability barrier via msc_flush
fat_sync:
    call msc_flush
    test eax,eax
    jz .ret
    mov eax,FAT_E_IO
    test eax,eax
.ret:
    ret

; fat_end(edi = how the call went) -> eax: that, or what then went wrong
; writing out the FAT and FSInfo
fat_end:
    push rbx
    mov ebx,edi
    call fat_fflush
    jz .fsinfo
    mov ebx,eax
.fsinfo:
    call fat_fsinfo_sync
    jz .flush
    mov ebx,eax
.flush:
    call msc_flush                      ; the drive could not say it is safe: neither can this
    test eax,eax
    jz .out
    test ebx,ebx
    jnz .out
    mov ebx,FAT_E_IO
.out:
    mov eax,ebx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fat_cd(rsi = name or 0, edi = 1 make it if missing) -> eax
; ----------------------------------------------------------------------------
fat_cd:
    push rbx
    push r12
    mov r12d,edi
    call fat_begin
    jnz .ret
    mov dword [fat_dir],0
    test rsi,rsi
    jz .ret
    cmp byte [rsi],0
    je .ret
    call fat_name
    jnz .ret
    call fat_dir_find
    jz .found
    cmp eax,FAT_E_NOTFOUND
    jne .ret
    test r12d,r12d
    jz .ret
    xor eax,eax
    call fat_alloc
    jnz .end
    mov ebx,edx
    mov eax,ebx
    call fat_zero_cluster
    jnz .undo
    lea rdi,[fat_bounce]                ; its first two entries: itself, and the root
    mov rax,'.       '
    mov [rdi],rax
    mov dword [rdi+8],0x10202020
    mov edx,ebx
    call fat_ent_set
    add rdi,32
    mov rax,'..      '
    mov [rdi],rax
    mov dword [rdi+8],0x10202020
    xor edx,edx
    call fat_ent_set
    mov eax,ebx
    call fat_csec
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_wr
    jnz .undo
    call fat_fflush
    jnz .undo
    call fat_sync                       ; '.'/'..' and cluster EOC durable before publishing dir entry
    jnz .undo
    mov al,0x10
    mov edx,ebx
    xor ecx,ecx
    call fat_mkent
    call fat_dir_add
    jnz .undo
    jmp .end
.undo:
    cmp eax,FAT_E_IO                    ; did a write that failed reach the disk? Not known:
    je .end                             ; nothing is taken back
    cmp eax,FAT_E_WP
    je .end
    push rax
    mov eax,ebx
    call fat_free_chain
    pop rax
.end:
    mov edi,eax
    call fat_end
    test eax,eax                        ; publish the new working dir only after fat_end succeeds
    jnz .ret
    mov [fat_dir],ebx
.ret:
    pop r12
    pop rbx
    ret
.found:
    test byte [rsi+11],0x10
    jz .type
    call fat_ent_clus
    cmp eax,2
    jb .corrupt
    mov ecx,[fat_clusters]
    add ecx,2
    cmp eax,ecx
    jae .corrupt
    mov [fat_dir],eax
    xor eax,eax
    jmp .ret
.type:
    mov eax,FAT_E_TYPE
    jmp .ret
.corrupt:
    mov eax,FAT_E_CORRUPT
    jmp .ret

; ----------------------------------------------------------------------------
; fat_write(rsi = name, rdi = from, edx = bytes) -> eax
; ----------------------------------------------------------------------------
fat_write:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,edx
    call fat_begin
    jnz .ret
    call fat_name
    jnz .ret
    mov r14d,-1                         ; the entry it has now, -1 = it is new
    call fat_dir_find
    jnz .missing
    test byte [rsi+11],0x19             ; read-only, the label, a directory
    jnz .type
    mov r14d,[fat_found_idx]
    call fat_ent_clus
    mov [fat_old_clus],eax
    call fat_chain_len
    jnz .ret
    mov [fat_old_len],edx
    jmp .chain
.missing:
    cmp eax,FAT_E_NOTFOUND
    jne .ret
.chain:
    xor ebx,ebx                         ; the new chain's first cluster
    xor ebp,ebp                         ; and its last so far
    mov r15d,r13d                       ; bytes still to write
.cluster:
    test r15d,r15d
    jz .written
    mov eax,ebp
    call fat_alloc
    jnz .undo
    mov ebp,edx
    test ebx,ebx
    jnz .data
    mov ebx,edx
.data:
    mov eax,ebp
    call fat_csec
    mov [fat_io_sec],eax
    mov eax,[fat_spc]
    mov [fat_io_left],eax
    mov ecx,r15d                        ; the whole sectors, straight from the caller
    shr ecx,9
    cmp ecx,eax
    jbe .whole
    mov ecx,eax
.whole:
    test ecx,ecx
    jz .tail
    push rcx
    mov eax,[fat_io_sec]
    mov rdi,r12
    call fat_wr
    pop rcx
    jnz .undo
    add [fat_io_sec],ecx
    sub [fat_io_left],ecx
    shl ecx,9
    add r12,rcx
    sub r15d,ecx
.tail:
    cmp dword [fat_io_left],0
    je .cluster
    test r15d,r15d
    jz .written
    lea rdi,[fat_bounce]                ; the last, partial sector, filled up with zeros
    mov rsi,r12
    mov ecx,r15d
    rep movsb
    mov ecx,512
    sub ecx,r15d
    xor eax,eax
    rep stosb
    mov eax,[fat_io_sec]
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_wr
    jnz .undo
.written:
    call fat_fflush
    jnz .undo
    call fat_sync                       ; file data + new FAT chain durable before publishing dir entry
    jnz .undo
    cmp r14d,-1
    je .new
    mov eax,r14d                        ; the entry names the new chain; then the old one goes
    call fat_dir_ent
    jnz .undo
    mov rdi,rsi
    mov [rdi+28],r13d
    mov edx,ebx
    call fat_ent_set
    call fat_dsec_write
    jnz .end
    call fat_sync                       ; updated dir entry durable before reclaiming old chain
    jnz .end
    mov eax,[fat_old_clus]
    mov edx,[fat_old_len]
    call fat_free_chain_n
    jmp .end
.new:
    mov al,0x20
    mov edx,ebx
    mov ecx,r13d
    call fat_mkent
    call fat_dir_add
    jz .end
.undo:
    cmp eax,FAT_E_IO                    ; as in fat_cd
    je .end
    cmp eax,FAT_E_WP
    je .end
    push rax
    mov eax,ebx
    call fat_free_chain
    pop rax
.end:
    mov edi,eax
    call fat_end
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.type:
    mov eax,FAT_E_TYPE
    jmp .ret

; ----------------------------------------------------------------------------
; fat_read(rsi = name, rdi = to, edx = room) -> eax, edx = the file's size
; ----------------------------------------------------------------------------
fat_read:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,edx
    xor r14d,r14d
    call fat_begin
    jnz .ret
    call fat_name
    jnz .ret
    call fat_dir_find
    jnz .ret
    test byte [rsi+11],0x18
    jnz .type
    mov r14d,[rsi+28]
    cmp r14d,r13d
    ja .big
    call fat_ent_clus
    mov ebx,eax
    mov r15d,r14d                       ; bytes still to read
.cluster:
    test r15d,r15d
    jz .ok
    cmp ebx,2                           ; a cluster is needed, and this is to be one
    jb .corrupt
    mov ecx,[fat_clusters]
    add ecx,2
    cmp ebx,ecx
    jae .corrupt
    mov eax,ebx
    call fat_csec
    mov [fat_io_sec],eax
    mov eax,[fat_spc]
    mov [fat_io_left],eax
    mov ecx,r15d
    shr ecx,9
    cmp ecx,eax
    jbe .whole
    mov ecx,eax
.whole:
    test ecx,ecx
    jz .tail
    push rcx
    mov eax,[fat_io_sec]
    mov rdi,r12
    call fat_rd
    pop rcx
    jnz .fail
    add [fat_io_sec],ecx
    sub [fat_io_left],ecx
    shl ecx,9
    add r12,rcx
    sub r15d,ecx
.tail:
    test r15d,r15d
    jz .ok
    cmp dword [fat_io_left],0
    je .next
    mov eax,[fat_io_sec]                ; the last, partial sector
    mov ecx,1
    lea rdi,[fat_bounce]
    call fat_rd
    jnz .fail
    lea rsi,[fat_bounce]
    mov rdi,r12
    mov ecx,r15d
    rep movsb
    jmp .ok
.next:
    mov eax,ebx
    call fat_next
    jnz .fail
    mov ebx,edx
    jmp .cluster
.ok:
    xor eax,eax
.ret:
    mov edx,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    xor r14d,r14d
    jmp .ret
.corrupt:
    xor r14d,r14d
    mov eax,FAT_E_CORRUPT
    jmp .ret
.type:
    mov eax,FAT_E_TYPE
    jmp .ret
.big:
    mov eax,FAT_E_BIG
    jmp .ret

; ----------------------------------------------------------------------------
; fat_delete(rsi = name) -> eax
; ----------------------------------------------------------------------------
fat_delete:
    push rbx
    push r12
    push r13
    call fat_begin
    jnz .ret
    call fat_name
    jnz .ret
    call fat_dir_find
    jnz .ret
    test byte [rsi+11],0x19
    jnz .type
    call fat_ent_clus
    mov ebx,eax
    mov r12d,[fat_found_idx]
    mov byte [rsi],0xE5
    mov r13d,1                          ; fat_dsec holds a change that is not written yet
.long:                                  ; the entries of its long name, which come before it,
    test r12d,r12d                      ; go in the same write when they are in the same sector
    jz .last
    test r12d,15
    jnz .before
    call fat_dsec_write                 ; the one before is in the sector before
    jnz .end
    xor r13d,r13d
.before:
    dec r12d
    mov eax,r12d
    call fat_dir_ent
    jnz .end
    cmp byte [rsi],0xE5
    je .last
    mov al,[rsi+11]
    and al,0x3F
    cmp al,0x0F
    jne .last
    mov byte [rsi],0xE5
    mov r13d,1
    jmp .long
.last:
    test r13d,r13d
    jz .chain
    call fat_dsec_write
    jnz .end
.chain:
    call fat_sync                       ; tombstone dir entry durable before freeing file clusters
    jnz .end
    mov eax,ebx
    call fat_free_chain
.end:
    mov edi,eax
    call fat_end
.ret:
    pop r13
    pop r12
    pop rbx
    ret
.type:
    mov eax,FAT_E_TYPE
    jmp .ret

; ----------------------------------------------------------------------------
; fat_list(rdi = to, ecx = room in records, esi = files to pass over first)
;   -> eax, edx = records
; ----------------------------------------------------------------------------
fat_list:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,ecx
    mov ebp,esi
    xor r14d,r14d                       ; records written
    call fat_begin
    jnz .ret
    xor ebx,ebx
.sector:
    mov eax,ebx
    shr eax,4
    call fat_dir_sec
    jz .have
    cmp eax,FAT_X_END
    jne .ret
    jmp .ok
.have:
    lea r15,[fat_dsec]
.entry:
    mov al,[r15]
    test al,al
    jz .ok
    cmp al,0xE5
    je .next
    test byte [r15+11],0x18             ; a directory, the label, part of a long name
    jnz .next
    test ebp,ebp
    jz .record
    dec ebp
    jmp .next
.record:
    cmp r14d,r13d
    jae .ok                             ; no more room
    mov rdi,r12
    xor eax,eax
    stosq
    stosq
    mov rdi,r12
    mov rsi,r15
    mov ecx,8
.base:
    lodsb
    cmp al,' '
    je .ext
    stosb
    dec ecx
    jnz .base
.ext:
    cmp byte [r15+8],' '
    je .size
    mov al,'.'
    stosb
    lea rsi,[r15+8]
    mov ecx,3
.ext_char:
    lodsb
    cmp al,' '
    je .size
    stosb
    dec ecx
    jnz .ext_char
.size:
    mov eax,[r15+28]
    mov [r12+12],eax
    add r12,16
    inc r14d
.next:
    add r15,32
    inc ebx
    test ebx,15
    jnz .entry
    jmp .sector
.ok:
    xor eax,eax
.ret:
    mov edx,r14d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fat_err_text(eax = FAT_E_*) -> rsi = a sentence
; ----------------------------------------------------------------------------
fat_err_text:
    lea rsi,[k_fat_e_nofs]
    cmp eax,FAT_E_NOFS
    je .ret
    lea rsi,[k_fat_e_corrupt]
    cmp eax,FAT_E_CORRUPT
    je .ret
    lea rsi,[k_fat_e_notfound]
    cmp eax,FAT_E_NOTFOUND
    je .ret
    lea rsi,[k_fat_e_full]
    cmp eax,FAT_E_FULL
    je .ret
    lea rsi,[k_fat_e_name]
    cmp eax,FAT_E_NAME
    je .ret
    lea rsi,[k_fat_e_big]
    cmp eax,FAT_E_BIG
    je .ret
    lea rsi,[k_fat_e_type]
    cmp eax,FAT_E_TYPE
    je .ret
    lea rsi,[k_fat_e_dirfull]
    cmp eax,FAT_E_DIRFULL
    je .ret
    lea rsi,[k_fat_e_wp]
    cmp eax,FAT_E_WP
    je .ret
    lea rsi,[k_fat_e_notmounted]
    cmp eax,FAT_E_NOTMOUNTED
    je .ret
    lea rsi,[k_fat_e_io]
.ret:
    ret

k_fat_e_io:         db `the drive did not read or write`,0
k_fat_e_nofs:       db `the boot partition is not a FAT16 or FAT32 volume this system can use`,0
k_fat_e_corrupt:    db `the file system on the boot partition is damaged`,0
k_fat_e_notfound:   db `no such file`,0
k_fat_e_full:       db `the boot partition is full`,0
k_fat_e_name:       db `not a file name: 8 characters, a dot and 3 at most, of A-Z 0-9 _ - ~`,0
k_fat_e_big:        db `the file is too large`,0
k_fat_e_type:       db `that name is a directory, or the file is read-only`,0
k_fat_e_dirfull:    db `the directory is full`,0
k_fat_e_wp:         db `the drive is write-protected`,0
k_fat_e_notmounted: db `no file system is in use on the boot drive`,0
