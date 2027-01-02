; ============================================================================
; fat32.asm - find where a file in a FAT32 root directory lives on the disk
;
; Read only: nothing here writes, and it never changes a FAT or a directory. A
; caller that wants to store data writes into the sectors of a file that already
; exists, at its existing size, so no filesystem structure has to change.
;
; The volume is the whole disk, or a FAT32 primary partition of an MBR: each is searched in
; table order until one has the file (no logical partitions, no GPT).
; 512-byte sectors, 8.3 names in the root directory only. See README.md.
;
; The disk is read through the caller's function, one sector at a time:
;   int rd(uint64 ctx, uint64 lba, uint32 count, void *buf)    0 = ok
;
; API (System V, callee-saved rbx rbp r12-r15 preserved). There is no global state:
; calls with different workspaces are independent.
;   int fat32_find(rd /*rdi*/, uint64 ctx /*rsi*/, const char name[11] /*rdx*/,
;                  struct fat32_file *out /*rcx*/, void *work /*r8*/)
;       name is as in a directory entry: "TLOG1   BIN". work is FAT32_WORK_SIZE bytes
;       of scratch, 8-byte aligned, needed only during the call. Returns (fat32.inc):
;         0 found   4 found, but marked read-only
;         1 no FAT32 volume   2 no such file   -1 read error
;         3 unusable: damaged or looping chain, chain that shares sectors with the root
;           directory, FAT copies that disagree, or more than FAT32_MAXEXT fragments
;       out is valid after 0 and 4, and empty otherwise.
;   uint64 fat32_map(const struct fat32_file *f /*rdi*/, uint64 n /*rsi*/)
;       where sector n of the file is: rax = LBA, edx = sectors contiguous from
;       there; rax = 0 if n is past the last whole sector of the file
;
; struct fat32_file: u64 whole sectors, u32 extents, u32 0,
;                    then FAT32_MAXEXT x { u32 lba, u32 sectors }
; Every extent lies in the data area of the volume, inside its partition, and no two
; extents overlap.
; ============================================================================

bits 64
default rel

%include "fat32.inc"

global fat32_find
global fat32_map

; the workspace, addressed through rbp
%define W_RD            0               ; qword: the caller's read function
%define W_CTX           8               ; qword: and its first argument
%define W_VOL           16              ; qword: first sector of the volume
%define W_FAT           24              ; qword: first sector of the active FAT
%define W_FAT2          32              ; qword: first sector of its mirror, 0 = none
%define W_DATA          40              ; qword: sector of cluster 2
%define W_FATLBA        48              ; qword: 1 + index of the cached FAT sector, 0 = none
%define W_LIMIT         56              ; qword: sectors the volume may occupy
%define W_SPC           64              ; dword: sectors per cluster
%define W_ROOT          68              ; dword: first cluster of the root directory
%define W_MAXCLUS       72              ; dword: last valid cluster number
%define W_PART          76              ; dword: next MBR entry, -1 = not looked yet
%define W_RESULT        80              ; dword: result if no volume has the file
%define W_LEFT          84              ; dword: root directory clusters still allowed
%define W_ATTR          88              ; dword: attributes of the file found
%define W_SEC           96              ; 512: boot / directory sector
%define W_FATSEC        608             ; 512: cached FAT sector
%define W_FAT2SEC       1120            ; 512: the same sector of the mirror
%define W_MBR           1632            ; 64: the partition table
%if W_MBR + 64 != FAT32_WORK_SIZE
%error FAT32_WORK_SIZE does not match the workspace layout
%endif

%define EOC             0x0FFFFFF8      ; a FAT entry from here up ends a chain

section .text

; rdsec: rax = lba, rdi = buffer -> eax 0 ok
rdsec:
    push    rbx
    mov     rsi, rax
    mov     rcx, rdi
    mov     rdi, [rbp + W_CTX]
    mov     edx, 1
    mov     rbx, rsp
    and     rsp, -16
    call    [rbp + W_RD]
    mov     rsp, rbx
    pop     rbx
    ret

; bpb_ok: W_SEC holds sector [W_VOL]. -> eax 0 = a FAT32 volume, geometry set up
bpb_ok:
    lea     rsi, [rbp + W_SEC]
    cmp     word [rsi + 510], 0xAA55
    jne     .no
    cmp     word [rsi + 11], 512        ; bytes per sector
    jne     .no
    movzx   r8d, byte [rsi + 13]        ; sectors per cluster: a power of two
    test    r8d, r8d
    jz      .no
    lea     eax, [r8 - 1]
    test    eax, r8d
    jnz     .no
    movzx   r9d, word [rsi + 14]        ; reserved sectors
    test    r9d, r9d
    jz      .no
    movzx   r10d, byte [rsi + 16]       ; FATs
    cmp     r10d, 1
    jb      .no
    cmp     r10d, 2
    ja      .no
    cmp     word [rsi + 17], 0          ; FAT12/16 root entries
    jne     .no
    cmp     word [rsi + 22], 0          ; FAT12/16 FAT size
    jne     .no
    mov     r11d, [rsi + 36]            ; sectors per FAT
    test    r11d, r11d
    jz      .no
    movzx   eax, word [rsi + 19]        ; total sectors
    test    eax, eax
    jnz     .tot
    mov     eax, [rsi + 32]
.tot:
    cmp     rax, [rbp + W_LIMIT]        ; a volume larger than its partition
    ja      .no
    mov     rcx, r11
    imul    rcx, r10
    add     rcx, r9                     ; reserved + FATs
    cmp     rax, rcx
    jbe     .no
    sub     rax, rcx                    ; data sectors
    mov     rdx, [rbp + W_VOL]
    add     rdx, rcx                    ; first data sector
    mov     rdi, rdx
    add     rdi, rax
    mov     rcx, 0xFFFFFFFF
    cmp     rdi, rcx                    ; all of it addressable with 32 bits
    ja      .no
    mov     [rbp + W_DATA], rdx
    xor     edx, edx
    div     r8                          ; clusters
    test    rax, rax
    jz      .no
    inc     rax                         ; last valid cluster number
    mov     rcx, r11
    shl     rcx, 7                      ; entries one FAT holds
    cmp     rax, rcx
    jae     .no
    cmp     rax, 0x0FFFFFF6
    ja      .no
    mov     [rbp + W_MAXCLUS], eax
    mov     [rbp + W_SPC], r8d
    mov     eax, [rsi + 44]             ; root directory cluster
    cmp     eax, 2
    jb      .no
    cmp     eax, [rbp + W_MAXCLUS]
    ja      .no
    mov     [rbp + W_ROOT], eax
    movzx   eax, word [rsi + 40]        ; extended flags: bit 7 = only one FAT is current
    xor     ecx, ecx
    test    eax, 0x80
    jz      .fat
    mov     ecx, eax
    and     ecx, 15
    cmp     ecx, r10d
    jae     .no
.fat:
    imul    rcx, r11
    add     rcx, r9
    add     rcx, [rbp + W_VOL]
    mov     [rbp + W_FAT], rcx
    mov     qword [rbp + W_FAT2], 0
    test    eax, 0x80
    jnz     .one
    cmp     r10d, 2
    jne     .one
    add     rcx, r11
    mov     [rbp + W_FAT2], rcx
.one:
    mov     qword [rbp + W_FATLBA], 0   ; FAT sector cache empty
    xor     eax, eax
    ret
.no:
    mov     eax, 1
    ret

; next_volume: set up the next FAT32 volume of the disk: the whole disk, or each FAT32
; primary partition in table order. W_PART = -1 before the first call.
;   -> eax 0 ok, 1 no more, -1 read error
next_volume:
    sub     rsp, 8
    cmp     dword [rbp + W_PART], 0
    jge     .part
    mov     qword [rbp + W_VOL], 0
    mov     eax, 0xFFFFFFFF
    mov     [rbp + W_LIMIT], rax
    xor     eax, eax
    lea     rdi, [rbp + W_SEC]
    call    rdsec
    test    eax, eax
    jnz     .err
    mov     dword [rbp + W_PART], 4     ; a whole-disk volume is the only one
    call    bpb_ok
    test    eax, eax
    jz      .ret
    lea     rsi, [rbp + W_SEC]          ; not a volume: a partition table?
    cmp     word [rsi + 510], 0xAA55
    jne     .none
    add     rsi, 446
    lea     rdi, [rbp + W_MBR]
    mov     ecx, 64 / 8
    cld
    rep     movsq
    mov     dword [rbp + W_PART], 0
.part:
    mov     eax, [rbp + W_PART]
    cmp     eax, 4
    jae     .none
    inc     dword [rbp + W_PART]
    shl     eax, 4
    lea     rcx, [rbp + rax + W_MBR]
    cmp     byte [rcx + 4], 0           ; unused entry
    je      .part
    mov     eax, [rcx + 12]             ; size in sectors
    test    eax, eax
    jz      .part
    mov     [rbp + W_LIMIT], rax
    mov     eax, [rcx + 8]              ; first sector
    test    eax, eax
    jz      .part
    mov     [rbp + W_VOL], rax
    lea     rdi, [rbp + W_SEC]
    call    rdsec
    test    eax, eax
    jnz     .err
    call    bpb_ok
    test    eax, eax
    jnz     .part
    jmp     .ret
.none:
    mov     eax, 1
    jmp     .ret
.err:
    mov     eax, -1
.ret:
    add     rsp, 8
    ret

; valid: eax = cluster -> CF clear if 2 <= eax <= maxclus
valid:
    cmp     eax, 2
    jb      .r
    cmp     [rbp + W_MAXCLUS], eax      ; CF set if maxclus < eax
.r: ret

; fat_next: eax = valid cluster -> eax = its FAT entry
;   edx = 0 ok, -1 read error, 1 the two FAT copies disagree about it
fat_next:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, eax
    shr     eax, 7                      ; 128 entries per sector
    mov     r12, rax
    lea     rax, [r12 + 1]
    cmp     rax, [rbp + W_FATLBA]
    je      .have
    mov     qword [rbp + W_FATLBA], 0
    mov     rax, [rbp + W_FAT]
    add     rax, r12
    lea     rdi, [rbp + W_FATSEC]
    call    rdsec
    test    eax, eax
    jnz     .err
    mov     rax, [rbp + W_FAT2]
    test    rax, rax
    jz      .loaded
    add     rax, r12
    lea     rdi, [rbp + W_FAT2SEC]
    call    rdsec
    test    eax, eax
    jnz     .err
.loaded:
    lea     rax, [r12 + 1]
    mov     [rbp + W_FATLBA], rax
.have:
    and     ebx, 127
    mov     eax, [rbp + rbx*4 + W_FATSEC]
    and     eax, 0x0FFFFFFF
    xor     edx, edx
    cmp     qword [rbp + W_FAT2], 0
    je      .ret
    mov     ecx, [rbp + rbx*4 + W_FAT2SEC]
    and     ecx, 0x0FFFFFFF
    cmp     eax, ecx
    je      .ret
    mov     edx, 1
    jmp     .ret
.err:
    mov     edx, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; clus_lba: eax = valid cluster -> rax = its first sector
clus_lba:
    mov     eax, eax
    sub     rax, 2
    mov     ecx, [rbp + W_SPC]
    imul    rax, rcx
    add     rax, [rbp + W_DATA]
    ret

fat32_find:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cld
    mov     rbp, r8                     ; workspace
    mov     [rbp + W_RD], rdi
    mov     [rbp + W_CTX], rsi
    mov     r14, rdx                    ; name
    mov     r15, rcx                    ; out
    mov     qword [r15 + FF_SECTORS], 0
    mov     qword [r15 + FF_NEXT], 0
    mov     dword [rbp + W_PART], -1
    mov     dword [rbp + W_RESULT], FAT32_NOVOL
.volume:
    call    next_volume
    test    eax, eax
    js      .ret
    jz      .mounted
    mov     eax, [rbp + W_RESULT]
    jmp     .ret
.mounted:
    mov     dword [rbp + W_RESULT], FAT32_NOFILE
    ; ---- search the root directory ----
    mov     ebx, [rbp + W_ROOT]         ; cluster
    mov     dword [rbp + W_LEFT], DIR_MAXCLUS
.dclus:
    xor     r12d, r12d                  ; sector within the cluster
.dsec:
    mov     eax, ebx
    call    clus_lba
    add     rax, r12
    lea     rdi, [rbp + W_SEC]
    call    rdsec
    test    eax, eax
    jnz     .rderr
    xor     r13d, r13d                  ; entry offset
.ent:
    lea     rsi, [rbp + r13 + W_SEC]
    cmp     byte [rsi], 0               ; end of the directory
    je      .volume                     ; not on this one
    cmp     byte [rsi], 0xE5            ; deleted
    je      .nent
    test    byte [rsi + 11], 0x18       ; volume label, long name part (0x0F) or directory
    jnz     .nent
    mov     rax, [rsi]
    cmp     rax, [r14]
    jne     .nent
    mov     eax, [rsi + 7]              ; bytes 7..10: with the 8 above, all 11
    cmp     eax, [r14 + 7]
    je      .found
.nent:
    add     r13d, 32
    cmp     r13d, 512
    jb      .ent
    inc     r12d
    cmp     r12d, [rbp + W_SPC]
    jb      .dsec
    mov     eax, ebx
    call    fat_next
    test    edx, edx
    js      .rderr
    jnz     .bad
    call    valid
    jc      .volume
    mov     ebx, eax
    dec     dword [rbp + W_LEFT]
    jnz     .dclus
    jmp     .bad
    ; ---- follow the file's chain, merging neighbouring clusters ----
.found:
    movzx   eax, byte [rsi + 11]
    mov     [rbp + W_ATTR], eax
    movzx   ebx, word [rsi + 20]
    shl     ebx, 16
    mov     bx, [rsi + 26]              ; first cluster
    mov     eax, [rsi + 28]             ; size in bytes
    shr     eax, 9                      ; whole sectors: a part sector at the end is left alone
    mov     [r15 + FF_SECTORS], rax
    mov     r12, rax                    ; sectors still to place
    test    r12, r12
    jz      .check
.chain:
    mov     eax, ebx
    call    valid
    jc      .bad
    mov     eax, ebx
    call    clus_lba
    mov     r13d, [rbp + W_SPC]
    cmp     r13, r12
    jbe     .len
    mov     r13, r12
.len:
    mov     ecx, [r15 + FF_NEXT]
    test    ecx, ecx
    jz      .new
    lea     rdx, [r15 + rcx*8 + FF_EXT - 8]
    mov     edi, [rdx]
    mov     esi, [rdx + 4]
    add     rdi, rsi
    cmp     rdi, rax
    jne     .new
    add     [rdx + 4], r13d
    jmp     .placed
.new:
    cmp     ecx, FAT32_MAXEXT
    jae     .bad
    mov     [r15 + rcx*8 + FF_EXT], eax
    mov     [r15 + rcx*8 + FF_EXT + 4], r13d
    inc     dword [r15 + FF_NEXT]
.placed:
    mov     eax, ebx                    ; read for the last cluster too: it must be allocated
    call    fat_next
    test    edx, edx
    js      .rderr
    jnz     .bad
    mov     ebx, eax
    sub     r12, r13
    jnz     .chain
    cmp     eax, EOC                    ; the chain may go on past the file's size
    jae     .check
    call    valid
    jc      .bad
    ; ---- no sector may appear twice: a chain that loops ----
.check:
    mov     r8d, [r15 + FF_NEXT]
    xor     ecx, ecx
.oi:
    cmp     ecx, r8d
    jae     .root
    mov     esi, [r15 + rcx*8 + FF_EXT]
    mov     edi, [r15 + rcx*8 + FF_EXT + 4]
    add     rdi, rsi                    ; extent i = [rsi, rdi)
    lea     edx, [rcx + 1]
.oj:
    cmp     edx, r8d
    jae     .onext
    mov     eax, [r15 + rdx*8 + FF_EXT]
    mov     r9d, [r15 + rdx*8 + FF_EXT + 4]
    add     r9, rax                     ; extent j = [rax, r9)
    inc     edx
    cmp     rax, rdi
    jae     .oj
    cmp     rsi, r9
    jae     .oj
    jmp     .bad
.onext:
    inc     ecx
    jmp     .oi
    ; ---- nor may one belong to the root directory, any cluster of it ----
.root:
    mov     ebx, [rbp + W_ROOT]
    mov     dword [rbp + W_LEFT], DIR_MAXCLUS
.rclus:
    mov     eax, ebx
    call    clus_lba
    mov     edx, [rbp + W_SPC]
    add     rdx, rax                    ; the cluster = [rax, rdx)
    xor     ecx, ecx
.re:
    cmp     ecx, [r15 + FF_NEXT]
    jae     .rnext
    mov     esi, [r15 + rcx*8 + FF_EXT]
    mov     edi, [r15 + rcx*8 + FF_EXT + 4]
    add     rdi, rsi
    inc     ecx
    cmp     rax, rdi
    jae     .re
    cmp     rsi, rdx
    jae     .re
    jmp     .bad
.rnext:
    mov     eax, ebx
    call    fat_next
    test    edx, edx
    js      .rderr
    jnz     .bad
    cmp     eax, EOC
    jae     .ok
    call    valid
    jc      .bad
    mov     ebx, eax
    dec     dword [rbp + W_LEFT]
    jnz     .rclus
    jmp     .bad
.ok:
    xor     eax, eax
    test    byte [rbp + W_ATTR], 1
    jz      .ret
    mov     eax, FAT32_READONLY
    jmp     .ret
.bad:
    mov     eax, FAT32_UNUSABLE
    jmp     .fail
.rderr:
    mov     eax, FAT32_IOERR
.fail:
    mov     qword [r15 + FF_SECTORS], 0
    mov     qword [r15 + FF_NEXT], 0
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

fat32_map:                              ; rdi = file, rsi = n -> rax = lba, edx = run
    xor     ecx, ecx
.l: cmp     ecx, [rdi + FF_NEXT]
    jae     .none
    mov     eax, [rdi + rcx*8 + FF_EXT + 4]
    cmp     rsi, rax
    jb      .in
    sub     rsi, rax
    inc     ecx
    jmp     .l
.in:
    sub     eax, esi
    mov     edx, eax
    mov     eax, [rdi + rcx*8 + FF_EXT]
    add     rax, rsi
    ret
.none:
    xor     eax, eax
    xor     edx, edx
    ret
