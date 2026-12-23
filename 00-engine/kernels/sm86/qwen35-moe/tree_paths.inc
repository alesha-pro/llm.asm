; Opcode 5: token IDs followed by one signed parent per node (-1 or < i).
; Each 64-byte record holds depth and the absolute KV rows from root to self.
; Prefix rows stay implicit. Save a recurrent state only for a nonadjacent edge.
%define TREE_N 15
section .bss
alignb 8
tree_history: resq TREE_N
tree_parent: resd TREE_N
tree_forks: resd 1
tree_paths: resd TREE_N*16

section .text
tree_read_paths:
    mov esi,[tree_header+4]
    mov edi,tree_parent
    shl esi,2
    call abi_read_exact
    cmp eax,1
    jne usage_error
tree_build_paths:
    xor r8d,r8d
    mov [tree_forks],r8d
    mov edi,tree_paths
.node:
    mov edx,[tree_parent+r8*4]
    mov rax,[prefix_prev]
    xor ecx,ecx
    cmp edx,-1
    je .root
    cmp edx,r8d
    jae usage_error
    lea ecx,[rdx+1]
    cmp ecx,r8d
    je .adjacent
    bts [tree_forks],edx
.adjacent:
    mov rax,[tree_history+rdx*8]
    shr rax,32
    mov ecx,[text_ids+rdx*4]
    shl rcx,32
    or rax,rcx
    shl edx,6
    lea rsi,[tree_paths+rdx]
    mov ecx,[rsi]
    inc ecx
    add rsi,4
.root:
    mov [tree_history+r8*8],rax
    mov [rdi],ecx
    mov r9,rdi
    add rdi,4
    rep movsd
    mov eax,[prefix_count]
    add eax,r8d
    mov [rdi],eax
    lea rdi,[r9+64]
    inc r8d
    cmp r8d,[tree_header+4]
    jb .node
    ret
