; os/app_store_state.inc - state of os/app_store.inc
app_store_src:      resq 1              ; app_store_parse: where the source starts,
app_store_slen:     resd 1              ;   its length,
app_store_nlen:     resd 1              ;   and the app's name
app_store_name:     resb 32
app_store_fname:    resb 16             ; the file, as "NAME.EXT",0
app_store_list:     resb APP_STORE_PAGE*16
app_store_buf:      resb APP_STORE_CAP+8 ; one file
