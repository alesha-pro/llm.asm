// rdna3_smoke_kernel.s - llvm-mc reference for the bare-metal RDNA3 smoke
// kernel in drivers/amd_rdna3/rdna3_smoke.inc.
//
// One Wave32 work-item writes the magic qword 0xDEADBEEFCAFEBABE to
// kernarg_address[0] (cbuf0's GPU VA) and exits. GLC and DLC are both set on
// the store: L0 vector caches are not coherent across WGPs and this store is
// the completion signal the host CPU polls, so it has to reach L2 and the HDP
// rather than sit in one WGP's L0.
//
// Checked by tests/rdna3_smoke_isa.sh. Keep in sync with rdna3_smoke.inc.
  v_mov_b32_e32 v0, 0xcafebabe
  v_mov_b32_e32 v1, 0xdeadbeef
  v_mov_b32_e32 v2, 0
  global_store_b64 v2, v[0:1], s[0:1] glc dlc
  s_waitcnt vmcnt(0)
  s_endpgm
