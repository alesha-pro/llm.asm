# Translate a shared RDNA2 reference source for `llvm-mc -mcpu=gfx1100`.
#
# gfx1100 reads the f16 half selector of the two f16<->f32 converts from bit 7 of
# the 16-bit operand's field, so llvm-mc requires it spelled out
# (`v_cvt_f32_f16 v33, v14.l`, `v_cvt_f16_f32 v5.l, v6`) and rejects the bare
# RDNA2 spelling. The operand it selects on is the 16-bit one: Src0 for
# v_cvt_f32_f16, the destination for v_cvt_f16_f32. RDNA2 has no such suffix, so
# the shared gfx1032 sources keep spelling both bare; this file adds the selector
# to the reference only, which is what rdna3.inc's V(n) already encodes (V(n+128)
# would be the high half). Sources that already name a half pass through.
{
    if ($1 == "v_cvt_f32_f16" && $NF ~ /^v[0-9]+,?$/)
        sub(/$/, ".l")
    else if ($1 == "v_cvt_f16_f32" && $2 ~ /^v[0-9]+,$/)
        sub(/,/, ".l,")
    print
}
