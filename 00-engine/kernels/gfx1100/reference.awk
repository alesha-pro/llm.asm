# Translate a shared RDNA2 reference source for `llvm-mc -mcpu=gfx1100`, and for
# gfx1201, which reads the same field the same way.
#
# gfx1100 and gfx1201 read the f16 half selector of the two f16<->f32 converts
# from bit 7 of the 16-bit operand's field, so it has to be spelled out
# (`v_cvt_f32_f16 v33, v14.l`, `v_cvt_f16_f32 v5.l, v6`) for some llvm-mc
# versions. Which versions is not stable: llvm-mc 18 and 20 accept the bare RDNA2
# spelling on gfx1100 and gfx1201 and reject the suffix, llvm-mc 23 is the
# opposite. Both spellings encode the same bytes, so verify_isa.sh probes the
# installed llvm-mc and only runs this file when the bare spelling is refused.
# The operand it selects on is the 16-bit one: Src0 for v_cvt_f32_f16, the
# destination for v_cvt_f16_f32. RDNA2 has no such suffix, so the shared gfx1032
# sources keep spelling both bare; this file adds the selector to the reference
# only, which is what rdna3.inc's V(n) already encodes (V(n+128) would be the high
# half). Sources that already name a half pass through.
{
    if ($1 == "v_cvt_f32_f16" && $NF ~ /^v[0-9]+,?$/)
        sub(/$/, ".l")
    else if ($1 == "v_cvt_f16_f32" && $2 ~ /^v[0-9]+,$/)
        sub(/,/, ".l,")
    print
}
