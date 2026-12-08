#!/usr/bin/env bash
# One command: build + run the native leaf behavioral test (bpe_encode_chunk,
# bpe_lookup_merge, has_closing_fence, the three byte predicates).
# and certify that every planted mutation is caught (a green run without the mutation
# sweep proves nothing -- retro #302).
#
#   shared/arm64/tools/bctest.sh
#
# The code under test is extracted from 06-zero-app-os/arm64/zapp_llm.S at run time, so
# it cannot drift from what ships.  Runs on the host: on this machine that means real
# Cortex-A72 silicon rather than an emulator.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
MUTS="signed_rank no_rescan clamp64 no_clamp fence_nowindow letter_narrow space_narrow dp_no_clamp nd_no_lastnl nd_cap61 nd_punct57 nd_apos3_len te_think_id te_digit_cap te_nd_terminator rope_even_odd rope_odd_src rope_stride tz_no_bos tz_no_count tz_ready he_no_underflow he_no_clamp_hi he_round he_k_bias he_sign he_fcmp_const rn_acc_swap rn_fold_pair rn_no_eps rn_div_swap rn_no_sqrt rn_scale_w_group rn_inv_lane mk24_acc_zero mk_row_stride mk24_xwalk mk24_store mk16_acc_zero mk16_xwalk mk8_acc_zero g4_row_stride g4_tile_thresh g4_b0_step g4_xpack_shift g4_cbuf_shift"
rc=0
NCASE=0

for m in "" $MUTS; do
    if ! BC_MUT="$m" python3 "$D/bctest_gen.py" "$T/fn.S" >"$T/gen.log" 2>&1; then
        echo "[leaves] GEN FAILED ($m):"; cat "$T/gen.log"; exit 1
    fi
    if ! gcc -O1 -ffp-contract=off -o "$T/t" "$D/bctest.c" "$T/fn.S" -lm >"$T/cc.log" 2>&1; then
        echo "[leaves] COMPILE FAILED ($m):"; cat "$T/cc.log"; exit 1
    fi
    timeout 20 "$T/t" >"$T/out.log" 2>&1; got=$?
    last="$(tail -1 "$T/out.log")"; echo "    ${m:-base}: $last"
    [ -z "$m" ] && NCASE="$(printf %s "$last" | sed -n 's/.*: \([0-9]*\) cases.*/\1/p')"
    want=0; [ -n "$m" ] && want=1
    if [ "$got" -eq 124 ]; then
        echo "    ${m:-base}: TIMED OUT (a planted bug that never terminates still counts)"; got=1
    fi
    if [ "$got" -eq 0 ] && [ "$want" -eq 1 ]; then
        echo "    ${m}: MUTATION SURVIVED -> the case set has no teeth there"; rc=1
    elif [ "$got" -ne 0 ] && [ "$want" -eq 0 ]; then
        echo "    base run FAILED"; grep MISMATCH "$T/out.log" | head -4; rc=1
    fi
done
[ "$rc" -eq 0 ] && echo "[leaves] CERTIFIED: ${NCASE:-?} cases green on $(uname -m), $(echo $MUTS | wc -w) mutations all bite"
exit $rc
