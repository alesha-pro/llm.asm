# SM86 indexed Q4_K/Q6_K warp-local scoreboard audit

Status: investigation plan only. No kernel change is proposed as validated by this document.

Related upstream issue: https://github.com/alesha-pro/llm.asm/issues/164

## Scope and separation

This work is independent of PR #181 (batched CPU prefill and UEFI loader cleanup). It concerns only the SM86 indexed expert GEMV kernels:

- `k_matvec_q4_k_indexed`
- `k_matvec_q6_k_indexed`

The target is Ampere SM86. Do not change SM120 wait encodings or share a patch with the #181 work.

## Reported dependency

The issue reports the following Q4 path:

1. Each warp issues `S_LDG_E R14, R10, 0, CTRL_WR(2, 1)` to load its expert index using scoreboard 2.
2. Warps with `warp >= nblocks` branch to the reduction path before the active-warp wait.
3. Active warps wait for scoreboard 2 before consuming R14.
4. Warps converge through shared-memory reduction and `BAR.SYNC`.
5. The reduction path writes `R14` with `S_MOV_C0 R14, 0x184, CTRL_WAIT(WB120(4), 1)`.

The Q6 path is reported to have the analogous load/branch/wait/write sequence. On SM86, `WB120(4)` expands to zero. The potential hazard is therefore a warp-local outstanding index load racing with the later overwrite of R14.

Important qualification: the issue author explicitly notes that the idle warp waits at the CTA barrier for active warps that do wait on the load, and has not reproduced a failure. Static path analysis alone does not establish an observable Ampere failure. The experiment must distinguish a real race from a harmless ordering pattern on the target implementation.

## Hypotheses to test separately

A. Add an SM86-appropriate scoreboard wait to the R14 overwrite, unconditional across all warps.

B. Make the idle-warp branch wait for the index load before entering reduction.

C. Keep the original sequence if repeated hardware tests and instruction-level reasoning show that the barrier/convergence ordering already makes the overwrite safe.

Do not combine A and B in one test build. Do not assume the numeric wait slot without checking the SM86 SASS encoding and the assembler macros at the exact tested commit.

## Test matrix

The existing indexed benchmark cases are reported as E=8, M=128, Q4_K K=1024 and Q6_K K=768. Those exercise partial warp occupancy (four and three 256-element blocks respectively), but do not cover the full occupancy boundary set.

Add or run cases with K in:

| K | 256-element blocks | Expected active warps | Expected idle warps |
|---:|---:|---:|---:|
| 256 | 1 | 1 | 3 |
| 512 | 2 | 2 | 2 |
| 768 | 3 | 3 | 1 |
| 1024 | 4 | 4 | 0 |

For each Q4_K and Q6_K kernel:

- use distinct expert IDs and distinct expert weight contents;
- include all four occupancy patterns above;
- include expert IDs at the first, middle, and last valid expert slots;
- run repeated launches with varied input vectors and seeds;
- compare against the existing trusted reference/tolerance path;
- record output hashes for baseline and each candidate;
- check all outputs for NaN/Inf and report maximum absolute/relative error;
- record kernel binary/SASS hash, source commit, GPU PCI ID, SM version, driver, launch geometry, and repetition count.

A practical first pass is at least 10,000 launches per occupancy pattern and kernel after warm-up. Increase the count if the baseline is stable and candidate differences remain absent. A clean run is evidence, not a proof that a race is impossible.

## Candidate acceptance

A candidate is acceptable only if:

1. it fixes a reproduced failure or the instruction-level dependency is independently demonstrated;
2. all existing Q4_K/Q6_K reference tests pass;
3. all occupancy cases pass repeatedly on real SM86 hardware;
4. output accuracy remains within the established harness tolerance;
5. the measured latency cost is recorded and acceptable;
6. SM120 output bytes and wait encodings are unchanged unless a separate SM120 reason is documented.

If no failure can be reproduced and no concrete unsafe execution is demonstrated, retain the original code and report the issue as unconfirmed rather than landing a speculative synchronization change.

## Required evidence

Publish the exact command, source commit, GPU/driver identification, SASS or packed-kernel SHA-256, raw per-case results, repetition counts, errors, and timing deltas. Keep the raw output in the evidence directory; summarize it in the issue.

## Current limitation

This branch contains documentation only. It does not claim that the MSI RTX 3050 path has been run, that its NVRM initialization works with the installed driver, or that either candidate wait is correct. Real SM86 hardware validation is required before a kernel patch or a PR is opened.


## Current-main source recheck (2026-12-12)

A read-only recheck of upstream `main` confirms that the reported instruction shape is still present in the current source snapshot:

- File: `00-engine/kernels/sm86/dense/q4k/kernels_q4k_sm86.asm`
- Blob SHA-1: `206bad9116010608efe692669cfb89b605735f1c`
- Q4 indexed kernel: `k_matvec_q4_k_indexed`, source lines 1136 (index `S_LDG_E` to R14 / scoreboard 2), 1143 (idle-warp branch), 1149 (active-path `CTRL_WAIT(4, 6)`), and 1196 (R14 overwrite with `CTRL_WAIT(WB120(4), 1)`).
- Q6 indexed kernel: `k_matvec_q6_k_indexed`, source lines 1247 (index load), 1254 (idle-warp branch), 1256 (active-path wait), and 1312 (R14 overwrite with the same SM120-gated wait).
- Both reductions converge at `S_BAR_SYNC` before the R14 overwrite and subsequent reduction work.

This confirms that the static pattern has not disappeared from current main. It does **not** prove a race on SM86: target-hardware execution and scoreboard/barrier semantics remain unresolved. No kernel source was changed by this recheck.
