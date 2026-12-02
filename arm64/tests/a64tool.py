#!/usr/bin/env python3
"""a64tool — llm.asm arm64 port driver (PTC tool, extend via args not edits).

subcommands:
  build                 rebuild delivery engine + test binary
  test                  run test_math regression under qemu-a72
  ab  [--cases FILE]    for each case line ('mode|prompt|ntok'):
                          compare x86 vs arm64 prefill logits (corr/top1)
                        --phase decode : compare 1st generated token too
  dump [--case C] [--engine X|A]      single run, save logits bin
env overrides: MODEL, X86_BIN
"""
import argparse, os, subprocess, sys
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL", "/mnt/d/works/llm-asm/llm.asm/models/qwen3-0.6b-q8_0.asmbin")
X86 = os.environ.get("X86_BIN", "/mnt/d/works/llm-asm/llm.asm/build/asm-llm")
OBJS = ["syscalls.o", "math.o", "matmul.o", "threads.o", "tokenizer.o", "transformer.o", "main.o"]

def run(cmd, timeout=400):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

def build(_=None):
    os.chdir(D)
    for src, obj in [("transformer.S", "transformer.o"), ("test_math.S", "test_math-a64.o")]:
        r = run(["aarch64-linux-gnu-as", "-march=armv8-a", src, "-o", obj])
        if r.returncode: print("AS", src, "FAIL:", r.stderr[:600]); return False
    r = run(["aarch64-linux-gnu-ld"] + OBJS + ["-o", "asm-llm-a64"])
    if r.returncode: print("LD engine FAIL:", r.stderr[:300]); return False
    r = run(["aarch64-linux-gnu-ld", "test_math-a64.o", "math.o", "matmul.o", "syscalls.o", "-o", "test_math-a64"])
    if r.returncode: print("LD test FAIL:", r.stderr[:300]); return False
    print("build OK")
    return True

def test(_=None):
    r = run(["python3", "../llm.asm/scripts/test_math.py", "./run-a64.sh"], timeout=120)
    tail = [l for l in (r.stdout + r.stderr).splitlines() if "PASSED" in l or "FAILED" in l or "PASS]" in l]
    print("\n".join(tail[-10:]) if tail else (r.stdout + r.stderr)[-500:])
    return r.returncode == 0

def eng_dump(engine, mode, prompt, ntok, out, threads="16"):
    args = [engine, "-m", MODEL]
    if mode == "raw": args.append("--raw")
    args += ["-p", prompt, "-n", "1", "-t", threads, "--dump-logits", out, "--print-tokens"]
    if engine.startswith("./") or "a64" in engine:
        args = ["qemu-aarch64", "-cpu", "cortex-a72"] + args
        tout = 400
    else:
        tout = 120
    r = run(args, timeout=tout)
    gen = [l for l in r.stderr.splitlines() if l.startswith("GEN_TOKENS")]
    return r.returncode == 0 and os.path.exists(out), (gen[0] if gen else "")

def ab(o):
    os.chdir(D)
    cases = []
    if o.cases:
        cases = [l.strip() for l in open(o.cases) if l.strip() and not l.startswith("#")]
    else:
        for p in (o.prompts or ["A", "A the", "A the capital", "A the capital of", "A the capital of France is"]):
            cases.append(f"{'raw' if o.raw else 'chat'}|{p}|1")
    bad = 0
    for cs in cases:
        mode, prompt, _nt = (cs.split("|") + ["1"])[:3]
        okx, gx = eng_dump(X86, mode, prompt, 1, "_x.bin", threads=o.xthreads)
        oka, ga = eng_dump("./asm-llm-a64", mode, prompt, 1, "_a.bin")
        if not (okx and oka):
            print(f"RUN-FAIL [{mode}] {prompt!r}: x86={okx} arm={oka}"); bad += 1; continue
        x = np.fromfile("_x.bin", dtype="<f4"); a = np.fromfile("_a.bin", dtype="<f4")
        c = float(np.corrcoef(x, a)[0, 1])
        flag = "OK " if c > 0.999 else "BAD"
        if c <= 0.999: bad += 1
        print(f"{flag} corr={c:.5f} top1 x86={x.argmax():6d} arm={a.argmax():6d} | {mode} {prompt!r}")
        if o.phase == "decode":
            print(f"     gen x86 {gx}  |  arm {ga}")
        os.remove("_x.bin"); os.remove("_a.bin")
    return bad == 0

def clean(_=None):
    os.chdir(D)
    src = open("transformer.S").read()
    import re
    src2 = re.sub(r"[ ]{4}adrl[ ]+x16, (?:\.dbgn2?|lyrcnt|in_cnt|fpcnt)\n(?:.*\n)*?[ ]*\d+:\n(?:[ ]*\n)?", "", src)
    src2 = re.sub(r"\n(dpn?:\s+\.asciz \"[^\"]+\"\n)+", "\n", src2)
    src2 = re.sub(r"\n(\.fp1?n?:\s+\.space 1\n)", "", src2)
    open("transformer.S", "w").write(src2)
    print("hooks removed:", len(src) - len(src2), "bytes")
    return build()

ROPE_HOOK = '''    adrl    x16, fpcnt
    ldrb    w17, [x16]
    add     w17, w17, #1
    strb    w17, [x16]
    cmp     w17, #5                    /* dump calls 1..4 (= pos 0..3) */
    b.hs    6f
    adrl    x0, dpn
    add     w18, w17, #48              /* '0'+cnt -> ropeq1..4.bin */
    strb    w18, [x0, #5]
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    6f
    mov     x16, x0
    ldr     x1, [x19, #CTX_BUF_Q]
    mov     x2, #16384
    bl      sys_write_all
    adrl    x0, dps
    add     w18, w17, #48
    strb    w18, [x0, #5]
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    6f
    mov     x16, x0
    ldr     x1, [x19, #CTX_BUF_COS]
    mov     x2, #512
    bl      sys_write_all
    mov     x0, x16
    bl      sys_close
    adrl    x0, dpf
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    6f
    mov     x16, x0
    ldr     x1, [x19, #CTX_BUF_INV_FREQ]
    mov     x2, #512
    bl      sys_write_all
    adrl    x0, dps
    add     w18, w17, #48
    strb    w18, [x0, #5]
    bl      sys_openat_wr
    cmp     x0, #0
    b.lt    6f
    mov     x16, x0
    ldr     x1, [x19, #CTX_BUF_COS]
    mov     x2, #512
    bl      sys_write_all
    mov     x0, x16
    bl      sys_close
6:
'''

def hook(o):
    os.chdir(D)
    if o.what == "none":
        return clean()
    src = open("transformer.S").read()
    assert "fpcnt" not in src, "already hooked (run: hook none first)"
    anchor = "    bl      compute_rope_cs\n"
    assert anchor in src, "rope-cs anchor"
    src = src.replace(anchor, anchor + ROPE_HOOK, 1)
    bss = "\n.section .bss" if "\n.section .bss" in src else "    .section .bss"
    assert bss in src, "no .bss section directive found"
    src = src.replace(bss, '''    .align 2
dpn:    .asciz "ropeq0.bin"
dps:    .asciz "ropcs0.bin"
dpf:    .asciz "ropef.bin"
    .extern sys_openat_wr, sys_close
''' + bss + '''
    .align 2
fpcnt:  .space 1''', 1)
    open("transformer.S", "w").write(src)
    print("rope probe installed")
    return build()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("test")
    sub.add_parser("clean")          # remove all hooks -> delivery source
    ph = sub.add_parser("hook")      # install pos-1 probes (dbg binary)
    ph.add_argument("what", choices=["rope", "none"])
    pab = sub.add_parser("ab")
    pab.add_argument("--cases"); pab.add_argument("--prompts", nargs="+")
    pab.add_argument("--raw", action="store_true")
    pab.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    pab.add_argument("--xthreads", default="16")
    o = ap.parse_args()
    ok = {"build": build, "test": test, "ab": ab, "clean": clean, "hook": hook}[o.cmd](o)
    sys.exit(0 if ok else 1)
