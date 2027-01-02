#!/usr/bin/env python3
"""Check Qwen4 on a GB10 with real 64-row slices of every supported format.

Run in 00-engine/kernels/sm121 with both GGUF paths set.

  make GB10=1 MAIN="$MAIN" PLE="$PLE"
  python3 -B tests/test_gb10.py "$MAIN" "$PLE" --build build

The harness compares the GPU with q4_gemv and repeats each matrix call.
It compares eight selected experts against individual calls on all 40
layers. It also checks the gate/up projections, hyper-connection (HC)
batches and rejection of invalid inputs.

For RESIDENT=1, pass --resident. The reference rounds DP4A activations
independently. Separate calls check the fused paths, including the
five-kernel HC and shared expert submission. The test exposes private
graph symbols only in a temporary copy of graph.o.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SOURCE_ROOT / "qwen4"))
import layout  # noqa: E402

ROWS = 64
TIMEOUT = 120
SLOTS = (1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 20,
         21, 22, 23, 26, 27, 28)
BUILD_OBJS = ("loader.o", "syscalls.o", "quant.o", "channel.o",
              "cache.o", "matvec.o", "experts.o")
SUMMARY_MAGIC = 0x47425831
SUMMARY_BYTES = 32
SUMMARY_EXPECT = (SUMMARY_MAGIC, 40, 3, 120, 960, 3932160, 1, 0)
GATE_UP_EXPECT = (0x47425832, 40, 80, 1310720, 1, 0, 0, 0)
HC_MM_EXPECT = (0x47425833, 7, 2, 14, 70, 1183280, 6, 0)
HC_PAIR_EXPECT = (0x47425834, 2, 2, 4, 32832, 1, 0, 0)
HC_TILE_EXPECT = (0x47425835, 2, 2, 144, 1181952, 2, 0, 0)
EXTRA_BYTES = 2 * SUMMARY_BYTES


def collect_cases(info):
    seen = {}
    for layer in range(40):
        for slot in SLOTS:
            name = layout.slot_name(layer, slot, info)
            if name is None:
                continue
            dims, typ, _off = info["tensors"][name]
            k = dims[0]
            rows = dims[1] if len(dims) >= 2 else 1
            if rows < ROWS:
                raise SystemExit("test_gb10: %s has only %d rows" % (name, rows))
            seen.setdefault((typ, k, rows), (layer, slot, name, dims))
    cases = []
    for (typ, k, rows), (layer, slot, name, dims) in sorted(seen.items()):
        cases.append({"typ": typ, "k": k, "rows": rows, "layer": layer,
                      "slot": slot, "name": name, "dims": dims})
    return cases


def run_tool(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        msg = p.stderr.decode("utf-8", "replace").strip()
        raise SystemExit("test_gb10: command failed: %s\n%s" %
                         (" ".join(cmd), msg))


DP_TYPES = (8, 21, 23)


def harness_x(k):
    """Exact deterministic xvec f32 input generated in tests/gb10.S."""
    idx = np.arange(8192, dtype=np.uint32)
    val = (((idx * np.uint32(40503)) & np.uint32(0x7fff)).astype(np.int64)
           * 2 - 32767)
    x = (val.astype(np.float32) / np.float32(1048576.0)).astype(np.float32)
    return x[:k]


def quantize_x(x):
    """gb_pack8 Q8 activation blocks: absmax/127 f32, ties away, [-127,127]."""
    xb = x.astype(np.float32).reshape(-1, 32)
    maxabs = np.max(np.abs(xb), axis=1).astype(np.float32)
    d = (maxabs / np.float32(127.0)).astype(np.float32)
    recip = np.zeros_like(d)
    nz = d > 0.0
    recip[nz] = (np.float32(1.0) / d[nz]).astype(np.float32)
    v = (xb * recip[:, None]).astype(np.float32)
    vd = v.astype(np.float64)
    r = np.where(vd >= 0.0, np.floor(vd + 0.5), np.ceil(vd - 0.5))
    q = np.clip(r.astype(np.int32), -127, 127)
    q[~nz] = 0
    return q, d


def run_harness(cases, main_path, ple_path, build_dir, resident=False):
    subdir = "gb10-resident" if resident else "gb10"
    objs = [build_dir / subdir / n for n in BUILD_OBJS]
    if resident:
        objs += [build_dir / subdir / n for n in
                 ("math.o", "graph.o", "attention.o", "ple.o", "mixer.o")]
    objs.append(build_dir / (subdir + "-head") / "head.o")
    missing = [str(p) for p in objs if not p.is_file()]
    if missing:
        raise SystemExit("test_gb10: missing built objects (run make GB10=1): %s"
                         % ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="q4_gb10_test_") as td:
        tmp = Path(td)
        inc = tmp / "gb10_cases.inc"
        text = "".join(
            ".word %d, %d, %d, %d, %d\n" %
            (c["layer"], c["slot"], c["typ"], c["k"], c["rows"])
            for c in cases) + ".word 99, 0, 0, 0, 0\n"
        if resident:
            present = {c["typ"] for c in cases}
            mask = sum(1 << t for t in DP_TYPES if t in present)
            q, d = quantize_x(harness_x(8192))
            refx = (q.astype(np.float32) * d[:, None]).reshape(-1)
            text += ".equ DP_TYPES, %d\n" % mask
            text += ".balign 16\nrefx:\n"
            text += "".join("    .word %d\n" % int(v)
                            for v in np.ascontiguousarray(refx).view("<u4"))
        inc.write_text(text)
        harness = tmp / "harness.o"
        run_tool(["as", "-march=armv8-a", "--fatal-warnings", "-I", str(tmp),
                  "-o", str(harness), str(SOURCE_ROOT / "tests" / "gb10.S")])
        if resident:
            src = build_dir / subdir / "graph.o"
            graph_obj = tmp / "graph.o"
            symbols = ("graph_hc_mix", "gb_shared_router", "g_res", "g_xn",
                       "g_x", "g_inj", "g_shared", "g_moe_log")
            run_tool(["objcopy"] +
                     ["--globalize-symbol=" + s for s in symbols] +
                     [str(src), str(graph_obj)])
            objs = [graph_obj if p == src else p for p in objs]
        exe = tmp / "gb10_parity"
        run_tool(["ld", "-static", "-nostdlib", "-z", "noexecstack",
                  "-o", str(exe), str(harness)] + [str(p) for p in objs])
        try:
            p = subprocess.run([str(exe), str(main_path), str(ple_path)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise SystemExit("test_gb10: harness timed out after %ds" % TIMEOUT)
        if p.returncode != 0:
            err = p.stderr.decode("utf-8", "replace").strip()
            raise SystemExit("test_gb10: harness exited %d%s" %
                             (p.returncode, ("\n" + err) if err else ""))
        return p.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("main_gguf", type=Path)
    parser.add_argument("ple_gguf", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--resident", action="store_true",
                        help="link build/gb10-resident and its head objects")
    args = parser.parse_args()

    main_path = args.main_gguf.expanduser().resolve()
    ple_path = args.ple_gguf.expanduser().resolve()
    build_dir = args.build.expanduser().resolve()
    if not main_path.is_file() or not ple_path.is_file():
        raise SystemExit("test_gb10: model file not found")

    try:
        info = layout.parse_gguf(str(main_path))
    except (OSError, layout.LayoutError) as e:
        raise SystemExit("test_gb10: %s" % e)

    cases = collect_cases(info)
    types = sorted({c["typ"] for c in cases})
    missing_types = sorted(set(layout.TYPE_INFO) - set(types))
    if missing_types:
        raise SystemExit("test_gb10: missing formats: %r" % missing_types)
    if not any(len(c["dims"]) == 3 for c in cases):
        raise SystemExit("test_gb10: no expert-stripe case")

    raw = run_harness(cases, main_path, ple_path, build_dir, args.resident)
    payload = len(cases) * 3 * ROWS * 4
    resident_bytes = 2 * SUMMARY_BYTES if args.resident else 0
    tail = SUMMARY_BYTES + EXTRA_BYTES + resident_bytes
    if len(raw) != payload + tail:
        raise SystemExit("test_gb10: harness returned %d bytes, expected %d" %
                         (len(raw), payload + tail))
    start = len(raw) - tail
    summary = struct.unpack_from("<8I", raw, start)
    if summary != SUMMARY_EXPECT:
        raise SystemExit("test_gb10: bad grouped summary: %r" % (summary,))
    gate_up = struct.unpack_from("<8I", raw, start + SUMMARY_BYTES)
    hc_mm = struct.unpack_from("<8I", raw, start + 2 * SUMMARY_BYTES)
    if gate_up != GATE_UP_EXPECT:
        raise SystemExit("test_gb10: bad gate_up summary: %r" % (gate_up,))
    if hc_mm != HC_MM_EXPECT:
        raise SystemExit("test_gb10: bad hc_mm summary: %r" % (hc_mm,))
    pair = tile = None
    if args.resident:
        pair = struct.unpack_from("<8I", raw, start + 3 * SUMMARY_BYTES)
        tile = struct.unpack_from("<8I", raw, start + 4 * SUMMARY_BYTES)
        if pair != HC_PAIR_EXPECT:
            raise SystemExit("test_gb10: bad hc_pair summary: %r" % (pair,))
        if tile != HC_TILE_EXPECT:
            raise SystemExit("test_gb10: bad hc_tile summary: %r" % (tile,))
    data = np.frombuffer(raw[:-tail], dtype="<f4").reshape(
        len(cases), 3, ROWS)

    failures = 0
    worst = 0.0
    for c, triple in zip(cases, data):
        ref, g1, g2 = (x.astype(np.float64) for x in triple)
        finite = bool(np.isfinite(ref).all() and np.isfinite(g1).all()
                      and np.isfinite(g2).all())
        repeat = bool(np.array_equal(triple[1], triple[2]))
        nonzero = bool(np.max(np.abs(ref)) > 0.0 and np.max(np.abs(g1)) > 0.0)
        diff = np.abs(ref - g1)
        max_abs = float(np.max(diff))
        max_scaled = float(np.max(diff / (1.0 + np.abs(ref))))
        ok = finite and repeat and nonzero and max_scaled < 1e-4
        worst = max(worst, max_scaled)
        tname = layout.TYPE_INFO[c["typ"]][0]
        print("%-8s type=%-2d K=%-4d layer=%-2d slot=%-2d "
              "max_abs=%.3g max_scaled=%.3g %s" %
              (tname, c["typ"], c["k"], c["layer"], c["slot"],
               max_abs, max_scaled, "PASS" if ok else "FAIL"))
        if not ok:
            failures += 1
            print("  finite=%s repeat=%s nonzero=%s" %
                  (finite, repeat, nonzero))

    print("gb10 experts: %d layers x %d slots = %d grouped calls, "
          "%d rank pair exact checks, %d bytes exact, %d invalid-index "
          "checks PASS, %d failures" %
          (summary[1], summary[2], summary[3], summary[4], summary[5],
           summary[6], summary[7]))
    print("gb10 gate_up: %d layers, %d/%d combined outputs exact, "
          "%d bytes exact, %d invalid-ID checks PASS, %d failures" %
          (gate_up[1], gate_up[2], gate_up[2], gate_up[3], gate_up[4],
           gate_up[5]))
    print("gb10 hc_mm: batches 2..%d, %d down/up shapes, %d batch calls, "
          "%d/%d scalar comparisons exact, %d bytes exact, %d negative "
          "checks PASS, %d failures" %
          (hc_mm[1] + 1, hc_mm[2], hc_mm[3], hc_mm[4], hc_mm[4],
           hc_mm[5], hc_mm[6], hc_mm[7]))
    print("gb10 parity: %d/%d cases, %d/%d formats, %d failures, "
          "negative checks PASS, worst scaled=%.3g" %
          (len(cases) - failures, len(cases), len(types),
           len(layout.TYPE_INFO), failures, worst))
    if failures:
        raise SystemExit(1)
    if args.resident:
        routes = summary[1]
        print("gb10 resident routecheck: batches 1..5 packets and rejected "
              "batches PASS, %d GB10 routed calls, %d rank vectors, "
              "%d bytes exact" % (routes, routes * 8, routes * 65536))
        print("gb10 hc_pair: %d layers x %d slots = %d pairs, %d bytes exact, "
              "%d invalid slot checks PASS" %
              (pair[1], pair[2], pair[3], pair[4], pair[5]))
        print("gb10 hc_tile: %d layers x %d slots, batches 1..8, %d/%d rows "
              "exact, %d bytes exact, %d batch rejection checks PASS" %
              (tile[1], tile[2], tile[3], tile[3], tile[4], tile[5]))
        print("gb10 project: 40 layers, batches 1..4, 18508800 bytes exact, "
              "5 negative checks PASS")
        print("gb10 hc_ffn: 40 layers, 696960 bytes exact, "
              "combined five-node vs 3+2 PASS")
    print("gb10 parity: PASS")


if __name__ == "__main__":
    main()
