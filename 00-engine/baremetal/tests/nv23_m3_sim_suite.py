"""QEMU/OVMF simulation test suite for AMD Navi 23 bare-metal M3 (zero GPU needed).

Usage: nv23_m3_sim_suite.py [--jobs N] [--only NAME ...]

Exercises full M3 bring-up under QEMU/OVMF with the QEMU edu PCI device
(1234:11e8) backing navi23_m3_sim.inc. In SIM builds, bar5_rd32, bar5_wr32,
bar0_wr32_buf, bar2_wr64, and sim_load_firmwares use in-image stubs, and
hello_kernel/gemv_q8 outputs are computed by CPU-side ISA-checked emulation
rather than GPU silicon. So m3-iommu verifies PciIo->AllocateBuffer/Map
and Context0 GART PTE dma_dev != dma_cpu translation rather than MMIO
behind VT-d.

Cases:
  - nogpu-iso:     hardware image with no Navi 23 -> clean X0 exit
  - m3-pass:       full B0-B9 (PCI/BAR2, IP_DISCOVERY, FW, DMA/BM, GPUVM/GART,
                   PSP v11.0.12 [SMC before SETUP_TMR, CP_MEC minus JT],
                   SDMA0 v5.2 4 KiB VRAM round-trip, MEC HQD Wave32
                   hello_kernel.inc 1024/1024 + gemv_q8_kernel.inc 32x1024
                   Q8_0 SoA GEMV, verified B9 teardown) -> NV23 M3 PASS
  - m3-iommu:      same full M3 boot behind intel-iommu (VT-d) -> PASS
  - m3-fault-1..8: BAR2 invalid, SDMA fence timeout, SDMA copy mismatch,
                   HQD activate fail, hello fence timeout, hello mismatch,
                   GEMV fence timeout, GEMV mismatch -> exact FAIL step/reason
                   and clean B9 teardown on every B4-B8 fault!
"""
import concurrent.futures
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "build" / "qemu-nv23-m3"

SIM = "-DNV23_SIM -DNV23_HOLD_S=0"

PASS_CORE = [
    "B0 ok: Navi 23 PCI and BAR0/BAR5 ready.",
    "VRAM 8192 MiB",
    "B2 ok: IP_DISCOVERY parsed.",
    "B3 ok: SOS/TA/SMC/RLC/MEC/SDMA containers valid.",
    "B4 ok: DMA arena mapped, Bus Master enabled.",
    "B5 ok: GFXHUB + MMHUB programmed and TLBs flushed.",
    "B6 ok: PSP AUTOLOAD_RLC and ASD complete.",
    "B7 ok: SDMA0 v5.2 round-trip 4096 B via VRAM verified.",
    "hello_kernel.inc ok: 1024/1024 Wave32 outputs verified.",
    "gemv_q8_kernel.inc ok: 32x1024 Q8_0 SoA GEMV matched CPU ref.",
    "B8 ok: MEC HQD Wave32 compute dispatches verified.",
    "B9 teardown complete: MEC HQD stopped, SDMA0 halted, PSP ring stopped, VMHUBs off, Bus Master off, DMA freed.",
    "NV23 M3 PASS: SDMA v5.2 + MEC HQD + hello_kernel + gemv_q8 verified",
    "Exit X0: Returning EFI_SUCCESS.",
]

CASES = [
    ("nogpu-iso", "", "", "boot.iso", ["--key"],
     ["No Navi 23 GPU found.", "Exit X0: Returning EFI_SUCCESS."],
     ["NV23 M3 SIM", "NV23 M3 PASS", "NV23 M3 FAIL"]),
    ("m3-pass", "-sim", SIM, "boot.iso", ["--edu"],
     PASS_CORE, ["NV23 M3 FAIL"]),
    ("m3-iommu", "-sim", SIM, "boot.iso", ["--edu", "--iommu"],
     PASS_CORE, ["NV23 M3 FAIL"]),
    ("m3-fault-1", "-sim-f1", f"{SIM} -DNV23_M3_FAULT=1", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B0 reason=bar_invalid", "Exit X0: Returning EFI_SUCCESS."],
     ["B0 ok", "NV23 M3 PASS"]),
    ("m3-fault-2", "-sim-f2", f"{SIM} -DNV23_M3_FAULT=2", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B7 reason=sdma_fence_timeout", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B7 ok", "NV23 M3 PASS"]),
    ("m3-fault-3", "-sim-f3", f"{SIM} -DNV23_M3_FAULT=3", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B7 reason=sdma_copy_mismatch", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B7 ok", "NV23 M3 PASS"]),
    ("m3-fault-4", "-sim-f4", f"{SIM} -DNV23_M3_FAULT=4", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B8 reason=hqd_activate", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B8 ok", "NV23 M3 PASS"]),
    ("m3-fault-5", "-sim-f5", f"{SIM} -DNV23_M3_FAULT=5", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B8 reason=hello_fence_timeout", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["hello_kernel.inc ok", "NV23 M3 PASS"]),
    ("m3-fault-6", "-sim-f6", f"{SIM} -DNV23_M3_FAULT=6", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B8 reason=hello_mismatch", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["hello_kernel.inc ok", "NV23 M3 PASS"]),
    ("m3-fault-7", "-sim-f7", f"{SIM} -DNV23_M3_FAULT=7", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B8 reason=gemv_fence_timeout", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["gemv_q8_kernel.inc ok", "NV23 M3 PASS"]),
    ("m3-fault-8", "-sim-f8", f"{SIM} -DNV23_M3_FAULT=8", "boot.iso", ["--edu"],
     ["NV23 M3 FAIL step=B8 reason=gemv_mismatch", "B9 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["gemv_q8_kernel.inc ok", "NV23 M3 PASS"]),
]

OVMF_PAIRS = [
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_VARS.fd"),
]


def has_iso_tools():
    return all(shutil.which(t) for t in ("mkfs.fat", "mcopy", "mmd", "xorriso", "sgdisk"))


def resolve_ovmf():
    for c, v in OVMF_PAIRS:
        if Path(c).exists() and Path(v).exists():
            return c, v
    raise FileNotFoundError("OVMF firmware not found")


def boot_vvfat(efi_path, log_path, qflags):
    import selectors
    import time

    ovmf_code, ovmf_vars = resolve_ovmf()
    with tempfile.TemporaryDirectory(prefix="nv23-m3-vvfat-") as tmp:
        esp = Path(tmp) / "esp"
        (esp / "EFI" / "BOOT").mkdir(parents=True)
        shutil.copyfile(efi_path, esp / "EFI" / "BOOT" / "BOOTX64.EFI")
        vars_path = Path(tmp) / "vars.fd"
        shutil.copyfile(ovmf_vars, vars_path)

        iommu = "--iommu" in qflags
        edu = "--edu" in qflags
        key = "--key" in qflags
        machine = "q35,accel=tcg" + (",kernel-irqchip=split" if iommu else "")
        args = [
            "qemu-system-x86_64", "-machine", machine, "-cpu", "max", "-m", "2G", "-smp", "1",
            "-display", "none", "-vga", "std", "-serial", "stdio", "-monitor", "none", "-net", "none",
            "-no-reboot",
            "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={ovmf_code}",
            "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}",
            "-drive", f"file=fat:ro:{esp},format=raw,readonly=on,if=virtio",
        ]
        if iommu:
            args += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
        if edu:
            args += ["-device", "edu"]

        log = bytearray()
        start = time.monotonic()
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        kind = "timeout"
        pressed = False
        returned_at = None
        try:
            while time.monotonic() - start < 120:
                if returned_at and time.monotonic() - returned_at > 2:
                    kind = "returned"
                    break
                if not sel.select(0.25):
                    if proc.poll() is not None:
                        kind = "qemu-exit"
                        break
                    continue
                chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    kind = "qemu-exit"
                    break
                log += chunk
                if key and not pressed and b"Holding for capture" in log:
                    time.sleep(0.5)
                    proc.stdin.write(b"\r")
                    proc.stdin.flush()
                    pressed = True
                if returned_at is None and b"Returning EFI_SUCCESS" in log:
                    returned_at = time.monotonic()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        log_path.write_bytes(log)
        return f"{kind} after {time.monotonic() - start:.0f} s, bytes={len(log)}"


def run_case(case, use_vvfat):
    name, tag, defs, media, qflags, must, must_not = case
    log_path = LOG_DIR / f"{name}.log"
    out_dir = ROOT / f"build/nv23-m3{tag}"
    if use_vvfat:
        qout = boot_vvfat(out_dir / "BOOTX64.EFI", log_path, qflags)
    else:
        r = subprocess.run(
            ["python3", "tests/bmb_qemu.py", str(out_dir / media), str(log_path), *qflags, "--timeout", "120"],
            cwd=ROOT, capture_output=True, text=True
        )
        qout = (r.stdout + r.stderr).strip()

    raw = log_path.read_bytes().decode("latin-1")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw).replace("\r", "")
    bad = []
    if not qout.startswith("returned"):
        bad.append(f"unexpected exit: {qout}")
    for line in must:
        if line not in text:
            bad.append(f"missing {line!r}")
    for line in must_not:
        if line in text:
            bad.append(f"unexpected {line!r}")
    return name, qout, bad


def main():
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    vvfat_opt = "--vvfat" in sys.argv
    if "--only" in sys.argv:
        idx = sys.argv.index("--only") + 1
        only = {x for x in sys.argv[idx:] if not x.startswith("--")}
        selected = [c for c in CASES if c[0] in only]
    else:
        selected = CASES

    use_vvfat = vvfat_opt or not has_iso_tools()
    if use_vvfat and not vvfat_opt:
        print("NOTE: mkfs.fat/mcopy/xorriso/sgdisk not all installed; using QEMU VVFAT boot fallback.")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    built = set()
    for name, tag, defs, media, *_ in selected:
        target = f"build/nv23-m3{tag}/BOOTX64.EFI" if use_vvfat else f"build/nv23-m3{tag}/{media}"
        if target in built:
            continue
        built.add(target)
        cmd = ["make", "-C", str(ROOT), target, f"NV23_M3_TAG={tag}", f"NV23_M3_DEFS={defs}"]
        if name == "nogpu-iso":
            cmd.append("NV23_M3_FW=0")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr, file=sys.stderr)
            sys.exit(1)

    fails = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        for name, qout, bad in ex.map(lambda c: run_case(c, use_vvfat), selected):
            if bad:
                fails += 1
                print(f"FAIL {name}: {qout} -> {bad}")
            else:
                print(f"PASS {name}: {qout}")

    print(f"{'PASS' if not fails else 'FAIL'}: {len(selected) - fails}/{len(selected)} nv23 M3 QEMU cases")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
