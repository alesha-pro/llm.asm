"""QEMU/OVMF simulation test suite for AMD Navi 23 bare-metal M1 (zero GPU needed).

Usage: nv23_sim_suite.py [--jobs N] [--only NAME ...]

Builds each M1 case with make, boots it under QEMU/OVMF via tests/bmb_qemu.py
(reusing QEMU's edu PCI device 1234:11e8 for NV23_SIM cases), and validates the
serial transcript and clean EFI_SUCCESS exit (Exit X0). In SIM builds,
bar5_rd32 and bar0_rd32_buf jump to in-image stubs, so this suite covers
enumeration, BAR resolution, the parser, and fault paths rather than
PciIo.Mem.Read (m1-iommu does not exercise MMIO behind VT-d).

Cases:
  nogpu-iso      hardware RO image on ISO, no Navi 23 GPU -> No Navi 23 GPU, X0
  nogpu-img      hardware RO image on GPT USB img, no GPU -> No Navi 23 GPU, X0
  m1-pass        SIM ReBAR 8 GiB RO boot -> all 12 core IPs + B3 MMIO audit, PASS
  m1-iommu       SIM ReBAR 8 GiB behind intel-iommu (VT-d) -> PASS
  m1-mmidx-pass  SIM non-ReBAR 256 MiB with NV23_ALLOW_MM_INDEX=1 -> MM_INDEX PASS
  m1-fault-1..9  all 9 fault-injection paths (PCI decode off, dead MMIO, memsize=0,
                 bad sig, bad binary/table checksum, truncated IP, missing MP0,
                 non-ReBAR rejected in strict RO build)
"""
import concurrent.futures
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "build" / "qemu-nv23"

SIM = "-DNV23_SIM -DNV23_HOLD_S=0"

PASS_LINES = [
    "BAR0 MEM PREF base=0000002C00000000 len=0000000200000000",
    "BAR2 MEM PREF base=0000002E00000000 len=0000000010000000",
    "BAR5 MEM base=00000000DE100000 len=0000000000100000",
    "B0 ok: Navi 23 PCI and BAR0/BAR5 verified.",
    "VRAM 8192 MiB, ReBAR=yes, disc_vram_off=00000001FFFF0000",
    "IFWI MP0_C2PMSG_33=80000000",
    "B1 ok: VRAM size and BAR5 MMIO live.",
    "IP_DISCOVERY read via BAR0 (read-only)",
    "IP_DISCOVERY bin v1.0",
    "dies=1 total_ips=16 umc=4",
    "GC      v10.3.4 bases=4 [00001260 0000A000 0001C000 02402C00]",
    "SDMA0   v5.2.4 bases=4 [00001260 0000A000 0001C000 02402C00]",
    "MP0     v11.0.12 bases=5 [00016000 00DC0000 00E00000 00E40000 0243FC00]",
    "MMHUB   v2.1.1 bases=2 [0001A000 02408800]",
    "NBIF    v3.3.2 bases=6 [00000000 00000014 00000D20 00010400 0241B000 04040000]",
    "B2 ok: IP_DISCOVERY checksums and core IPs verified.",
    "NBIF.RCC_MEMSIZE @BAR5+00378C = 00002000",
    "GC.GRBM_STATUS @BAR5+008010 = 00003028",
    "MMHUB.FB_LOC_BASE @BAR5+06A1B0 = 00008000",
    "MP0.C2PMSG_37 @BAR5+058194 = 00230B09",
    "B3 ok: IP-resolved BAR5 audit complete.",
    "NV23 M1 PASS: PCI/BAR/MMIO + IP_DISCOVERY verified (read-only)",
    "Exit X0: Returning EFI_SUCCESS.",
]

MMIDX_PASS_LINES = [
    "VRAM 8192 MiB, ReBAR=no, disc_vram_off=00000001FFFF0000",
    "IP_DISCOVERY read via MM_INDEX (indirect)",
    "GC      v10.3.4 bases=4 [00001260 0000A000 0001C000 02402C00]",
    "MP0     v11.0.12 bases=5 [00016000 00DC0000 00E00000 00E40000 0243FC00]",
    "NBIF.RCC_MEMSIZE @BAR5+00378C = 00002000",
    "NV23 M1 PASS: PCI/BAR/MMIO + IP_DISCOVERY verified (mm_index)",
    "Exit X0: Returning EFI_SUCCESS.",
]

# (name, tag, defs, media, qflags, must_contain, must_not_contain)
CASES = [
    ("nogpu-iso", "", "", "boot.iso", ["--key"],
     ["No Navi 23 GPU found.", "Exit X0: Returning EFI_SUCCESS."],
     ["NV23 SIM", "NV23 M1 PASS", "NV23 M1 FAIL"]),
    ("nogpu-img", "", "", "boot.img", ["--key"],
     ["No Navi 23 GPU found.", "Exit X0: Returning EFI_SUCCESS."],
     ["NV23 SIM", "NV23 M1 PASS", "NV23 M1 FAIL"]),
    ("m1-pass", "-sim", SIM, "boot.iso", ["--edu"],
     PASS_LINES, ["NV23 M1 FAIL"]),
    ("m1-iommu", "-sim", SIM, "boot.iso", ["--edu", "--iommu"],
     PASS_LINES, ["NV23 M1 FAIL"]),
    ("m1-mmidx-pass", "-sim-mmidx", f"{SIM} -DNV23_ALLOW_MM_INDEX=1 -DNV23_FAULT=9", "boot.iso", ["--edu"],
     MMIDX_PASS_LINES, ["NV23 M1 FAIL", "read via BAR0"]),
    ("m1-fault-1", "-sim-f1", f"{SIM} -DNV23_FAULT=1", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B0 reason=mem_decode_off", "Exit X0: Returning EFI_SUCCESS."], ["B0 ok", "NV23 M1 PASS"]),
    ("m1-fault-2", "-sim-f2", f"{SIM} -DNV23_FAULT=2", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B1 reason=mmio_dead", "Exit X0: Returning EFI_SUCCESS."], ["B1 ok", "NV23 M1 PASS"]),
    ("m1-fault-3", "-sim-f3", f"{SIM} -DNV23_FAULT=3", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B1 reason=memsize_bad", "Exit X0: Returning EFI_SUCCESS."], ["B1 ok", "NV23 M1 PASS"]),
    ("m1-fault-4", "-sim-f4", f"{SIM} -DNV23_FAULT=4", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B2 reason=parse_err code=3", "Exit X0: Returning EFI_SUCCESS."], ["B2 ok", "NV23 M1 PASS"]),
    ("m1-fault-5", "-sim-f5", f"{SIM} -DNV23_FAULT=5", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B2 reason=parse_err code=6", "Exit X0: Returning EFI_SUCCESS."], ["B2 ok", "NV23 M1 PASS"]),
    ("m1-fault-6", "-sim-f6", f"{SIM} -DNV23_FAULT=6", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B2 reason=parse_err code=9", "Exit X0: Returning EFI_SUCCESS."], ["B2 ok", "NV23 M1 PASS"]),
    ("m1-fault-7", "-sim-f7", f"{SIM} -DNV23_FAULT=7", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B2 reason=parse_err code=13", "Exit X0: Returning EFI_SUCCESS."], ["B2 ok", "NV23 M1 PASS"]),
    ("m1-fault-8", "-sim-f8", f"{SIM} -DNV23_FAULT=8", "boot.iso", ["--edu"],
     ["NV23 M1 FAIL step=B2 reason=parse_err code=14", "Exit X0: Returning EFI_SUCCESS."], ["B2 ok", "NV23 M1 PASS"]),
    ("m1-fault-9", "-sim-f9", f"{SIM} -DNV23_FAULT=9", "boot.iso", ["--edu"],
     ["VRAM 8192 MiB, ReBAR=no", "NV23 M1 FAIL step=B2 reason=norebar_ro", "Exit X0: Returning EFI_SUCCESS."],
     ["B2 ok", "NV23 M1 PASS"]),
]


def has_iso_tools():
    return all(shutil.which(t) for t in ("mkfs.fat", "mcopy", "mmd", "xorriso", "sgdisk"))


OVMF_PAIRS = [
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_VARS.fd"),
]


def resolve_ovmf():
    for c, v in OVMF_PAIRS:
        if Path(c).exists() and Path(v).exists():
            return c, v
    raise FileNotFoundError("OVMF firmware not found")


def boot_vvfat(efi_path, log_path, qflags):
    """Fallback boot using QEMU's built-in VVFAT when mkfs.fat/xorriso are not installed."""
    import selectors
    import time

    ovmf_code, ovmf_vars = resolve_ovmf()
    with tempfile.TemporaryDirectory(prefix="nv23-vvfat-") as tmp:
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
    out_dir = ROOT / f"build/nv23-m1{tag}"
    if use_vvfat:
        efi_path = out_dir / "BOOTX64.EFI"
        qout = boot_vvfat(efi_path, log_path, qflags)
    else:
        media_path = out_dir / media
        r = subprocess.run(
            ["python3", "tests/bmb_qemu.py", str(media_path), str(log_path), *qflags, "--timeout", "120"],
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

    # Build all required targets sequentially so make never races on shared directories
    built = set()
    for name, tag, defs, media, *_ in selected:
        target = f"build/nv23-m1{tag}/BOOTX64.EFI" if use_vvfat else f"build/nv23-m1{tag}/{media}"
        if target in built:
            continue
        built.add(target)
        cmd = ["make", "-C", str(ROOT), target, f"NV23_TAG={tag}", f"NV23_DEFS={defs}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL build {target}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
            sys.exit(1)

    fails = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(run_case, c, use_vvfat) for c in selected]
        for fut in futs:
            name, qout, bad = fut.result()
            if bad:
                fails += 1
                print(f"FAIL {name}: {qout}")
                for b in bad:
                    print(f"  - {b}")
            else:
                print(f"PASS {name}: {qout}")

    print(f"{'PASS' if not fails else 'FAIL'}: nv23 M1 QEMU/OVMF sim suite ({len(selected) - fails}/{len(selected)})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
