r"""QEMU/OVMF simulation test suite for AMD Navi 23 bare-metal M2 (zero GPU needed).

Usage: nv23_m2_sim_suite.py [--jobs N] [--only NAME ...]

Exercises full M2 bring-up under QEMU/OVMF with the QEMU edu PCI device
(1234:11e8) backing navi23_m2_sim.inc. In SIM builds, bar5_rd32, bar5_wr32,
and bar0_wr32_buf jump to in-image stubs, so this suite covers container
parsing, GPUVM table generation, PSP command sequencing (incl. SMC before
SETUP_TMR and CP_MEC size without jump table), DMA arena allocation/mapping
(including behind VT-d in m2-iommu), teardown verification (ring stopped and
both hubs disabled), and fault paths rather than PciIo.Mem.Read/Write.

Cases:
  - nogpu-iso:      hardware image with no Navi 23 -> clean X0 exit
  - m2-pass:        cold boot (BL loads KDB->SPL->SysDrv->SOS, KM ring, TOC,
                    SMC, TMR 6 MiB, 11 more IP FWs [9 RLC + MEC + SDMA0],
                    AUTOLOAD_RLC + RLC_RLCS_BOOTLOAD_STATUS wait, ASD,
                    teardown) -> PASS
  - m2-esp-read:    real esp_read_file path loading synthetic \NV23\*.BIN
                    containers (>64 KiB SOS exercises chunked read) -> PASS
  - m2-iommu:       same full M2 boot behind intel-iommu (VT-d) -> PASS
  - m2-sos-alive:   SOS already alive at boot (C2PMSG_81 != 0) -> PASS
  - m2-fault-2..10: TLB timeout, BL stuck, SOS dead, ring create err,
                    LOAD_TOC err, SETUP_TMR err, LOAD_IP_FW reject,
                    AUTOLOAD_RLC fence timeout, RLC_RLCS_BOOTLOAD_STATUS
                    timeout -> each reports exact step/reason AND runs B7
                    teardown cleanly!
"""
import concurrent.futures
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "build" / "qemu-nv23-m2"

SIM = "-DNV23_SIM -DNV23_HOLD_S=0"

PASS_CORE = [
    "B0 ok: Navi 23 PCI and BAR0/BAR5 ready.",
    "VRAM 8192 MiB",
    "B2 ok: IP_DISCOVERY parsed.",
    "parsed SMC=1 RLC items=9 MEC=2 SDMA=2",
    "B3 ok: SOS/TA/SMC/RLC/MEC/SDMA containers valid.",
    "B4 ok: DMA arena mapped, Bus Master enabled.",
    "GPUVM 4-level walk verified (2M VRAM + 4K sysmem), pages=5",
    "B5 ok: GFXHUB + MMHUB programmed and TLBs flushed.",
    "PSP KM ring created at GART 0x0",
    "PSP TMR setup ok, size=6291456 B",
    "PSP LOAD_IP_FW complete, count=12",
    "PSP ASD loaded",
    "B6 ok: PSP AUTOLOAD_RLC and ASD complete.",
    "B7 teardown complete: PSP ring stopped, VMHUBs off, Bus Master off, DMA freed.",
    "NV23 M2 PASS: PSP v11.0.12 + signed FW + GFXHUB/MMHUB GPUVM verified",
    "Exit X0: Returning EFI_SUCCESS.",
]

CASES = [
    ("nogpu-iso", "", "", "boot.iso", ["--key"],
     ["No Navi 23 GPU found.", "Exit X0: Returning EFI_SUCCESS."],
     ["NV23 M2 SIM", "NV23 M2 PASS", "NV23 M2 FAIL"]),
    ("m2-pass", "-sim", SIM, "boot.iso", ["--edu"],
     PASS_CORE + ["PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)"], ["NV23 M2 FAIL"]),
    ("m2-esp-read", "-sim-esp", f"{SIM} -DNV23_M2_ESP_TEST=1", "boot.iso", ["--edu", "--esp-fw"],
     PASS_CORE + ["PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)"], ["NV23 M2 FAIL"]),
    ("m2-iommu", "-sim", SIM, "boot.iso", ["--edu", "--iommu"],
     PASS_CORE + ["PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)"], ["NV23 M2 FAIL"]),
    ("m2-sos-alive", "-sim-f1", f"{SIM} -DNV23_M2_FAULT=1", "boot.iso", ["--edu"],
     PASS_CORE + ["PSP SOS already alive (C2PMSG_81 nonzero)"],
     ["NV23 M2 FAIL", "PSP BL loaded"]),
    ("m2-fault-2", "-sim-f2", f"{SIM} -DNV23_M2_FAULT=2", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B5 reason=tlb_timeout", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B5 ok", "NV23 M2 PASS"]),
    ("m2-fault-3", "-sim-f3", f"{SIM} -DNV23_M2_FAULT=3", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_bl", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-4", "-sim-f4", f"{SIM} -DNV23_M2_FAULT=4", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_sos", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-5", "-sim-f5", f"{SIM} -DNV23_M2_FAULT=5", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_ring", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-6", "-sim-f6", f"{SIM} -DNV23_M2_FAULT=6", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_toc", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-7", "-sim-f7", f"{SIM} -DNV23_M2_FAULT=7", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_tmr", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-8", "-sim-f8", f"{SIM} -DNV23_M2_FAULT=8", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_ipfw", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-9", "-sim-f9", f"{SIM} -DNV23_M2_FAULT=9", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_autoload", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-10", "-sim-f10", f"{SIM} -DNV23_M2_FAULT=10", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_autoload", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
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


def make_synth_nv23_fws(dst_dir):
    """Write 6 synthetic dimgrey_cavefish-shaped containers for esp_read_file test.
    SOS.BIN is >64 KiB (70 KiB) so esp_read_file's chunked read loop runs twice.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    # 1. SOS v1.3 (70 KiB total: uoff=256, SysDrv 512 B, SOS 512 B, TOC 256 B, KDB 256 B, SPL 256 B + pad)
    sos = bytearray(71680)
    struct.pack_into("<IIHHHHIII", sos, 0, len(sos), 116, 1, 3, 0, 0, 0x00230b09, 1792, 256)
    struct.pack_into("<III", sos, 32, 0, 512, 512)           # PSP_V13_SOS_DESC
    struct.pack_into("<III", sos, 44, 3, 1024, 256)          # PSP_V13_TOC_DESC
    struct.pack_into("<III", sos, 56, 0x01002300, 1280, 256) # PSP_V13_KDB_DESC
    struct.pack_into("<III", sos, 68, 0x01002300, 1536, 256) # PSP_V13_SPL_DESC
    (dst_dir / "SOS.BIN").write_bytes(sos)
    # 2. TA v2.0 (ASD at 256, size 512)
    ta = bytearray(768)
    struct.pack_into("<IIHHHHIII", ta, 0, 768, 52, 2, 0, 0, 0, 0, 512, 256)
    struct.pack_into("<I", ta, 32, 1)
    struct.pack_into("<IIII", ta, 36, 1, 0x21000119, 0, 512)
    (dst_dir / "TA.BIN").write_bytes(ta)
    # 3. RLC v2.4 (RLC_G 256 B + 8 sub-blobs x 128 B = 9 items, matching SIM count=12 total)
    rlc = bytearray(1536)
    struct.pack_into("<IIHHHHIII", rlc, 0, 1536, 244, 2, 4, 0, 0, 0x56, 256, 256)
    for off_sz, off_pos, data_off in [
        (116, 120, 512),   # CNTL
        (132, 136, 640),   # GPM
        (148, 152, 768),   # SRM
        (156, 160, 896),   # IRAM
        (164, 168, 1024),  # DRAM
        (204, 208, 1152),  # GTAP
        (212, 216, 1280),  # SE0
        (220, 224, 1408),  # SE1
    ]:
        struct.pack_into("<I", rlc, off_sz, 128)
        struct.pack_into("<I", rlc, off_pos, data_off)
    (dst_dir / "RLC.BIN").write_bytes(rlc)
    # 4. MEC v1.0 (1024 B array, 32 dw JT -> main=896 B matching SIM_MEC_MAIN_SIZE)
    mec = bytearray(1280)
    struct.pack_into("<IIHHHHIII", mec, 0, 1280, 44, 1, 0, 0, 0, 0x86, 1024, 256)
    struct.pack_into("<II", mec, 36, 224, 32)
    (dst_dir / "MEC.BIN").write_bytes(mec)
    # 5. SDMA v1.0 (1024 B array, 32 dw JT at offsets 40/44)
    sdma = bytearray(1280)
    struct.pack_into("<IIHHHHIII", sdma, 0, 1280, 48, 1, 0, 0, 0, 0x50, 1024, 256)
    struct.pack_into("<II", sdma, 40, 224, 32)
    (dst_dir / "SDMA.BIN").write_bytes(sdma)
    # 6. SMC v2.0 (256 B payload)
    smc = bytearray(512)
    struct.pack_into("<IIHHHHIII", smc, 0, 512, 44, 2, 0, 0, 0, 0x003b3200, 256, 256)
    (dst_dir / "SMC.BIN").write_bytes(smc)


def boot_vvfat(efi_path, log_path, qflags):
    import selectors
    import time

    ovmf_code, ovmf_vars = resolve_ovmf()
    with tempfile.TemporaryDirectory(prefix="nv23-m2-vvfat-") as tmp:
        esp = Path(tmp) / "esp"
        (esp / "EFI" / "BOOT").mkdir(parents=True)
        shutil.copyfile(efi_path, esp / "EFI" / "BOOT" / "BOOTX64.EFI")
        if "--esp-fw" in qflags:
            make_synth_nv23_fws(esp / "NV23")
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
    out_dir = ROOT / f"build/nv23-m2{tag}"
    if use_vvfat:
        qout = boot_vvfat(out_dir / "BOOTX64.EFI", log_path, qflags)
    else:
        media_path = out_dir / media
        clean_flags = [f for f in qflags if f != "--esp-fw"]
        if "--esp-fw" in qflags:
            with tempfile.TemporaryDirectory(prefix="nv23-m2-espfw-") as tmp:
                fw_dir = Path(tmp) / "NV23"
                make_synth_nv23_fws(fw_dir)
                esp_img = Path(tmp) / "esp.img"
                shutil.copyfile(out_dir / "optical" / "esp.img", esp_img)
                subprocess.run(["mmd", "-i", str(esp_img), "::/NV23"], check=True)
                for fn in ("SOS.BIN", "TA.BIN", "SMC.BIN", "RLC.BIN", "MEC.BIN", "SDMA.BIN"):
                    subprocess.run(["mcopy", "-i", str(esp_img), str(fw_dir / fn), f"::/NV23/{fn}"], check=True)
                opt_dir = Path(tmp) / "optical"
                opt_dir.mkdir()
                shutil.move(str(esp_img), str(opt_dir / "esp.img"))
                media_path = Path(tmp) / "boot.iso"
                subprocess.run(["xorriso", "-as", "mkisofs", "-quiet", "-V", "LLMASM", "-e", "esp.img",
                                "-no-emul-boot", "-o", str(media_path), str(opt_dir)], check=True)
                r = subprocess.run(
                    ["python3", "tests/bmb_qemu.py", str(media_path), str(log_path), *clean_flags, "--timeout", "120"],
                    cwd=ROOT, capture_output=True, text=True
                )
        else:
            r = subprocess.run(
                ["python3", "tests/bmb_qemu.py", str(media_path), str(log_path), *clean_flags, "--timeout", "120"],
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
        target = f"build/nv23-m2{tag}/BOOTX64.EFI" if use_vvfat else f"build/nv23-m2{tag}/{media}"
        if target in built:
            continue
        built.add(target)
        cmd = ["make", "-C", str(ROOT), target, f"NV23_M2_TAG={tag}", f"NV23_M2_DEFS={defs}"]
        if name == "nogpu-iso":
            cmd.append("NV23_M2_FW=0")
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

    print(f"{'PASS' if not fails else 'FAIL'}: nv23 M2 QEMU/OVMF sim suite ({len(selected) - fails}/{len(selected)})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
