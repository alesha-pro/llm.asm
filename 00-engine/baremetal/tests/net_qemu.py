"""Boot a bare-metal network image in QEMU/OVMF (x86_64 q35, TCG) with one NIC.

usage: net_qemu.py MEDIA LOG [--nic MODEL] [--rom] [--fwd PORT] [--until TEXT]
                   [--on TEXT --run CMD] [--timeout S] [--mem SIZE]

MEDIA is a .iso (virtual optical drive, as on the Comet) or a .img (USB disk).
--nic    QEMU NIC model (e1000, e1000e, igb); repeat for more NICs; default e1000
--rom    keep QEMU's iPXE option ROM on the NIC (default: romfile="", so the
         firmware has no driver for it, like a bare-metal host with its network stack off)
--fwd    host TCP port forwarded to guest port 8080 (slirp hostfwd)
--send   after --run finishes, type TEXT on the serial console
--until  stop when the serial output holds TEXT (after --run has finished)
--on/--run  when the serial output holds TEXT, run CMD in a shell on the host,
         print its output and keep it in LOG (LOG is written as output arrives,
         so CMD can read it)
--mem    guest RAM (default 2G)
--pcap   write the first NIC's frames to this pcap file
--edu    add QEMU's edu PCI device (1234:11e8), the GPU stand-in of the M3 sim
The run also ends when the guest resets (-no-reboot) or at --timeout.
Prints the exit kind; writes the serial transcript (ANSI escapes kept) to LOG.
"""
import argparse
import os
import selectors
import shutil
import subprocess
import tempfile
import threading
import time

QEMU_SHARE = "/opt/homebrew/share/qemu"
ap = argparse.ArgumentParser()
ap.add_argument("media")
ap.add_argument("log")
ap.add_argument("--nic", action="append")
ap.add_argument("--rom", action="store_true")
ap.add_argument("--fwd", type=int)
ap.add_argument("--until")
ap.add_argument("--on")
ap.add_argument("--run")
ap.add_argument("--send")
ap.add_argument("--timeout", type=float, default=240)
ap.add_argument("--mem", default="2G")
ap.add_argument("--pcap")
ap.add_argument("--edu", action="store_true")
a = ap.parse_args()

work = tempfile.mkdtemp(prefix="net-qemu-", dir=os.environ.get("TMPDIR"))
vars_path = os.path.join(work, "vars.fd")
shutil.copyfile(os.path.join(QEMU_SHARE, "edk2-i386-vars.fd"), vars_path)
net = []
for i, model in enumerate(a.nic or ["e1000"]):
    fwd = f",hostfwd=tcp:127.0.0.1:{a.fwd}-:8080" if a.fwd and i == 0 else ""
    net += ["-netdev", f"user,id=n{i}{fwd}",
            "-device", f"{model},netdev=n{i},mac=52:54:00:12:34:5{6 + i}" + ("" if a.rom else ",romfile=")]
    if a.pcap and i == 0:
        net += ["-object", f"filter-dump,id=d{i},netdev=n{i},file={a.pcap},maxlen=96"]
args = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max", "-m", a.mem, "-smp", "1",
        "-display", "none", "-vga", "std", "-serial", "stdio", "-monitor", "none", "-no-reboot",
        *net,
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={QEMU_SHARE}/edk2-x86_64-code.fd",
        "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}"]
if a.edu:
    args += ["-device", "edu"]
if a.media.endswith(".iso"):
    args += ["-drive", f"if=none,id=cd,format=raw,readonly=on,media=cdrom,file={a.media}",
             "-device", "ide-cd,drive=cd,bootindex=1"]
else:
    args += ["-device", "qemu-xhci", "-drive", f"if=none,id=usb,format=raw,snapshot=on,file={a.media}",
             "-device", "usb-storage,drive=usb,bootindex=1"]

log = bytearray()
logf = open(a.log, "wb")
lock = threading.Lock()
start = time.monotonic()
proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
sel = selectors.DefaultSelector()
sel.register(proc.stdout, selectors.EVENT_READ)
kind = "timeout"
host_done = threading.Event()


def run_host():
    out = subprocess.run(a.run, shell=True, capture_output=True, text=True, timeout=600)
    text = f"\n=== host: {a.run}\n{out.stdout}{out.stderr}=== host exit {out.returncode}\n"
    print(text, end="", flush=True)
    with lock:
        log.extend(text.encode())
        logf.write(text.encode())
        logf.flush()
    host_done.set()


started = False
sent = False
try:
    while time.monotonic() - start < a.timeout:
        if a.until and a.until.encode() in log and (not a.run or host_done.is_set()):
            kind = "until"
            break
        if a.send and not sent and host_done.is_set():
            proc.stdin.write(a.send.encode())
            proc.stdin.flush()
            sent = True
        if not sel.select(0.5):
            if proc.poll() is not None:
                kind = "qemu-exit"
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            kind = "qemu-exit"
            break
        with lock:
            log.extend(chunk)
            logf.write(chunk)
            logf.flush()
        if a.run and not started and a.on.encode() in log:
            started = True
            threading.Thread(target=run_host, daemon=True).start()
finally:
    end = time.monotonic()
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    shutil.rmtree(work, ignore_errors=True)
logf.close()
print(f"{kind} after {end - start:.0f} s, bytes={len(log)}, rc={proc.returncode}")
