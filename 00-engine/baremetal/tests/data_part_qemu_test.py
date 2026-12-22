#!/usr/bin/env python3
"""QEMU proof of the USB image layout with a data partition (qwen35/pack_usb.sh).

    data_part_qemu_test.py MODEL.gguf EFI GSP.DAT [WORKDIR]

EFI  BOOTX64_QWEN35.EFI (make data-part-test builds it)

Packs an image for each data partition size and boots it on q35 + OVMF + qemu-xhci with no GPU.
The loader must find the models behind the data partition, whatever its size, and at the fixed
place when no partition has their name.
"""
import os, shutil, socket, subprocess, sys, tempfile, time

gguf, efi, gsp = (os.path.abspath(a) for a in sys.argv[1:4])
work = os.path.abspath(sys.argv[4] if len(sys.argv) > 4 else "build/qemu_data")
BM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVMF_CODE = os.environ.get("OVMF_CODE") or next(
    (p for p in ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_CODE.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
)
OVMF_VARS = os.environ.get("OVMF_VARS") or next(
    (p for p in ("/usr/share/OVMF/OVMF_VARS_4M.fd", "/usr/share/OVMF/OVMF_VARS.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
)
ACCEL_MODE = os.environ.get("DATA_PART_ACCEL", "auto")
USE_KVM = (ACCEL_MODE == "kvm") or (ACCEL_MODE == "auto" and os.access("/dev/kvm", os.R_OK | os.W_OK))
QEMU_ACCEL = ["-machine", "q35,accel=kvm", "-cpu", "host"] if USE_KVM else ["-machine", "q35,accel=tcg", "-cpu", "max"]
MIB = 1 << 20

shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
disk = work + "/disk.img"

def tool(*cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, MTOOLS_SKIP_CHECK="1"))
    return p.returncode, p.stdout

def pack(*opts):
    if os.path.exists(disk): os.unlink(disk)
    p = subprocess.run(["bash", "qwen35/pack_usb.sh", gguf, disk, efi, gsp, "", *opts], cwd=BM, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode: raise SystemExit("pack_usb.sh failed: " + p.stdout.decode())

def boot(name, cmds):
    """Boot the image, type the commands; -> the serial text."""
    out = f"{work}/{name}"; os.makedirs(out); shutil.copy(OVMF_VARS, out + "/vars.fd")
    sock_tmp = tempfile.mkdtemp(prefix="llm_q_", dir="/tmp") if len(os.fsencode(out + "/serial.sock")) >= 100 else None
    sock_dir = sock_tmp or out
    ram = "2G" if os.path.getsize(gguf) < 256 * MIB else "4G"
    q = subprocess.Popen(["qemu-system-x86_64", *QEMU_ACCEL, "-m", ram, "-smp", "2",
        "-display", "none", "-vga", "std", "-no-reboot",
        "-chardev", f"socket,id=ser0,path={sock_dir}/serial.sock,server=on,wait=off,logfile={out}/serial.log", "-serial", "chardev:ser0",
        "-monitor", f"unix:{sock_dir}/mon.sock,server,nowait",
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={OVMF_CODE}",
        "-drive", f"if=pflash,unit=1,format=raw,file={out}/vars.fd",
        "-drive", f"if=none,id=stick,format=raw,file={disk}",
        "-netdev", "user,id=n0", "-device", "e1000,netdev=n0",
        "-device", "qemu-xhci,id=xhci", "-device", "usb-kbd,bus=xhci.0", "-device", "usb-storage,bus=xhci.0,drive=stick,bootindex=1"],
        stdout=subprocess.DEVNULL, stderr=open(out + "/qemu.err", "w"))
    def conn(p):
        for _ in range(100):
            try:
                s = socket.socket(socket.AF_UNIX); s.connect(p); s.settimeout(0.2); return s
            except OSError: time.sleep(0.2)
        raise SystemExit(f"{name}: QEMU did not start: " + open(out + "/qemu.err").read())
    try:
        ser, mon = conn(sock_dir + "/serial.sock"), conn(sock_dir + "/mon.sock"); log = b""
        def pump(sec, prompts=0):                       # always read: an unread socket stalls the guest
            nonlocal log
            t = time.time()
            while time.time() - t < sec:
                try: log += ser.recv(65536)
                except socket.timeout: pass
                if prompts and log.count(b"m0> ") >= prompts: return True
                if prompts and b"M0 ERROR" in log: return False
            return False
        if not pump(300, 1): raise SystemExit(f"{name}: no shell prompt (see {out}/serial.log)\n" + log.decode(errors="replace")[-1500:])
        for c in cmds:
            n = log.count(b"m0> ")
            for ch in c + "\r":
                ser.send(ch.encode()); pump(0.05)
            if not pump(60, n + 1): raise SystemExit(f"{name}: '{c}' did not return (see {out}/serial.log)")
        mon.sendall(b"quit\n"); q.wait(timeout=10)
    finally:
        if q.poll() is None: q.kill()
        if sock_tmp: shutil.rmtree(sock_tmp, ignore_errors=True)
    return log.decode(errors="replace").replace("\r", "")

def check(what, cond, text):
    if not cond: raise SystemExit(f"FAIL {what}\n{text[-2500:]}")

for label, opts, models_at in (("default", (), 104), ("256 MiB", ("--data-mib", "256"), 360),
                               ("16 MiB", ("--data-mib", "16"), 120), ("1 GiB", ("--data-mib", "1024"), 1128)):
    pack(*opts)
    with open(disk, "rb") as f:
        f.seek(models_at * MIB); check(f"{label}: the models are at {models_at} MiB in the image", f.read(8) == b"ASMLGGUF", "")
    t = boot(label.replace(" ", ""), [])
    check(f"{label}: the loader found and loaded the model", "GGUF v3 loaded into RAM OK!" in t, t)
    print(f"ok {label:8} models at {models_at} MiB")

# No partition of that name (as on the DVD image, which has no GPT): the fixed place.
pack("--data-mib", "0")
rc, out = tool("sgdisk", "-c", "2:SOMETHING_ELSE", disk)
check("renamed", rc == 0, out.decode())
t = boot("fixed", [])
check("no partition named LLM_ASM_GGUF: the model is found at 104 MiB", "GGUF v3 loaded into RAM OK!" in t, t)
print("ok fixed    models at 104 MiB, in a partition of another name")
# And a table that names a partition without models must not stop the one at the fixed place.
pack("--data-mib", "0")
rc, out = tool("sgdisk", "-c", "1:LLM_ASM_GGUF", "-c", "2:SOMETHING_ELSE", disk)
check("renamed", rc == 0, out.decode())
t = boot("misnamed", [])
check("the name on a partition without models: still found at 104 MiB", "GGUF v3 loaded into RAM OK!" in t, t)
print("ok misnamed the name is on the wrong partition")
os.unlink(disk)
print("data_part_qemu_test: all cases pass")
