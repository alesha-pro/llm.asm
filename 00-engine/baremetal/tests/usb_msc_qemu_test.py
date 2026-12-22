#!/usr/bin/env python3
"""QEMU proof of the USB mass-storage driver (drivers/usb_storage, drivers/usb_xhci/xhci_bulk.inc).

    usb_msc_qemu_test.py IMAGE EFI [WORKDIR]

IMAGE  a USB disk image from `make usb-img` (it is copied; the copy is written to)
EFI    BOOTX64_QWEN35.EFI built with -DUSB_MSC_SELFTEST (make usb-msc-test builds it)

Each case boots the copy on q35 + OVMF + qemu-xhci with no GPU, waits for the m0> shell and
runs `disktest`, which writes and reads back 20 blocks in the gap before the first partition,
makes the drive stall a transfer and recovers. Then the blocks are checked in the image file.
Cases: the stick on a SuperSpeed root port; behind a full-speed hub with the keyboard; an
unrelated stick ahead of it; on another controller than the keyboard, and on a controller
with no USB keyboard at all (not supported: must boot and say so); plugged in after boot; and `fattest`, which writes files on the boot
partition that fsck.fat and mtools then check. Commands are typed on the USB keyboard where the
case says so: its reports share the event ring with the drive's transfers.
"""
import hashlib, os, shutil, socket, subprocess, sys, tempfile, time

img, efi = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
work = os.path.abspath(sys.argv[3] if len(sys.argv) > 3 else "build/usbmsc/qemu")
OVMF_CODE = os.environ.get("OVMF_CODE") or next(
    (p for p in ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_CODE.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
)
OVMF_VARS = os.environ.get("OVMF_VARS") or next(
    (p for p in ("/usr/share/OVMF/OVMF_VARS_4M.fd", "/usr/share/OVMF/OVMF_VARS.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
)
ACCEL_MODE = os.environ.get("USB_MSC_ACCEL", "auto")
USE_KVM = (ACCEL_MODE == "kvm") or (ACCEL_MODE == "auto" and os.access("/dev/kvm", os.R_OK | os.W_OK))
QEMU_ACCEL = ["-machine", "q35,accel=kvm", "-cpu", "host"] if USE_KVM else ["-machine", "q35,accel=tcg", "-cpu", "max"]
QEMU_RAM = "2G" if os.path.getsize(img) < (512 << 20) else "4G"
PATTERN = bytes((i * 7 + 3) & 0xff for i in range(20 * 512))
TEST_LBA = 1000
XHCI = "-device qemu-xhci,id=xhci"
STICK = "-device usb-storage,bus=xhci.0,drive=stick"
VIRTIO = "-device virtio-blk-pci,drive=boot,bootindex=1"     # firmware boots the same image from here

shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
disk, other = work + "/disk.img", work + "/other.img"
subprocess.run(["cp", "--sparse=always", img, disk], check=True)
subprocess.run(["mcopy", "-o", "-i", disk + "@@1048576", efi, "::/EFI/BOOT/BOOTX64.EFI"], check=True)
with open(other, "wb") as f: f.truncate(16 << 20)
subprocess.run(["mkfs.fat", "-F", "16", other], check=True, stdout=subprocess.DEVNULL)

def wipe():
    with open(disk, "r+b") as f: f.seek(TEST_LBA * 512); f.write(bytes(len(PATTERN)))
def on_disk():
    with open(disk, "rb") as f:
        f.seek((TEST_LBA - 1) * 512); d = f.read(22 * 512)
    return d[512:-512] == PATTERN and d[:512] == bytes(512) and d[-512:] == bytes(512)

def run(name, devs, cmds):
    out = f"{work}/{name}"; os.makedirs(out); shutil.copy(OVMF_VARS, out + "/vars.fd")
    sock_tmp = tempfile.mkdtemp(prefix="llm_q_", dir="/tmp") if len(os.fsencode(out + "/serial.sock")) >= 100 else None
    sock_dir = sock_tmp or out
    q = subprocess.Popen(["qemu-system-x86_64", *QEMU_ACCEL, "-m", QEMU_RAM, "-smp", "2",
        "-display", "none", "-vga", "std", "-no-reboot",
        "-chardev", f"socket,id=ser0,path={sock_dir}/serial.sock,server=on,wait=off,logfile={out}/serial.log", "-serial", "chardev:ser0",
        "-monitor", f"unix:{sock_dir}/mon.sock,server,nowait",
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={OVMF_CODE}",
        "-drive", f"if=pflash,unit=1,format=raw,file={out}/vars.fd",
        "-drive", f"if=none,id=stick,format=raw,file={disk},file.locking=off",
        "-drive", f"if=none,id=boot,format=raw,readonly=on,file={disk},file.locking=off",
        "-drive", f"if=none,id=other,format=raw,file={other}",
        "-netdev", "user,id=n0", "-device", "e1000,netdev=n0", *devs.split()],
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
        def hmp(cmd, wait=0.12):
            mon.sendall(cmd.encode() + b"\n"); t = time.time()
            while time.time() - t < wait:
                try: mon.recv(65536)
                except socket.timeout: pass
            pump(0.03)
        if not pump(240, 1): raise SystemExit(f"{name}: no shell prompt (see {out}/serial.log)")
        for c in cmds:
            n = log.count(b"m0> ")
            if c.startswith("mon:"): hmp(c[4:], 3); continue
            if c.startswith("usb:"):
                for ch in c[4:]: hmp("sendkey " + ch)
                hmp("sendkey ret")
            else:
                for ch in c + "\r":
                    ser.send(ch.encode()); pump(0.05)
            if not pump(60, n + 1): raise SystemExit(f"{name}: '{c}' did not return (see {out}/serial.log)")
        mon.sendall(b"quit\n"); q.wait(timeout=10)
    finally:
        if q.poll() is None: q.kill()
        if sock_tmp: shutil.rmtree(sock_tmp, ignore_errors=True)
    return log.decode(errors="replace").replace("\r", "")

def check(name, cond, text):
    if not cond: raise SystemExit(f"FAIL {name}\n{text[-1500:]}")

def usb_line(text): return next((l for l in text.split("\n") if l.startswith("USB: xHCI") and " ports " in l), "")

def gpt_part(want_name):
    with open(disk, "rb") as f:
        f.seek(512); hdr = f.read(512)
        if hdr[:8] != b"EFI PART": return None
        ent_lba = int.from_bytes(hdr[72:80], "little")
        ent_cnt = min(int.from_bytes(hdr[80:84], "little"), 128)
        ent_sz = int.from_bytes(hdr[84:88], "little")
        f.seek(ent_lba * 512); raw = f.read(ent_cnt * ent_sz)
    for i in range(ent_cnt):
        e = raw[i * ent_sz:(i + 1) * ent_sz]
        if e[:16] == bytes(16): continue
        name = e[56:128].decode("utf-16le", errors="ignore").split("\x00", 1)[0]
        if name == want_name:
            first = int.from_bytes(e[32:40], "little")
            last = int.from_bytes(e[40:48], "little")
            return first, last - first + 1
    return None

DATA_PART = gpt_part("LLM_ASM_DATA")
ESP_PART = gpt_part("LLM_ASM_ESP") or (2048, 100 * 2048)
TARGET_PART = DATA_PART or ESP_PART
TARGET_LABEL = f"data partition at block {DATA_PART[0]}" if DATA_PART else f"boot partition at block {ESP_PART[0]}"
TARGET_MIB = TARGET_PART[1] >> 11
TARGET_FAT = "FAT16" if (DATA_PART and TARGET_MIB < 64) else "FAT32"
TARGET_FS = f"({TARGET_MIB} MiB, {TARGET_FAT})"

def extract_part(loc, name):
    with open(disk, "rb") as f:
        f.seek(loc[0] * 512); data = f.read(loc[1] * 512)
    path = work + "/" + name
    with open(path, "wb") as f: f.write(data)
    return path, hashlib.sha256(data).hexdigest()

wipe()
t = run("superspeed", f"{XHCI} -device usb-kbd,bus=xhci.0 {STICK},bootindex=1", ["disktest", "usb:disk", "usb:disktest"])
check("superspeed: found", ":S" in usb_line(t) and ":K" in usb_line(t), t)
check("superspeed: disktest, twice, the second typed on the USB keyboard", t.count("DISKTEST PASS") == 2, t)
check("superspeed: the image has the blocks", on_disk(), t)
check("superspeed: disk line", t.count(TARGET_LABEL) >= 2, t)
print("ok superspeed    ", usb_line(t))

wipe()
t = run("hub", f"{XHCI} {VIRTIO} -device usb-hub,bus=xhci.0,port=1,id=h -device usb-kbd,bus=xhci.0,port=1.1 {STICK},port=1.2", ["usb:disktest"])
check("hub: found", ".2:S" in usb_line(t) and ".1:K" in usb_line(t), t)
check("hub: disktest", "DISKTEST PASS" in t and on_disk(), t)
print("ok hub           ", usb_line(t))

wipe()
t = run("two", f"{XHCI} -device usb-storage,bus=xhci.0,drive=other {STICK},bootindex=1 -device usb-kbd,bus=xhci.0", ["disktest"])
check("two sticks: the other is refused, the boot stick kept", ":s" in usb_line(t) and ":S" in usb_line(t), t)
check("two sticks: disktest", "DISKTEST PASS" in t and on_disk(), t)
with open(other, "rb") as f: f.seek(TEST_LBA * 512); untouched = PATTERN not in f.read(40 * 512)
check("two sticks: the other stick is not written", untouched, t)
print("ok two sticks    ", usb_line(t))

wipe()
t = run("other-ctrl", f"{XHCI} -device usb-kbd,bus=xhci.0 -device qemu-xhci,id=x2 -device usb-storage,bus=x2.0,drive=stick,bootindex=1", ["disk", "disktest"])
check("other controller: boots, no drive", ":S" not in usb_line(t) and "DISK: no USB boot drive" in t and "DISKTEST FAIL 1" in t, t)
check("other controller: nothing written", not on_disk(), t)
print("ok other ctrl    ", usb_line(t))

wipe()
t = run("no-hid", f"{XHCI} {STICK},bootindex=1", ["disk", "disktest"])
check("no USB keyboard: the controller is shut down and the drive with it",
      ":S" in usb_line(t) and "no keyboard" in usb_line(t) and "DISK: QEMU" not in t
      and "DISK: no USB boot drive: it is on a USB controller with no USB keyboard" in t, t)
check("no USB keyboard: no I/O is tried", "DISKTEST FAIL 1" in t and not on_disk(), t)
print("ok no USB keyboard", usb_line(t))

wipe()
t = run("refused-elsewhere", f"-device qemu-xhci,id=xa -device usb-storage,bus=xa.0,drive=other {XHCI} -device usb-kbd,bus=xhci.0 {VIRTIO}", ["disk"])
check("a drive refused on a controller that was shut down is not the reason given on the one in use",
      ":s" in t and "DISK: no USB boot drive" in t and "is not the one this machine booted from" not in t, t)
print("ok refused elsewhere")

# The file system on the data partition (or boot partition if LLM_ASM_DATA is absent):
# `fattest` makes a directory and files there. fsck.fat and mtools then read the partition
# out of the image file; when LLM_ASM_DATA is present, LLM_ASM_ESP must be untouched byte-for-byte.
def tool(*cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, MTOOLS_SKIP_CHECK="1"))
    return p.returncode, p.stdout
TEXT = b"written by the llm.asm file system self-test\n"
wipe()
_, esp_before = extract_part(ESP_PART, "esp_before.img")
t = run("files", f"{XHCI} -device usb-kbd,bus=xhci.0 {STICK},bootindex=1", ["disk", "fattest", "usb:fattest"])
check("files: the disk line names the file system", TARGET_FS in t, t)
check("files: fattest, twice, the second typed on the USB keyboard", t.count("FATTEST PASS") == 2, t)
part, _ = extract_part(TARGET_PART, "target.img")
rc, out = tool("fsck.fat", "-n", part)
check("files: fsck.fat finds nothing wrong", rc == 0, out.decode())
check("files: the file is there for mtools", tool("mcopy", "-i", part, "::/LLMTEST/SELFTEST.TXT", "-") == (0, TEXT), t)
rc, out = tool("mdir", "-b", "-i", part, "::/LLMTEST")
check("files: and nothing else in its directory", out.split() == [b"::/LLMTEST/SELFTEST.TXT"], out.decode())
esp_path, esp_after = extract_part(ESP_PART, "esp_after.img")
if DATA_PART:
    check("files: LLM_ASM_ESP untouched byte-for-byte", esp_before == esp_after, "")
else:
    check("files: the loader is as it was", tool("mcopy", "-i", esp_path, "::/EFI/BOOT/BOOTX64.EFI", "-") == (0, open(efi, "rb").read()), t)
t = run("files-again", f"{XHCI} -device usb-kbd,bus=xhci.0 {STICK},bootindex=1", ["fattest"])
check("files: the stick boots again, and the files are replaced", "FATTEST PASS" in t, t)
part, _ = extract_part(TARGET_PART, "target.img")
rc, out = tool("fsck.fat", "-n", part)
check("files: fsck.fat still finds nothing wrong", rc == 0, out.decode())
if DATA_PART:
    _, esp_after2 = extract_part(ESP_PART, "esp_after2.img")
    check("files: LLM_ASM_ESP still untouched after second boot", esp_before == esp_after2, "")
print("ok files         ", next(l for l in t.split("\n") if l.startswith("DISK:")))

wipe()
t = run("hotplug", f"{XHCI} {VIRTIO} -device usb-kbd,bus=xhci.0", ["disk", "mon:device_add usb-storage,bus=xhci.0,drive=stick,id=hot", "usbscan", "disktest", "usb:disk"])
check("hotplug: none, then found after usbscan", "DISK: no USB boot drive" in t and "DISKTEST PASS" in t and on_disk(), t)
check("hotplug: its file system is in use", TARGET_FS in t, t)
check("hotplug: the USB keyboard works after the rescan", t.count(TARGET_LABEL) >= 2, t)
print("ok hotplug")

wipe()
t = run("mouse-fallback", f"{XHCI} -device usb-mouse,bus=xhci.0,port=1 -device usb-hub,bus=xhci.0,port=2,id=h {STICK},port=2.1 {VIRTIO} -device qemu-xhci,id=x2", ["disk", "disktest"])
fb_lines = [l for l in t.split("\n") if l.startswith("USB: xHCI") and " ports " in l]
check("mouse-only fallback: finds boot drive on later port", len(fb_lines) >= 3 and ":M" in fb_lines[-1] and ":S" in fb_lines[-1] and fb_lines[-1].index(":M") < fb_lines[-1].index(":S") and "DISKTEST PASS" in t and on_disk(), t)
print("ok mouse fallback", fb_lines[-1])
print("usb_msc_qemu_test: all cases pass")
