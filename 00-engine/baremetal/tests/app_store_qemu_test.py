#!/usr/bin/env python3
"""QEMU proof that apps survive a reboot via manual console /save and /load (os/app_store.inc).

    app_store_qemu_test.py IMAGE EFI [WORKDIR]

IMAGE  a USB disk image from `make usb-img` (it is copied; the copy is written to)
EFI    BOOTX64_QWEN35.EFI built with -DUSB_MSC_SELFTEST (make app-save-test builds it)

Boots the copy three times on q35 + OVMF + qemu-xhci with no GPU and runs the shell command
`apptest`, which starts the app registry as the agent screen does, checks that `app_save`
and `app_load` are not exposed as model tools, and runs the local console `/save` and `/load`
commands. First boot: the app is written in RAM and saved via `/save <name>` and `/save`.
fsck.fat and mtools then read the file from the image. Second boot: the app is reloaded at
startup, modified in RAM, and restored via `/load <name>`. Then the file is edited from here,
as on another computer, and the third boot runs the edited source.
"""
import hashlib, json, os, shutil, socket, subprocess, sys, tempfile, time

img, efi = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
work = os.path.abspath(sys.argv[3] if len(sys.argv) > 3 else "build/usbmsc/qemu_apps")
OVMF_CODE = os.environ.get("OVMF_CODE") or next(
    (p for p in ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_CODE.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_CODE_4M.fd",
)
OVMF_VARS = os.environ.get("OVMF_VARS") or next(
    (p for p in ("/usr/share/OVMF/OVMF_VARS_4M.fd", "/usr/share/OVMF/OVMF_VARS.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd") if os.path.exists(p)),
    "/usr/share/OVMF/OVMF_VARS_4M.fd",
)
ACCEL_MODE = os.environ.get("APP_SAVE_ACCEL", "auto")
USE_KVM = (ACCEL_MODE == "kvm") or (ACCEL_MODE == "auto" and os.access("/dev/kvm", os.R_OK | os.W_OK))
QEMU_ACCEL = ["-machine", "q35,accel=kvm", "-cpu", "host"] if USE_KVM else ["-machine", "q35,accel=tcg", "-cpu", "max"]
QEMU_RAM = "2G" if os.path.getsize(img) < (512 << 20) else "4G"
NAME = "Self Test"
NAME_SP = "Self Test "
V1 = "#include <os.h>\nint n = 1;\nvoid on_draw() { clear(0x102030); num(8, 8, n, 0xffffff); }\n"
V2 = V1.replace("n = 1", "n = 2").replace("0x102030", "0x302010")
V3 = V1.replace("n = 1", "n = 3")

def fnv16(name):
    h = 0x811C9DC5
    for b in name.encode(): h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return (h ^ h >> 16) & 0xFFFF
FILE = f"SELF{fnv16(NAME):04X}.C"
FILE_SP = f"SELF{fnv16(NAME_SP):04X}.C"

shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
disk = work + "/disk.img"
subprocess.run(["cp", "--sparse=always", img, disk], check=True)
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

ESP_LOC = gpt_part("LLM_ASM_ESP") or (2048, 100 * 2048)
DATA_LOC = gpt_part("LLM_ASM_DATA")
TARGET_LOC = DATA_LOC or ESP_LOC
ESP_PART = f"{disk}@@{ESP_LOC[0] * 512}"
PART = f"{disk}@@{TARGET_LOC[0] * 512}"
def tool(*cmd, data=None):
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, MTOOLS_SKIP_CHECK="1"))
    return p.returncode, p.stdout
assert tool("mcopy", "-o", "-i", ESP_PART, efi, "::/EFI/BOOT/BOOTX64.EFI")[0] == 0
def read_loc(loc):
    with open(disk, "rb") as f:
        f.seek(loc[0] * 512); return f.read(loc[1] * 512)
esp_sha_before = hashlib.sha256(read_loc(ESP_LOC)).hexdigest()

def boot(name):
    """Boot, run apptest; -> the serial text and the tools' answers."""
    out = f"{work}/{name}"; os.makedirs(out); shutil.copy(OVMF_VARS, out + "/vars.fd")
    sock_tmp = tempfile.mkdtemp(prefix="llm_a_", dir="/tmp") if len(os.fsencode(out + "/serial.sock")) >= 100 else None
    sock_dir = sock_tmp or out
    q = subprocess.Popen(["qemu-system-x86_64", *QEMU_ACCEL, "-m", QEMU_RAM, "-smp", "2",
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
        if not pump(240, 1): raise SystemExit(f"{name}: no shell prompt (see {out}/serial.log)")
        for ch in "apptest\r":
            ser.send(ch.encode()); pump(0.05)
        if not pump(60, 2): raise SystemExit(f"{name}: apptest did not return (see {out}/serial.log)")
        mon.sendall(b"quit\n"); q.wait(timeout=10)
    finally:
        if q.poll() is None: q.kill()
        if sock_tmp: shutil.rmtree(sock_tmp, ignore_errors=True)
    text = log.decode(errors="replace").replace("\r", "")
    text = text[text.index("apptest"):]
    return text, [json.loads(l) for l in text.split("\n") if l.startswith("{")]

def check(what, cond, text):
    if not cond: raise SystemExit(f"FAIL {what}\n{text[-2500:]}")
def names(listing): return {a["name"]: (a["lang"], a["status"]) for a in listing["apps"]}
def on_drive():
    rc, out = tool("mdir", "-b", "-i", PART, "::/LLMASM")
    return sorted(out.decode().split()) if rc == 0 else None

check("before: nothing is saved on the image", on_drive() is None, "")
t, r = boot("1-save")
check("first boot: only the built-in app", len(r) == 5 and names(r[0]) == {"sysmon": ("c", "ready")}, t)
check("first boot: the app compiles", r[1].get("ok") is True and r[1]["name"] == NAME, t)
check("first boot: the trailing-space app compiles", r[2].get("ok") is True and r[2]["name"] == NAME_SP, t)
check("first boot: app_save is rejected as a model tool", r[3] == {"ok": False, "error": "Unknown tool"}, t)
check("first boot: app_load is rejected as a model tool", r[4] == {"ok": False, "error": "Unknown tool"}, t)
check("first boot: /save <name > preserves trailing space", f"Saved {NAME_SP} -> /LLMASM/{FILE_SP}" in t, t)
check("first boot: /save <name> names the file", f"Saved {NAME} -> /LLMASM/{FILE}" in t, t)
check("first boot: /save saves all non-default apps", "Saving the apps to the boot drive... 2 saved in /LLMASM\n" in t, t)
check("first boot: done", "APPTEST SAVED" in t, t)
open(work + "/target.img", "wb").write(read_loc(TARGET_LOC))
rc, out = tool("fsck.fat", "-n", work + "/target.img")
check("the file system is clean", rc == 0, out.decode())
check("two distinct files, in /LLMASM", on_drive() == sorted(["::/LLMASM/" + FILE, "::/LLMASM/" + FILE_SP]), str(on_drive()))
check("it is the source under its name", tool("mcopy", "-i", PART, "::/LLMASM/" + FILE, "-") == (0, f"// llm.asm app: {NAME}\n{V1}".encode()), t)
check("trailing-space app saved under its own file", tool("mcopy", "-i", PART, "::/LLMASM/" + FILE_SP, "-") == (0, f"// llm.asm app: {NAME_SP}\n{V2}".encode()), t)
if DATA_LOC:
    check("LLM_ASM_ESP untouched byte-for-byte", hashlib.sha256(read_loc(ESP_LOC)).hexdigest() == esp_sha_before, "")
else:
    check("the loader is as it was", tool("mcopy", "-i", ESP_PART, "::/EFI/BOOT/BOOTX64.EFI", "-") == (0, open(efi, "rb").read()), t)

t, r = boot("2-load")
check("second boot: both saved apps are there when the registry starts", len(r) == 7 and names(r[0]) == {"sysmon": ("c", "ready"), NAME: ("c", "ready"), NAME_SP: ("c", "ready")}, t)
check("second boot: with its source", r[1] == {"ok": True, "name": NAME, "lang": "c", "code": V1}, t)
check("second boot: changed in RAM", r[2].get("ok") is True and r[3].get("ok") is True, t)
check("second boot: /load <name > preserves trailing space", f"Loaded {NAME_SP} from /LLMASM" in t, t)
check("second boot: /load <name > does not touch <name>", r[4]["code"] == V2, t)
check("second boot: /load <name > brings back its own source", r[5]["code"] == V2, t)
check("second boot: /load <name>", f"Loaded {NAME} from /LLMASM" in t, t)
check("second boot: brings the saved source back", r[6]["code"] == V1, t)
check("second boot: done", "APPTEST LOADED" in t, t)

open(work + "/edit.c", "w").write(f"// llm.asm app: {NAME}\n{V3}")      # edited on another computer
assert tool("mcopy", "-o", "-i", PART, work + "/edit.c", "::/LLMASM/" + FILE)[0] == 0
open(work + "/hand.c", "w").write(V2)                                   # and one written there
assert tool("mcopy", "-i", PART, work + "/hand.c", "::/LLMASM/HAND.C")[0] == 0
t, r = boot("3-edited")
check("third boot: all saved apps load", names(r[0]) == {"sysmon": ("c", "ready"), NAME: ("c", "ready"), NAME_SP: ("c", "ready"), "hand": ("c", "ready")}, t)
check("third boot: the edited source runs", r[1]["code"] == V3, t)
open(work + "/target.img", "wb").write(read_loc(TARGET_LOC))
rc, out = tool("fsck.fat", "-n", work + "/target.img")
check("the file system is still clean", rc == 0, out.decode())
if DATA_LOC:
    check("LLM_ASM_ESP still untouched after all 3 boots", hashlib.sha256(read_loc(ESP_LOC)).hexdigest() == esp_sha_before, "")
print("ok saved apps: written and saved via /save, loaded at boot and via /load, edited elsewhere;", "/LLMASM/" + FILE)
