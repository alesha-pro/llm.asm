#!/usr/bin/env python3
"""Test usb_msc.asm in QEMU: boot msctest on qemu-xhci with different sticks attached, and
check what it prints and, on the host, what it did to each disk image.

    make test-msc          (builds the image and runs this; needs qemu-system-x86_64, no KVM)
"""
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

KERNEL = sys.argv[1] if len(sys.argv) > 1 else "build/msctest-serial.elf"
SIZE = 4 << 20
LBA, COUNT = 2048, 37


def stick(marked):
    img = bytearray(bytes(range(256)) * (SIZE // 256))  # nonzero, so a stray write shows
    if marked:
        img[:15] = b"llm.asm msctest"
    return bytes(img)


def written(img):
    out = bytearray(img)
    words = [~(LBA * 128 + i) & 0xFFFFFFFF for i in range(COUNT * 128)]
    out[LBA * 512:(LBA + COUNT) * 512] = struct.pack(f"<{len(words)}I", *words)
    return bytes(out)


def boot(tmp, sticks):
    """sticks: (image bytes, extra -drive options, extra disk options). -> output, images after.
    With disk options the stick is a usb-bot with a scsi-hd behind it: usb-storage does not pass
    a block size on."""
    cmd = ["qemu-system-x86_64", "-accel", "tcg", "-m", "128M", "-kernel", KERNEL,
           "-display", "none", "-no-reboot", "-monitor", "none", "-serial", "stdio",
           "-device", "qemu-xhci,id=x"]
    paths = []
    for i, (img, drive, device) in enumerate(sticks):
        p = os.path.join(tmp, f"stick{i}.img")
        with open(p, "wb") as f:
            f.write(img)
        paths.append(p)
        cmd += ["-drive", f"if=none,id=d{i},format=raw,file={p}{drive}"]
        if device:
            cmd += ["-device", f"usb-bot,bus=x.0,port={i + 1},id=b{i}",
                    "-device", f"scsi-hd,bus=b{i}.0,drive=d{i}{device}"]
        else:
            cmd += ["-device", f"usb-storage,bus=x.0,port={i + 1},drive=d{i}"]
    logp = os.path.join(tmp, "serial.txt")
    with open(logp, "wb") as log:
        q = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        try:
            while time.time() - t0 < 120 and q.poll() is None:
                with open(logp, "rb") as f:
                    if b"msctest: done" in f.read():
                        break
                time.sleep(0.1)
        finally:
            q.kill()
            q.wait()
    with open(logp, "rb") as f:
        out = f.read().decode("ascii", "replace")
    after = []
    for p in paths:
        with open(p, "rb") as f:
            after.append(f.read())
    return out, after


failed = 0


def case(name, sticks, want, expect):
    global failed
    with tempfile.TemporaryDirectory() as tmp:
        out, after = boot(tmp, sticks)
    problems = [f"output lacks {w!r}" for w in want + ["msctest: done"] if w not in out]
    problems += [f"stick {i} is not as expected" for i, (a, e) in enumerate(zip(after, expect)) if a != e]
    print(("FAIL " if problems else "ok   ") + name)
    for p in problems:
        print("       " + p)
    if problems:
        print(out)
        failed += 1


class HangingDisk:
    """An NBD server for one image that holds back the reply to the first read of LBA after
    LBA has been written (msctest's read back), until release() and then answers with `late`."""

    def __init__(self, img, late):
        self.img, self.late = bytearray(img), late
        self.wrote = False
        self.held, self.go = threading.Event(), threading.Event()
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.url = "nbd://127.0.0.1:%d" % self.srv.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            c, _ = self.srv.accept()
            self.serve(c, c.makefile("rb"))
        except (OSError, struct.error):
            pass  # QEMU is gone

    def serve(self, c, f):
        c.sendall(b"NBDMAGICIHAVEOPT" + struct.pack(">H", 3))
        f.read(4)
        while True:  # only the old-style export option; QEMU falls back to it
            _, opt, n = struct.unpack(">8sII", f.read(16))
            f.read(n)
            if opt == 1:
                break
            c.sendall(struct.pack(">QIII", 0x3E889045565A9, opt, 0x80000001, 0))
        c.sendall(struct.pack(">QH", len(self.img), 5))  # size; flags: has flags, flush
        while True:
            _, _, kind, handle, off, n = struct.unpack(">IHH8sQI", f.read(28))
            data = b""
            if kind == 0:
                if self.wrote and off == LBA * 512 and not self.held.is_set():
                    self.held.set()
                    self.go.wait()
                    data = (self.late * n)[:n]
                else:
                    data = bytes(self.img[off:off + n])
            elif kind == 1:
                self.img[off:off + n] = f.read(n)
                self.wrote |= off == LBA * 512
            elif kind == 2:
                return
            c.sendall(struct.pack(">II8s", 0x67446698, 0, handle) + data)


def hanging_case(name):
    """Stick A hangs in a read and is given up on. Stick B is then tested. A's read completes
    afterwards, and must not land in memory that holds B's data."""
    global failed
    late = b"late data from A"
    b_img = bytearray(stick(True))
    b_last = b"last sector of B" * 32
    b_img[-512:] = b_last  # the last thing msctest reads from B
    a = HangingDisk(stick(True), late)

    def find(mem, what):
        out, i = [], mem.find(what)
        while i >= 0:
            out.append(i)
            i = mem.find(what, i + len(what))
        return out

    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        bp, logp, qmpp, memp = (os.path.join(tmp, x) for x in ("b.img", "serial.txt", "qmp", "mem"))
        with open(bp, "wb") as f:
            f.write(b_img)
        cmd = ["qemu-system-x86_64", "-accel", "tcg", "-m", "128M", "-kernel", KERNEL,
               "-display", "none", "-no-reboot", "-monitor", "none", "-serial", "stdio",
               "-qmp", f"unix:{qmpp},server,nowait", "-device", "qemu-xhci,id=x",
               "-drive", f"if=none,id=d0,format=raw,file={a.url}",
               "-device", "usb-storage,bus=x.0,port=1,drive=d0",
               "-drive", f"if=none,id=d1,format=raw,file={bp}",
               "-device", "usb-storage,bus=x.0,port=2,drive=d1"]
        with open(logp, "wb") as log:
            q = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            out, t0 = "", time.time()
            while time.time() - t0 < 120 and q.poll() is None and "msctest: done" not in out:
                time.sleep(0.1)
                with open(logp, "rb") as f:
                    out = f.read().decode("ascii", "replace")
            want = ["drive 0: 8192 sectors", "FAIL read", "drive 1: 8192 sectors", "PASS", "msctest: done"]
            problems = [f"output lacks {w!r}" for w in want if w not in out]
            if not a.held.is_set():
                problems.append("stick A's read was never held back")
            if not problems:
                with socket.socket(socket.AF_UNIX) as s:
                    s.settimeout(30)
                    s.connect(qmpp)
                    r = s.makefile("rb")
                    r.readline()

                    def qmp(command, **args):
                        s.sendall(json.dumps({"execute": command, "arguments": args}).encode())
                        while True:
                            m = json.loads(r.readline())
                            if "error" in m:
                                raise RuntimeError(m)
                            if "return" in m:
                                return

                    def memory():
                        qmp("pmemsave", val=1 << 20, size=4 << 20, filename=memp)
                        with open(memp, "rb") as f:
                            return f.read()

                    qmp("qmp_capabilities")
                    before = memory()
                    b_at = find(before, b_last)
                    if not b_at:
                        problems.append("B's data was not found in guest memory")
                    a.go.set()
                    after, t0 = before, time.time()
                    while late not in after and time.time() - t0 < 30:
                        time.sleep(0.2)
                        after = memory()
                    if late not in after:
                        problems.append("stick A's late read never completed: the case tested nothing")
                    for i in b_at:
                        if after[i:i + 512] != b_last:
                            problems.append(f"stick A's late read overwrote B's data at {i + (1 << 20):#x}")
        finally:
            a.go.set()
            q.kill()
            q.wait()
            a.srv.close()
    print(("FAIL " if problems else "ok   ") + name)
    for p in problems:
        print("       " + p)
    if problems:
        print(out)
        failed += 1


good, plain = stick(True), stick(False)
passes = ["8192 sectors", "write ok", "flush ok", "read back ok", "PASS"]
case("marked stick: written, flushed, read back; no other byte changed",
     [(good, "", "")], passes, [written(good)])
case("unmarked stick: read, and left byte for byte as it was",
     [(plain, "", "")], ["no marker, not written"], [plain])
case("two sticks: only the marked one is written",
     [(plain, "", ""), (good, "", "")], ["drive 1:", "no marker, not written"] + passes, [plain, written(good)])
case("no stick", [], ["no USB memory stick found"], [])
case("4096-byte sectors: refused",
     [(good, "", ",logical_block_size=4096,physical_block_size=4096")], ["not usable"], [good])
case("write-protected stick: the failed write is reported",
     [(good, ",readonly=on", "")], ["FAIL write"], [good])
hanging_case("a stick hangs mid-read: its late data stays out of the other stick's buffer")
sys.exit(1 if failed else 0)
