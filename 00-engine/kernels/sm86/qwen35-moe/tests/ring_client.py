"""Linux x86-64 client for the resident Qwen pipe and shared ring."""
from collections import deque
import ctypes
import fcntl
import mmap
import os
import struct


BEGIN, NEXT, CANCEL = 0x1001, 0x1002, 0x1003
READY, TOKEN, END, ACK, ERROR = range(0x1101, 0x1106)
HEADER = struct.Struct("<IIQ")
STRIDE = 131136
SIZE = 4 * STRIDE
PULL = 0x1004


class Ring:
    def __init__(self):
        parent_pid = os.getpid()
        self.fd = os.memfd_create("qwen-abi", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
        os.ftruncate(self.fd, SIZE)
        fcntl.fcntl(self.fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW)
        self.buf = mmap.mmap(self.fd, SIZE)
        struct.pack_into("<I", self.buf, SIZE - 4, parent_pid)
        self.address = ctypes.addressof(ctypes.c_uint32.from_buffer(self.buf))
        self.offset = 0
        self.active = None
        self.syscall = ctypes.CDLL(None, use_errno=True).syscall

    def wake(self, state, value):
        state.value = value
        if self.syscall(202, ctypes.byref(state), 1, 1) < 0:
            raise OSError(ctypes.get_errno(), "futex wake")

    def _busy(self):
        return self.active is not None or any(self.buf[off] for off in range(0, SIZE, STRIDE))

    def start(self, proc, rid, payload, depth=2):
        if self._busy() or not 1 <= depth <= SIZE // STRIDE or len(payload) < 8:
            raise ValueError("busy ring, truncated BEGIN or invalid depth")
        self.active = Pipeline(self, proc, rid, payload, depth)
        return self.active

    def submit(self, kind, rid, payload=b""):
        if self.active is not None:
            raise ValueError("drain or cancel the active pipeline first")
        return self._submit(kind, rid, payload)

    def _submit(self, kind, rid, payload=b""):
        off = self.offset
        state = ctypes.c_uint32.from_address(self.address + off)
        if state.value or len(payload) > 131080:
            raise ValueError("busy slot or oversized command")
        struct.pack_into("<I", self.buf, off + 4, 0)
        HEADER.pack_into(self.buf, off + 8, kind, len(payload), rid)
        self.buf[off + 24:off + 24 + len(payload)] = payload
        self.wake(state, 1)
        self.offset = (off + STRIDE) % SIZE
        return off

    def collect(self, off, proc):
        if self.active is not None:
            raise ValueError("use the active pipeline")
        return self._collect(off, proc)

    def _collect(self, off, proc):
        if off not in range(0, SIZE, STRIDE):
            raise ValueError("invalid ring slot")
        state = ctypes.c_uint32.from_address(self.address + off)
        timeout = (ctypes.c_long * 2)(0, 100_000_000)
        while state.value == 1:
            if proc.poll() is not None:
                raise RuntimeError(f"engine exited: {proc.returncode}")
            rc = self.syscall(202, ctypes.byref(state), 0, 1, ctypes.byref(timeout))
            if rc < 0 and ctypes.get_errno() not in (4, 11, 110):
                raise OSError(ctypes.get_errno(), "futex wait")
        if state.value != 2:
            raise ValueError("bad reply state")
        kind, size, rid = HEADER.unpack_from(self.buf, off + 8)
        if size > 4096:
            raise ValueError("oversized reply")
        data = self.buf[off + 24:off + 24 + size]
        state.value = 0
        return kind, rid, data

    def shutdown(self):
        if self._busy():
            raise ValueError("cannot shut down a busy ring")
        self.wake(ctypes.c_uint32.from_address(self.address + self.offset), 3)

    def close(self):
        os.close(self.fd)
        self.buf.close()


def exchange(proc, ring, kind, rid, payload=b""):
    if ring:
        reply, tag, data = ring.collect(ring.submit(kind, rid, payload), proc)
    else:
        proc.stdin.write(HEADER.pack(kind, len(payload), rid) + payload)
        proc.stdin.flush()
        reply, size, tag = HEADER.unpack(proc.stdout.read(HEADER.size))
        if size > 4096:
            raise ValueError("oversized pipe reply")
        data = proc.stdout.read(size)
        if len(data) != size:
            raise EOFError("truncated pipe reply")
    if tag != rid:
        raise ValueError(f"request ID {tag} != {rid}")
    return reply, data


class Pipeline:
    """One request, multiple decode credits. Only one consumer drives a ring."""
    def __init__(self, ring, proc, rid, payload, depth):
        self.ring, self.proc, self.rid = ring, proc, rid
        self.depth = depth
        self.remaining = struct.unpack_from("<I", payload)[0] + 1  # include END
        self.pending = deque([ring._submit(BEGIN, rid, payload)])
        self.phase = BEGIN
        self.peak = 0

    def _take(self):
        reply, tag, data = self.ring._collect(self.pending[0], self.proc)
        self.pending.popleft()
        if tag != self.rid:
            raise ValueError("wrong pipeline request ID")
        return reply, data

    def _fill(self):
        while self.remaining and len(self.pending) < self.depth:
            self.pending.append(self.ring._submit(PULL, self.rid))
            self.remaining -= 1
        self.peak = max(self.peak, len(self.pending))

    def _finish(self):
        self.ring.active = None
        self.phase = None

    def recv(self, wait=True):
        """Return one frame, or None if polling and the FIFO head isn't ready."""
        if self.phase is None:
            raise ValueError("closed pipeline")
        while self.pending:
            if not wait and self.ring.buf[self.pending[0]] == 1:
                if self.proc.poll() is not None:
                    raise RuntimeError("engine exited")
                return None
            kind, data = self._take()
            if self.phase == CANCEL:
                if kind != ACK or data:
                    raise ValueError("expected CANCEL acknowledgement")
                self._finish()
                return kind, data
            if self.phase == "cancel_begin":
                if kind == ERROR:
                    self._finish()
                    return ACK, b""
                if kind != READY:
                    raise ValueError("unexpected BEGIN reply")
                self.phase = "drain"
            if self.phase == "drain":
                if not self.pending:
                    self.pending.append(self.ring._submit(CANCEL, self.rid))
                    self.phase = CANCEL
                continue
            if self.phase == BEGIN:
                if kind != READY:
                    self._finish()
                    return kind, data
                self.phase = PULL
                self._fill()
                return kind, data
            if kind == TOKEN and self.phase == PULL:
                self._fill()
                return kind, data
            if kind != END or data:
                raise ValueError("unexpected pipeline reply")
            self.phase = END
        self._finish()
        return END, b""

    def cancel(self, wait=True):
        if self.phase is None:
            return
        if self.phase == PULL:
            for off in self.pending:
                # Only this flag may change after posting. The engine might
                # have already claimed the credit, so also drain late tokens.
                struct.pack_into("<I", self.ring.buf, off + 4, 1)
        if self.phase == BEGIN:
            self.phase = "cancel_begin"
        elif self.phase in (PULL, END):
            self.phase = "drain"
        return self.recv(wait)
