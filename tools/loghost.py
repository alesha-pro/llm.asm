#!/usr/bin/env python3
"""loghost.py: receive the bare-metal OS's console copy (`/log host=...`) over UDP and append it to a file.

    python3 tools/loghost.py --bind 192.168.1.20 --port 5556 --out console.log --allow 192.168.1.42

Each datagram is a slice of the console's byte stream, in order, as the OS printed it (UTF-8). The file is
the stream itself; stdout shows it too. --allow restricts the sender (repeatable). Trusted LAN only:
nothing is authenticated or encrypted. Press Ctrl-C to stop.
"""
import argparse, datetime, socket, sys

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--bind", default="127.0.0.1", help="this machine's address to listen on (default 127.0.0.1)")
ap.add_argument("--port", type=int, default=5556)
ap.add_argument("--out", default="console.log")
ap.add_argument("--allow", action="append", default=[], help="answer only this sender (repeatable)")
ap.add_argument("--quiet", action="store_true", help="do not echo the text to stdout")
ap.add_argument("--cooked", metavar="FILE", help="also write a copy with backspaces applied (each typed line as it ended up)")
a = ap.parse_args()


def cook(chunk: bytes, pending: bytearray) -> bytes:
    """Apply backspaces across datagram boundaries; pending holds the unfinished line.
    The OS erases one UTF-8 character per backspace, so a backspace removes a whole character here too."""
    out = bytearray()
    for b in chunk:
        if b == 8:
            while pending:
                if pending.pop() & 0xC0 != 0x80:    # stop after the lead byte (or an ASCII byte)
                    break
        elif b == 10:
            out += pending + b"\n"; pending.clear()
        else:
            pending.append(b)
    return bytes(out)


sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((a.bind, a.port))
print(f"[loghost] listening on {a.bind}:{a.port}, appending to {a.out}"
      + (f", senders {', '.join(a.allow)}" if a.allow else ""), file=sys.stderr, flush=True)
cooked = open(a.cooked, "ab") if a.cooked else None
line = bytearray()
with open(a.out, "ab") as f:
    f.write(f"\n--- loghost {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ---\n".encode())
    f.flush()
    n = 0
    try:
        while True:
            data, (ip, port) = sock.recvfrom(2048)
            if a.allow and ip not in a.allow:
                continue
            n += 1
            f.write(data); f.flush()
            if cooked:
                cooked.write(cook(data, line)); cooked.flush()
            if not a.quiet:                     # the bytes themselves: a character may be split between datagrams
                sys.stdout.buffer.write(data); sys.stdout.buffer.flush()
    except KeyboardInterrupt:
        if cooked and line:
            cooked.write(bytes(line)); cooked.flush()
        print(f"\n[loghost] {n} datagrams written to {a.out}", file=sys.stderr)
