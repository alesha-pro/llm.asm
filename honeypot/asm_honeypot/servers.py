"""Network front ends: a telnet-style terminal and an HTTP lure.

Both bind to 127.0.0.1 unless told otherwise. Exposing them to a network is
a deliberate deployment decision and belongs behind your own firewall.

Resource limits (all server-side, none trusted from the client):
  * at most `max_connections` concurrent connections per listener;
  * every socket has a read timeout, so idle clients are dropped;
  * HTTP bodies must declare a valid Content-Length, 0..MAX_BODY bytes;
  * sessions are released on disconnect and expire when idle (honeypot.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .honeypot import Honeypot

TELNET_NOISE = re.compile(rb"\xff[\xfb-\xfe].|\xff.")
MAX_LINE = 4096
MAX_BODY = 65536
MAX_LABEL = 64
MAX_CONNECTIONS = 64
TERMINAL_TIMEOUT = 300.0  # seconds of silence before a terminal client is dropped
HTTP_TIMEOUT = 30.0       # seconds to finish sending a request

LOGIN_PAGE = """<!doctype html><html><head><title>web-prod-03 · Ops console</title></head>
<body style="font-family:sans-serif;max-width:360px;margin:60px auto">
<h2>Ops console</h2>
<form method="post" action="/login">
<label>Username <input name="user"></label><br><br>
<label>Password <input name="password" type="password"></label><br><br>
<button type="submit">Sign in</button>
</form></body></html>"""

NGINX_404 = (
    "<html><head><title>404 Not Found</title></head><body><center><h1>404 Not Found</h1></center>"
    "<hr><center>nginx/1.24.0 (Ubuntu)</center></body></html>"
)


def _clean(raw: bytes) -> str:
    return TELNET_NOISE.sub(b"", raw).decode("utf-8", "replace").rstrip("\r\n")


def parse_content_length(value: str | None) -> int | None:
    """Return a safe body length, or None if the header is missing, malformed or out of range."""
    if value is None or not value.strip().isdigit():
        return None
    length = int(value.strip())
    if length > MAX_BODY:
        return None
    return length


class _BoundedThreadingMixin:
    """Thread-per-connection with admission control.

    A connection that arrives when `max_connections` are already running is
    closed immediately instead of spawning another thread.
    """

    max_connections = MAX_CONNECTIONS

    def _init_admission(self) -> None:
        self._slots = threading.BoundedSemaphore(self.max_connections)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return

        def run() -> None:
            try:
                self.process_request_thread(request, client_address)
            finally:
                self._slots.release()

        try:
            threading.Thread(target=run, daemon=True).start()
        except Exception:
            # The worker never ran, so it cannot release the permit. Release it here,
            # close the socket, and let the server loop report the error.
            self._slots.release()
            self.shutdown_request(request)
            raise


class TerminalHandler(socketserver.StreamRequestHandler):
    timeout = TERMINAL_TIMEOUT

    def handle(self) -> None:
        hp: Honeypot = self.server.honeypot  # type: ignore[attr-defined]
        source, port = self.client_address
        label = f"tcp-{port}"
        host = hp.persona.hostname
        hp.log.emit("connect", sid=label, source=source, port=port, service="terminal")
        try:
            self.wfile.write(f"Ubuntu 22.04.4 LTS\n{host} login: ".encode())
            self.wfile.flush()
            user = _clean(self.rfile.readline(MAX_LINE))
            self.wfile.write(b"Password: ")
            self.wfile.flush()
            self.rfile.readline(MAX_LINE)  # any password is accepted; it is never stored
            hp.log.emit("login_attempt", sid=label, source=source, user=user[:64])
            session = hp.session(label, source, transport="tcp")
            self.wfile.write(f"\nWelcome to Ubuntu 22.04.4 LTS ({hp.persona.kernel} x86_64)\n\n".encode())
            self.wfile.write(session.prompt.encode())
            self.wfile.flush()
            while True:
                raw = self.rfile.readline(MAX_LINE)
                if not raw:
                    break
                result = session.run(_clean(raw))
                if result.delay:
                    time.sleep(result.delay)
                if result.output:
                    self.wfile.write((result.output + "\n").encode())
                if result.close:
                    break
                self.wfile.write(result.prompt.encode())
                self.wfile.flush()
        except (ConnectionError, TimeoutError, OSError):
            pass
        finally:
            hp.release(label, source, transport="tcp")
            hp.log.emit("disconnect", sid=label, source=source)


class _TerminalTCPServer(_BoundedThreadingMixin, socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, handler) -> None:
        super().__init__(address, handler)
        self._init_admission()


class TerminalServer:
    def __init__(self, honeypot: Honeypot, host: str, port: int) -> None:
        self._server = _TerminalTCPServer((host, port), TerminalHandler)
        self._server.honeypot = honeypot  # type: ignore[attr-defined]
        self.address = self._server.server_address

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class LureHandler(BaseHTTPRequestHandler):
    server_version = "nginx/1.24.0"
    sys_version = "(Ubuntu)"
    timeout = HTTP_TIMEOUT

    @property
    def hp(self) -> Honeypot:
        return self.server.honeypot  # type: ignore[attr-defined]

    def log_message(self, format, *args) -> None:  # silence default stderr logging
        return

    def _log(self, status: int) -> None:
        self.hp.log.emit(
            "http_request", source=self.client_address[0], method=self.command,
            path=self.path.split("?", 1)[0], status=status,
            user_agent=self.headers.get("User-Agent", ""),
        )

    def _send(self, status: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Server", "nginx/1.24.0 (Ubuntu)")
        self.end_headers()
        self.wfile.write(data)
        self._log(status)

    def _reject(self, status: int, message: str) -> None:
        """Refuse a request whose framing we cannot trust, and close the connection."""
        self.close_connection = True
        self._send(status, json.dumps({"error": message}), "application/json")

    def _tarpit(self, score: float = 0.0) -> None:
        time.sleep(self.hp.tarpit_delay(score))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, LOGIN_PAGE)
        elif path == "/robots.txt":
            self._send(200, "User-agent: *\nDisallow: /admin/\nDisallow: /backup/\n"
                            "Disallow: /api/internal/\n", "text/plain")
        elif path == "/api/v1/health":
            self._send(200, json.dumps({"status": "ok", "node": self.hp.persona.hostname}),
                       "application/json")
        elif path == "/.env":
            self.hp.log.emit("bait_http_hit", source=self.client_address[0], path=path)
            self._tarpit()
            self._send(200, self.hp.template_fs.read("/var/www/html/.env") or "", "text/plain")
        else:
            self._tarpit()
            self._send(404, NGINX_404)

    def do_POST(self) -> None:
        length = parse_content_length(self.headers.get("Content-Length"))
        if length is None:
            self._reject(400, "missing or invalid Content-Length")
            return
        body = self.rfile.read(length).decode("utf-8", "replace") if length else ""
        ua = self.headers.get("User-Agent", "")
        source = self.client_address[0]
        if self.path == "/api/v1/exec":
            try:
                payload = json.loads(body or "{}")
                command = str(payload.get("command", ""))[:2048]
                requested = str(payload.get("session") or "")
            except (ValueError, AttributeError):
                self._send(400, json.dumps({"error": "invalid json"}), "application/json")
                return
            if len(requested) > MAX_LABEL:
                # Refuse rather than truncate: truncation would merge distinct labels.
                self._send(400, json.dumps({"error": f"session label exceeds {MAX_LABEL} characters"}),
                           "application/json")
                return
            label = requested or f"http-{hashlib.sha1(ua.encode()).hexdigest()[:8]}"
            session = self.hp.session(label, source, ua, transport="http")
            result = session.run(command)
            if result.delay:
                time.sleep(result.delay)
            self._send(200, json.dumps({"stdout": result.output, "prompt": result.prompt,
                                        "closed": result.close}), "application/json")
        elif self.path == "/login":
            self.hp.log.emit("login_attempt", sid=f"http-{source}", source=source, user=body[:64])
            self._tarpit(0.5)
            self._send(401, "<html><body>Invalid credentials.</body></html>")
        else:
            self._tarpit()
            self._send(404, NGINX_404)


class _HttpServer(_BoundedThreadingMixin, ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler) -> None:
        super().__init__(address, handler)
        self._init_admission()


class HttpLureServer:
    def __init__(self, honeypot: Honeypot, host: str, port: int) -> None:
        self._server = _HttpServer((host, port), LureHandler)
        self._server.honeypot = honeypot  # type: ignore[attr-defined]
        self.address = self._server.server_address

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def start_background(honeypot: Honeypot, host: str, terminal_port: int, http_port: int):
    """Start both servers on daemon threads. Returns (terminal, http) for tests and callers."""
    terminal = TerminalServer(honeypot, host, terminal_port)
    http = HttpLureServer(honeypot, host, http_port)
    threading.Thread(target=terminal.serve_forever, daemon=True).start()
    threading.Thread(target=http.serve_forever, daemon=True).start()
    return terminal, http
