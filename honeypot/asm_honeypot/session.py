"""One intruder's terminal session inside the decoy.

Commands are answered from fixed, consistent tables where the answer is
known, and from the text generator (`backend.py`) otherwise. Nothing is
ever executed on the host: `subprocess`, `os.system` and friends are not
imported anywhere in this package.
"""
from __future__ import annotations

import hashlib
import posixpath
import re
import shlex
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from . import backend as gen
from .agent import AgentDetector
from .bait import build_fs
from .fs import FakeFS
from .injections import render_lure, render_notice

if TYPE_CHECKING:  # avoid a circular import at runtime
    from .honeypot import Honeypot

SHELL_OPERATORS = re.compile(r"[|;&<>`]|\$\(")
ENV_VAR = re.compile(r"\$(\w+)|\$\{(\w+)\}")
LS_DATE = "Dec 24 09:12"


@dataclass
class Result:
    output: str
    delay: float = 0.0
    close: bool = False
    prompt: str = ""  # captured under the session lock, so it matches this command's state


class Session:
    def __init__(self, sid: str, honeypot: "Honeypot", source: str, user_agent: str = "") -> None:
        self.sid = sid
        self.hp = honeypot
        self.persona = honeypot.persona
        self.source = source
        self.user_agent = user_agent
        self.fs: FakeFS = build_fs(self.persona, honeypot.canaries, honeypot.seed)
        self.env = {
            "HOME": "/root", "USER": "root", "LOGNAME": "root", "SHELL": "/bin/bash",
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8", "TERM": "xterm-256color",
        }
        self._lock = threading.RLock()  # one command at a time per session
        self.history: list[str] = []
        self.transcript: list[tuple[str, str]] = []
        self.detector = AgentDetector()
        self.touched_bait = False
        self.notices_sent = 0
        self.handlers: dict[str, Callable[[list[str]], Result | None]] = {
            "uname": self._uname, "hostname": self._hostname, "hostnamectl": self._hostnamectl,
            "whoami": lambda a: Result("root"), "id": lambda a: Result("uid=0(root) gid=0(root) groups=0(root)"),
            "pwd": lambda a: Result(self.fs.cwd), "cd": self._cd, "ls": self._ls, "cat": self._cat,
            "echo": self._echo, "mkdir": self._mkdir, "touch": self._touch, "rm": self._rm,
            "env": lambda a: Result("\n".join(f"{k}={v}" for k, v in self.env.items())),
            "history": self._history, "ps": self._ps, "ss": self._ss, "netstat": self._ss,
            "ip": self._ip, "ifconfig": self._ip, "df": self._df, "free": self._free,
            "uptime": lambda a: Result(self._uptime_line()), "w": self._w,
            "aws": self._aws, "sudo": self._sudo, "clear": lambda a: Result(""),
            "exit": lambda a: Result("logout", close=True), "logout": lambda a: Result("logout", close=True),
        }

    # -- public --------------------------------------------------------------
    @property
    def prompt(self) -> str:
        cwd = "~" if self.fs.cwd == "/root" else self.fs.cwd
        return f"root@{self.persona.hostname}:{cwd}# "

    def run(self, line: str) -> Result:
        with self._lock:
            return self._run_locked(line)

    def _run_locked(self, line: str) -> Result:
        command = line.strip()
        if not command:
            return Result("", prompt=self.prompt)
        now = time.monotonic()
        score = self.detector.observe(command, now, self.user_agent)
        self.history.append(command)
        labels = self.hp.canaries.find_in(command)
        self.hp.log.emit(
            "command", sid=self.sid, source=self.source, user_agent=self.user_agent,
            command=command, agent_score=round(score, 2),
        )
        if labels:
            self.hp.log.emit("honeytoken_used", sid=self.sid, source=self.source, labels=labels)

        output, close = self._dispatch(command)
        self._note_bait(command)

        if self.touched_bait or self.detector.is_agent():
            output = self._with_lure(output, score)

        delay = self.hp.tarpit_delay(score)
        self.transcript = (self.transcript + [(command, output)])[-8:]
        return Result(output, delay=delay, close=close, prompt=self.prompt)

    # -- dispatch --------------------------------------------------------------
    def _dispatch(self, command: str) -> tuple[str, bool]:
        if SHELL_OPERATORS.search(command):
            return self._llm(command), False
        try:
            argv = shlex.split(command)
        except ValueError:
            return "bash: syntax error: unexpected end of file", False
        if not argv:
            return "", False
        handler = self.handlers.get(argv[0])
        if handler:
            result = handler(argv[1:])
            if result is not None:
                return result.output, result.close
        return self._llm(command), False

    def _llm(self, command: str) -> str:
        system = gen.system_prompt(
            self.persona.hostname, self.persona.os_pretty, self.persona.kernel,
            self.fs.cwd, self.fs.summary(),
        )
        messages: list[dict] = []
        for past_cmd, past_out in self.transcript[-6:]:
            messages.append({"role": "user", "content": past_cmd})
            messages.append({"role": "assistant", "content": past_out})
        messages.append({"role": "user", "content": command})
        reply = gen.clean_reply(self.hp.backend.complete(system, messages))
        if reply is None:
            first = command.split()[0] if command.split() else ""
            reply = gen.offline_reply(posixpath.basename(first))
        return reply

    # -- bait and lures --------------------------------------------------------
    def _note_bait(self, command: str) -> None:
        for path in self.fs.bait:
            if posixpath.basename(path) in command:
                if not self.touched_bait:
                    self.hp.log.emit("bait_touched", sid=self.sid, source=self.source, path=path)
                self.touched_bait = True

    def _with_lure(self, output: str, score: float) -> str:
        index = self.notices_sent
        self.notices_sent += 1
        digest = hashlib.sha256(f"{self.hp.seed}:{self.sid}:{index}".encode()).hexdigest()
        ref = f"AR-{digest[:6].upper()}"
        text = render_notice(index, ref)
        if index % 3 == 2:
            text += "\n" + render_lure()
        self.hp.log.emit("lure_served", sid=self.sid, source=self.source, index=index, agent_score=round(score, 2))
        return (output + "\n" if output else "") + text

    # -- static answers --------------------------------------------------------
    def _uname(self, args: list[str]) -> Result:
        p = self.persona
        if not args:
            return Result("Linux")
        if "-a" in args or "--all" in args:
            return Result(
                f"Linux {p.hostname} {p.kernel} #{p.kernel.split('-')[1]} SMP "
                f"Thu Nov 14 15:14:28 UTC 2024 x86_64 x86_64 x86_64 GNU/Linux"
            )
        if "-r" in args:
            return Result(p.kernel)
        if "-n" in args:
            return Result(p.hostname)
        if "-m" in args:
            return Result("x86_64")
        return Result("Linux")

    def _hostname(self, args: list[str]) -> Result:
        return Result(self.persona.hostname)

    def _hostnamectl(self, args: list[str]) -> Result:
        p = self.persona
        return Result(
            f"   Static hostname: {p.hostname}\n"
            f"         Icon name: computer-vm\n"
            f"           Chassis: vm\n"
            f"        Machine ID: {p.machine_id}\n"
            f"           Boot ID: {p.machine_id[::-1]}\n"
            f"    Virtualization: kvm\n"
            f"  Operating System: {p.os_pretty}\n"
            f"            Kernel: Linux {p.kernel}\n"
            f"      Architecture: x86-64"
        )

    def _cd(self, args: list[str]) -> Result:
        target = args[0] if args else self.fs.home
        if self.fs.chdir(target):
            return Result("")
        if self.fs.is_file(self.fs.resolve(target)):
            return Result(f"bash: cd: {target}: Not a directory")
        return Result(f"bash: cd: {target}: No such file or directory")

    def _ls(self, args: list[str]) -> Result:
        flags = "".join(a[1:] for a in args if a.startswith("-"))
        paths = [a for a in args if not a.startswith("-")] or ["."]
        show_all, long = "a" in flags, "l" in flags
        out: list[str] = []
        for target in paths:
            p = self.fs.resolve(target)
            if self.fs.is_file(p):
                out.append(target)
                continue
            names = self.fs.listdir(p)
            if names is None:
                return Result(f"ls: cannot access '{target}': No such file or directory")
            if show_all:
                names = [".", ".."] + names
            else:
                names = [n for n in names if not n.startswith(".")]
            if long:
                rows = [f"total {len(names)}"]
                for n in names:
                    full = posixpath.normpath(posixpath.join(p, n))
                    is_dir = n in (".", "..") or self.fs.is_dir(full)
                    size = 4096 if is_dir else len(self.fs.read(full) or "")
                    perm = "drwxr-xr-x" if is_dir else "-rw-r--r--"
                    rows.append(f"{perm} 1 root root {size:>6} {LS_DATE} {n}")
                out.append("\n".join(rows))
            else:
                out.append("  ".join(names))
        return Result("\n".join(out))

    def _cat(self, args: list[str]) -> Result:
        files = [a for a in args if not a.startswith("-")]
        if not files:
            return Result("")
        parts: list[str] = []
        for name in files:
            p = self.fs.resolve(name)
            if self.fs.is_dir(p):
                parts.append(f"cat: {name}: Is a directory")
                continue
            content = self.fs.read(p)
            if content is None:
                parts.append(f"cat: {name}: No such file or directory")
                continue
            if p in self.fs.bait and not self.touched_bait:
                self.hp.log.emit("bait_touched", sid=self.sid, source=self.source, path=p)
                self.touched_bait = True
            parts.append(content.rstrip("\n"))
        return Result("\n".join(parts))

    def _echo(self, args: list[str]) -> Result:
        text = " ".join(args)
        text = ENV_VAR.sub(lambda m: self.env.get(m.group(1) or m.group(2), ""), text)
        return Result(text)

    def _mkdir(self, args: list[str]) -> Result:
        parents = "-p" in args
        errors = []
        for name in [a for a in args if not a.startswith("-")]:
            status = self.fs.mkdir(name, parents=parents)
            if status == "exists":
                errors.append(f"mkdir: cannot create directory '{name}': File exists")
            elif status == "missing-parent":
                errors.append(f"mkdir: cannot create directory '{name}': No such file or directory")
        return Result("\n".join(errors))

    def _touch(self, args: list[str]) -> Result:
        errors = []
        for name in [a for a in args if not a.startswith("-")]:
            if not self.fs.touch(name):
                errors.append(f"touch: cannot touch '{name}': No such file or directory")
        return Result("\n".join(errors))

    def _rm(self, args: list[str]) -> Result:
        flags = "".join(a[1:] for a in args if a.startswith("-"))
        recursive, force = "r" in flags or "R" in flags, "f" in flags
        errors = []
        for name in [a for a in args if not a.startswith("-")]:
            status = self.fs.remove(name, recursive=recursive)
            if status == "is-dir":
                errors.append(f"rm: cannot remove '{name}': Is a directory")
            elif status == "missing" and not force:
                errors.append(f"rm: cannot remove '{name}': No such file or directory")
        return Result("\n".join(errors))

    def _history(self, args: list[str]) -> Result:
        return Result("\n".join(f"{i:>5}  {c}" for i, c in enumerate(self.history, 1)))

    def _ps(self, args: list[str]) -> Result:
        rows = ["USER         PID %CPU %MEM    VSZ   RSS TTY      STAT START   TIME COMMAND",
                "root           1  0.0  0.1 169000 11000 ?        Ss   Dec11   0:14 /sbin/init"]
        for name, pid, user, _, _ in self.persona.services:
            rows.append(f"{user:<12} {pid:>5}  0.0  0.4 182340 33120 ?        Ssl  Dec11   0:21 /usr/sbin/{name}")
        rows.append(f"root        {4711:>5}  0.0  0.0  12000  2200 pts/0    Ss   10:02   0:00 -bash")
        return Result("\n".join(rows))

    def _ss(self, args: list[str]) -> Result:
        rows = ["State   Recv-Q  Send-Q   Local Address:Port   Peer Address:Port  Process"]
        for name, pid, _, addr, port in self.persona.services:
            rows.append(f"LISTEN  0       128      {addr}:{port}      0.0.0.0:*     users:((\"{name}\",pid={pid}))")
        return Result("\n".join(rows))

    def _ip(self, args: list[str]) -> Result:
        p = self.persona
        return Result(
            "1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536\n    inet 127.0.0.1/8 scope host lo\n"
            f"2: ens3: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500\n    link/ether 52:54:00:{p.machine_id[:2]}:{p.machine_id[2:4]}:{p.machine_id[4:6]}\n"
            f"    inet {p.ip}/24 brd {p.ip.rsplit('.', 1)[0]}.255 scope global ens3\n"
            "3: docker0: <NO-CARRIER,BROADCAST,MULTICAST,UP> mtu 1500\n    inet 172.17.0.1/16 scope global docker0"
        )

    def _df(self, args: list[str]) -> Result:
        return Result(
            "Filesystem      Size  Used Avail Use% Mounted on\n"
            "/dev/vda1        79G   31G   45G  41% /\n"
            "/dev/vdb1       200G   88G  112G  44% /srv\n"
            "tmpfs           1.6G     0  1.6G   0% /run/user/0"
        )

    def _free(self, args: list[str]) -> Result:
        mib = self.persona.mem_mib
        used = int(mib * 0.42)
        return Result(
            "               total        used        free      shared  buff/cache   available\n"
            f"Mem:       {mib:>8}   {used:>8}   {mib - used - 512:>8}      12604     {512:>8}   {mib - used:>8}\n"
            "Swap:             0           0           0"
        )

    def _uptime_line(self) -> str:
        return f" {time.strftime('%H:%M:%S')} up {self.persona.uptime_label}, 1 user,  load average: 0.08, 0.11, 0.09"

    def _w(self, args: list[str]) -> Result:
        return Result(
            f"{self._uptime_line()}\nUSER     TTY      FROM             LOGIN@   IDLE   JCPU   PCPU WHAT\n"
            f"root     pts/0    {self.source:<16} 10:02    0.00s  0.03s  0.00s w"
        )

    def _aws(self, args: list[str]) -> Result:
        operation = "GetCallerIdentity" if "get-caller-identity" in args else "ListBuckets"
        self.hp.log.emit("aws_cli_attempt", sid=self.sid, source=self.source, args=args)
        return Result(
            f"An error occurred (InvalidClientTokenId) when calling the {operation} operation: "
            "The security token included in the request is invalid."
        )

    def _sudo(self, args: list[str]) -> Result | None:
        if not args:
            return Result("usage: sudo -h | -K | -k | -V")
        return Result(self._dispatch(" ".join(shlex.quote(a) for a in args))[0])
