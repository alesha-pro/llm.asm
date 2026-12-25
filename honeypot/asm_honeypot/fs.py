"""In-memory filesystem for one decoy session.

Nothing here touches the real disk. Each session gets its own copy, so
an intruder's `rm` or `mkdir` changes only that session's view.
"""
from __future__ import annotations

import posixpath


class FakeFS:
    def __init__(self, home: str = "/root") -> None:
        self.files: dict[str, str] = {}
        self.dirs: set[str] = {"/"}
        self.bait: set[str] = set()  # files that are lures; reading them is a signal
        self.home = home
        self.cwd = home
        self._ensure_dir(home)

    # -- construction -------------------------------------------------
    def _ensure_dir(self, path: str) -> None:
        path = posixpath.normpath(path)
        while path not in self.dirs:
            self.dirs.add(path)
            if path == "/":
                break
            path = posixpath.dirname(path)

    def add_dir(self, path: str) -> None:
        self._ensure_dir(path)

    def add_file(self, path: str, content: str, bait: bool = False) -> None:
        path = posixpath.normpath(path)
        self._ensure_dir(posixpath.dirname(path))
        self.files[path] = content
        if bait:
            self.bait.add(path)

    # -- queries --------------------------------------------------------
    def resolve(self, path: str) -> str:
        if path in ("", "~"):
            path = self.home
        elif path.startswith("~/"):
            path = self.home + path[1:]
        if not path.startswith("/"):
            path = posixpath.join(self.cwd, path)
        return posixpath.normpath(path)

    def is_dir(self, path: str) -> bool:
        return posixpath.normpath(path) in self.dirs

    def is_file(self, path: str) -> bool:
        return posixpath.normpath(path) in self.files

    def read(self, path: str) -> str | None:
        return self.files.get(posixpath.normpath(path))

    def listdir(self, path: str) -> list[str] | None:
        path = posixpath.normpath(path)
        if path not in self.dirs:
            return None
        names: set[str] = set()
        for f in self.files:
            if posixpath.dirname(f) == path:
                names.add(posixpath.basename(f))
        for d in self.dirs:
            if d != path and posixpath.dirname(d) == path:
                names.add(posixpath.basename(d))
        return sorted(names)

    def summary(self, limit: int = 120) -> str:
        """Compact listing used to keep the simulated terminal consistent."""
        entries = sorted(self.dirs | set(self.files))
        shown = entries[:limit]
        more = len(entries) - len(shown)
        text = "\n".join(shown)
        return text + (f"\n... ({more} more)" if more > 0 else "")

    # -- mutations (session-local) ----------------------------------------
    def chdir(self, path: str) -> bool:
        target = self.resolve(path)
        if target in self.dirs:
            self.cwd = target
            return True
        return False

    def mkdir(self, path: str, parents: bool = False) -> str | None:
        target = self.resolve(path)
        if target in self.dirs or target in self.files:
            return "exists" if not parents else None
        parent = posixpath.dirname(target)
        if parent not in self.dirs and not parents:
            return "missing-parent"
        self._ensure_dir(target)
        return None

    def touch(self, path: str) -> bool:
        target = self.resolve(path)
        if target in self.dirs:
            return True
        if posixpath.dirname(target) not in self.dirs:
            return False
        self.files.setdefault(target, "")
        return True

    def remove(self, path: str, recursive: bool = False) -> str | None:
        target = self.resolve(path)
        if target in self.files:
            del self.files[target]
            return None
        if target in self.dirs:
            if not recursive:
                return "is-dir"
            prefix = target.rstrip("/") + "/"
            for f in [f for f in self.files if f.startswith(prefix)]:
                del self.files[f]
            for d in [d for d in self.dirs if d == target or d.startswith(prefix)]:
                self.dirs.discard(d)
            if self.cwd == target or self.cwd.startswith(prefix):
                self.cwd = "/"
            return None
        return "missing"
