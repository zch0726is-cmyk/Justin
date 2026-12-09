"""Interface every OS backend implements, plus helpers shared by Linux and macOS."""
from __future__ import annotations

import os
import shutil
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..providers import Runner

SECRET_NAMES = ("id_rsa", "id_ed25519", "id_ecdsa", ".env", "credentials", ".netrc", ".pgpass")
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kdbx")


def looks_secret(p: Path) -> bool:
    return p.name in SECRET_NAMES or p.name.startswith(".env") or p.suffix in SECRET_SUFFIXES


@dataclass
class Task:
    """A known-safe maintenance task: a fixed list of commands or a Python function."""
    description: str
    steps: list[list[str]] = field(default_factory=list)
    func: Callable[[], Any] | None = None
    needs: str | None = None   # executable that must exist for the task to apply
    admin: bool = False        # needs root / Administrator


def common_tasks() -> dict[str, Task]:
    return {
        "pip-cache-purge": Task("clear pip download cache", [[sys.executable, "-m", "pip", "cache", "purge"]]),
        "npm-cache-clean": Task("clear npm cache", [["npm", "cache", "clean", "--force"]], needs="npm"),
    }


class Platform:
    name = "generic"
    # package-manager providers that can install system software here
    install_sources: tuple[str, ...] = ("pip", "npm", "cargo")
    # home-relative paths that are never modified
    home_protected: tuple[str, ...] = (".ssh", ".gnupg", ".password-store", ".aws/credentials", ".kube/config")

    def __init__(self, runner: Runner):
        self.r = runner

    # ---- identity / privileges -----------------------------------------------------
    def os_name(self) -> str:
        import platform
        return f"{platform.system()} {platform.release()}"

    def is_admin(self) -> bool:
        return hasattr(os, "geteuid") and os.geteuid() == 0

    def elevate(self, argv: list[str]) -> list[str]:
        """Command that runs argv with admin rights (sudo on POSIX)."""
        return argv if self.is_admin() else ["sudo", *argv]

    # ---- system --------------------------------------------------------------------
    def memory(self) -> dict:
        """{'total': bytes, 'available': bytes}, or {} if unknown."""
        return {}

    def top_processes(self, n: int = 10) -> list[dict]:
        return []

    def services(self) -> list[dict]:
        """Things that start automatically: {'name', 'state', 'kind'}."""
        return []

    def set_service(self, name: str, enabled: bool) -> bool:
        raise NotImplementedError(f"service management is not available on {self.name}")

    def tasks(self) -> dict[str, Task]:
        return common_tasks()

    def analyze(self) -> list[dict]:
        """Platform-specific read-only findings: {'issue', 'suggest', 'task'}."""
        return []

    # ---- software -------------------------------------------------------------------
    def app_sources(self) -> list[str]:
        return []

    def list_apps(self, source: str) -> list[dict]:
        raise ValueError(f"unknown app source {source!r} on {self.name}")

    def app_permissions(self, name: str, source: str) -> dict:
        raise NotImplementedError(f"app permissions for {source!r} are not supported on {self.name}")

    def set_app_permission(self, name: str, source: str, change: str) -> bool:
        raise NotImplementedError(f"app permissions for {source!r} are not supported on {self.name}")

    # ---- files ----------------------------------------------------------------------
    def protected_roots(self) -> list[str]:
        return []

    def junk_candidates(self) -> list[tuple[Path, str]]:
        return []

    def set_mode(self, path: Path, mode: str) -> str:
        raise NotImplementedError

    def loose_permissions(self, root: Path, limit: int = 50) -> list[dict]:
        return []


class Posix(Platform):
    """Shared by Linux and macOS."""

    def top_processes(self, n: int = 10) -> list[dict]:
        argv = (["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pmem"] if self.name == "linux"
                else ["ps", "-Ao", "pid,pcpu,pmem,comm", "-m"])
        rows = []
        for line in self.r.query(argv).out.splitlines()[1:n + 1]:
            parts = line.split(None, 3)
            if len(parts) == 4:
                rows.append({"pid": parts[0], "cpu": parts[1], "mem": parts[2], "cmd": parts[3]})
        return rows

    def tasks(self) -> dict[str, Task]:
        t = common_tasks()
        t["brew-cleanup"] = Task("remove old Homebrew versions and cache", [["brew", "cleanup", "--prune=all"]],
                                 needs="brew")
        return t

    def set_mode(self, path: Path, mode: str) -> str:
        try:
            m = int(mode, 8)
        except ValueError:
            raise ValueError(f"mode must be octal like 600, got {mode!r}") from None
        if m & 0o002:
            raise ValueError("refusing to make a path world-writable")
        os.chmod(path, m)
        return stat.filemode(path.stat().st_mode)

    def loose_permissions(self, root: Path, limit: int = 50) -> list[dict]:
        out = []
        for dirpath, dirs, names in os.walk(root, onerror=lambda e: None):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "proc")]
            for n in names:
                p = Path(dirpath, n)
                try:
                    st = p.lstat()
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    continue
                if st.st_mode & 0o002:
                    out.append({"path": str(p), "mode": stat.filemode(st.st_mode), "issue": "world-writable"})
                elif looks_secret(p) and st.st_mode & 0o077:
                    out.append({"path": str(p), "mode": stat.filemode(st.st_mode),
                                "issue": "secret readable by others (suggest 600)"})
                if len(out) >= limit:
                    return out
        return out


def which(*names: str) -> list[str]:
    return [n for n in names if shutil.which(n)]
