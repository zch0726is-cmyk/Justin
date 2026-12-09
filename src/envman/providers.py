"""Package-manager backends. Each builds argv lists; execution goes through a Runner."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass


class ProviderError(Exception):
    pass


@dataclass
class Result:
    code: int
    out: str = ""


def _resolve(argv: list[str] | str) -> list[str] | str:
    """On Windows, CreateProcess only finds .exe files; resolve npm.cmd, scoop.cmd, ... via PATHEXT."""
    if sys.platform == "win32" and isinstance(argv, list) and argv:
        found = shutil.which(argv[0])
        if found:
            return [found, *argv[1:]]
    return argv


class Runner:
    """Runs commands. dry_run only prints mutating commands; queries always run."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def run(self, argv: list[str] | str, shell: bool = False) -> Result:
        """Mutating command (install/update/remove)."""
        print("$ " + (argv if isinstance(argv, str) else " ".join(argv)), file=sys.stderr)
        if self.dry_run:
            return Result(0)
        try:
            return Result(subprocess.run(_resolve(argv), shell=shell).returncode)
        except FileNotFoundError:
            print(f"command not found: {argv if isinstance(argv, str) else argv[0]}", file=sys.stderr)
            return Result(127)

    def query(self, argv: list[str] | str, shell: bool = False) -> Result:
        try:
            p = subprocess.run(_resolve(argv), shell=shell, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        except (FileNotFoundError, OSError):
            return Result(127)
        return Result(p.returncode, (p.stdout or "").strip())


class Provider:
    name = ""

    def __init__(self, runner: Runner, spec: dict):
        self.r = runner
        self.spec = spec
        self.pkg = spec.get("package") or spec.get("name", "")

    def install_cmd(self, version: str) -> list[str]: raise NotImplementedError
    def update_cmd(self) -> list[str]: raise NotImplementedError
    def remove_cmd(self) -> list[str]: raise NotImplementedError
    def installed_version(self) -> str | None: raise NotImplementedError
    def latest_version(self) -> str | None: return None

    def install(self, version: str = "") -> bool:
        return self.r.run(self.install_cmd(version)).code == 0

    def update(self) -> bool:
        return self.r.run(self.update_cmd()).code == 0

    def remove(self) -> bool:
        return self.r.run(self.remove_cmd()).code == 0


def _sudo(argv: list[str]) -> list[str]:
    return argv if hasattr(os, "geteuid") and os.geteuid() == 0 else ["sudo", *argv]


class Apt(Provider):
    name = "apt"

    def install_cmd(self, version):
        pkg = f"{self.pkg}={version}" if version and version != "latest" else self.pkg
        return _sudo(["apt-get", "install", "-y", pkg])

    def update_cmd(self): return _sudo(["apt-get", "install", "-y", "--only-upgrade", self.pkg])
    def remove_cmd(self): return _sudo(["apt-get", "remove", "-y", self.pkg])

    def installed_version(self):
        r = self.r.query(["dpkg-query", "-W", "-f=${Version}", self.pkg])
        return r.out or None if r.code == 0 else None

    def latest_version(self):
        m = re.search(r"Candidate:\s*(\S+)", self.r.query(["apt-cache", "policy", self.pkg]).out)
        return m.group(1) if m and m.group(1) != "(none)" else None


class Brew(Provider):
    name = "brew"

    def install_cmd(self, version):
        pkg = f"{self.pkg}@{version}" if version and version != "latest" else self.pkg
        return ["brew", "install", pkg]

    def update_cmd(self): return ["brew", "upgrade", self.pkg]
    def remove_cmd(self): return ["brew", "uninstall", self.pkg]

    def installed_version(self):
        r = self.r.query(["brew", "list", "--versions", self.pkg])
        parts = r.out.split()
        return parts[-1] if r.code == 0 and len(parts) > 1 else None

    def latest_version(self):
        r = self.r.query(["brew", "info", "--json=v1", self.pkg])
        try:
            return json.loads(r.out)[0]["versions"]["stable"]
        except (ValueError, KeyError, IndexError):
            return None


class Pip(Provider):
    name = "pip"
    py = [sys.executable, "-m", "pip"]

    def install_cmd(self, version):
        pkg = f"{self.pkg}=={version}" if version and version != "latest" else self.pkg
        return [*self.py, "install", pkg]

    def update_cmd(self): return [*self.py, "install", "--upgrade", self.pkg]
    def remove_cmd(self): return [*self.py, "uninstall", "-y", self.pkg]

    def installed_version(self):
        r = self.r.query([*self.py, "show", self.pkg])
        m = re.search(r"^Version:\s*(\S+)", r.out, re.M)
        return m.group(1) if r.code == 0 and m else None

    def latest_version(self):
        m = re.match(r"\S+ \(([^)]+)\)", self.r.query([*self.py, "index", "versions", self.pkg]).out)
        return m.group(1) if m else None


class Npm(Provider):
    name = "npm"

    def install_cmd(self, version):
        return ["npm", "install", "-g", f"{self.pkg}@{version or 'latest'}"]

    def update_cmd(self): return ["npm", "install", "-g", f"{self.pkg}@latest"]
    def remove_cmd(self): return ["npm", "uninstall", "-g", self.pkg]

    def installed_version(self):
        r = self.r.query(["npm", "ls", "-g", "--depth=0", "--json", self.pkg])
        try:
            return json.loads(r.out)["dependencies"][self.pkg]["version"]
        except (ValueError, KeyError):
            return None

    def latest_version(self):
        r = self.r.query(["npm", "view", self.pkg, "version"])
        return r.out or None if r.code == 0 else None


class Cargo(Provider):
    name = "cargo"

    def install_cmd(self, version):
        cmd = ["cargo", "install", self.pkg]
        return cmd + ["--version", version] if version and version != "latest" else cmd

    def update_cmd(self): return ["cargo", "install", "--force", self.pkg]
    def remove_cmd(self): return ["cargo", "uninstall", self.pkg]

    def installed_version(self):
        m = re.search(rf"^{re.escape(self.pkg)} v(\S+):", self.r.query(["cargo", "install", "--list"]).out, re.M)
        return m.group(1) if m else None


class Flatpak(Provider):
    name = "flatpak"

    def install_cmd(self, version):
        return ["flatpak", "install", "-y", self.spec.get("remote", "flathub"), self.pkg]

    def update_cmd(self): return ["flatpak", "update", "-y", self.pkg]
    def remove_cmd(self): return ["flatpak", "uninstall", "-y", self.pkg]

    def installed_version(self):
        r = self.r.query(["flatpak", "info", self.pkg])
        m = re.search(r"^\s*Version:\s*(\S+)", r.out, re.M)
        return (m.group(1) if m else "installed") if r.code == 0 else None


class Snap(Provider):
    name = "snap"

    def install_cmd(self, version):
        return _sudo(["snap", "install", self.pkg])

    def update_cmd(self): return _sudo(["snap", "refresh", self.pkg])
    def remove_cmd(self): return _sudo(["snap", "remove", self.pkg])

    def installed_version(self):
        r = self.r.query(["snap", "list", self.pkg])
        lines = r.out.splitlines()
        return lines[1].split()[1] if r.code == 0 and len(lines) > 1 else None


class Cask(Brew):
    """Homebrew casks: macOS GUI apps."""
    name = "cask"

    def install_cmd(self, version): return ["brew", "install", "--cask", self.pkg]
    def update_cmd(self): return ["brew", "upgrade", "--cask", self.pkg]
    def remove_cmd(self): return ["brew", "uninstall", "--cask", self.pkg]

    def installed_version(self):
        r = self.r.query(["brew", "list", "--cask", "--versions", self.pkg])
        parts = r.out.split()
        return parts[-1] if r.code == 0 and len(parts) > 1 else None

    def latest_version(self):
        r = self.r.query(["brew", "info", "--cask", "--json=v2", self.pkg])
        try:
            return json.loads(r.out)["casks"][0]["version"]
        except (ValueError, KeyError, IndexError):
            return None


class Mas(Provider):
    """Mac App Store via `mas`; package is the numeric app id."""
    name = "mas"

    def install_cmd(self, version): return ["mas", "install", self.pkg]
    def update_cmd(self): return ["mas", "upgrade", self.pkg]
    def remove_cmd(self): return _sudo(["mas", "uninstall", self.pkg])

    def installed_version(self):
        for line in self.r.query(["mas", "list"]).out.splitlines():
            m = re.match(rf"\s*{re.escape(self.pkg)}\s+.+\(([^)]*)\)\s*$", line)
            if m:
                return m.group(1)
        return None


_WINGET_ACCEPT = ["--accept-source-agreements", "--accept-package-agreements", "--disable-interactivity"]


class Winget(Provider):
    """Windows Package Manager; package is the winget id, e.g. Git.Git."""
    name = "winget"

    def install_cmd(self, version):
        cmd = ["winget", "install", "--id", self.pkg, "--exact", *_WINGET_ACCEPT]
        return cmd + ["--version", version] if version and version != "latest" else cmd

    def update_cmd(self): return ["winget", "upgrade", "--id", self.pkg, "--exact", *_WINGET_ACCEPT]
    def remove_cmd(self): return ["winget", "uninstall", "--id", self.pkg, "--exact", "--disable-interactivity"]

    def installed_version(self):
        r = self.r.query(["winget", "list", "--id", self.pkg, "--exact", "--accept-source-agreements"])
        for line in r.out.splitlines():
            cols = re.split(r"\s{2,}", line.strip())
            for i, c in enumerate(cols[:-1]):
                if c.lower() == self.pkg.lower():
                    return cols[i + 1]
        return None

    def latest_version(self):
        r = self.r.query(["winget", "show", "--id", self.pkg, "--exact", "--accept-source-agreements"])
        m = re.search(r"^Version:\s*(\S+)", r.out, re.M)
        return m.group(1) if m else None


class Scoop(Provider):
    name = "scoop"

    def install_cmd(self, version):
        return ["scoop", "install", f"{self.pkg}@{version}" if version and version != "latest" else self.pkg]

    def update_cmd(self): return ["scoop", "update", self.pkg]
    def remove_cmd(self): return ["scoop", "uninstall", self.pkg]

    def installed_version(self):
        root = os.environ.get("SCOOP") or os.path.join(os.path.expanduser("~"), "scoop")
        try:
            with open(os.path.join(root, "apps", self.pkg, "current", "manifest.json"), encoding="utf-8") as f:
                return json.load(f).get("version")
        except (OSError, ValueError):
            return None


class Choco(Provider):
    """Chocolatey; needs an elevated terminal."""
    name = "choco"

    def install_cmd(self, version):
        cmd = ["choco", "install", self.pkg, "-y", "--no-progress"]
        return cmd + ["--version", version] if version and version != "latest" else cmd

    def update_cmd(self): return ["choco", "upgrade", self.pkg, "-y", "--no-progress"]
    def remove_cmd(self): return ["choco", "uninstall", self.pkg, "-y"]

    def installed_version(self):
        for line in self.r.query(["choco", "list", "--exact", self.pkg, "-r"]).out.splitlines():
            name, _, ver = line.partition("|")
            if name.lower() == self.pkg.lower():
                return ver
        return None

    def latest_version(self):
        for line in self.r.query(["choco", "search", "--exact", self.pkg, "-r"]).out.splitlines():
            name, _, ver = line.partition("|")
            if name.lower() == self.pkg.lower():
                return ver
        return None


class Script(Provider):
    """Fully user-defined: install / update / remove / version / latest shell commands."""
    name = "script"

    def _need(self, key: str) -> str:
        if key not in self.spec:
            raise ProviderError(f"script tool is missing '{key}' command")
        return self.spec[key]

    def _fmt(self, cmd: str, version: str = "") -> str:
        # The template is user-owned shell code; a CLI-supplied version is not.
        # Never interpolate shell metacharacters from the version argument.
        if version and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+@:-]*", version):
            raise ProviderError(f"unsafe script-provider version: {version!r}")
        return cmd.replace("{version}", version or "latest")

    def install(self, version=""):
        return self.r.run(self._fmt(self._need("install"), version), shell=True).code == 0

    def update(self):
        return self.r.run(self._fmt(self.spec.get("update") or self._need("install")), shell=True).code == 0

    def remove(self):
        return self.r.run(self._need("remove"), shell=True).code == 0

    def installed_version(self):
        if "version" not in self.spec:
            return None
        r = self.r.query(self.spec["version"], shell=True)
        return r.out.splitlines()[0] if r.code == 0 and r.out else None

    def latest_version(self):
        if "latest" not in self.spec:
            return None
        r = self.r.query(self.spec["latest"], shell=True)
        return r.out.splitlines()[0] if r.code == 0 and r.out else None


PROVIDERS = {c.name: c for c in (Apt, Brew, Cask, Mas, Pip, Npm, Cargo, Flatpak, Snap,
                                    Winget, Scoop, Choco, Script)}


def get_provider(spec: dict, runner: Runner) -> Provider:
    name = spec.get("provider")
    if name not in PROVIDERS:
        raise ProviderError(f"unknown provider {name!r} (available: {', '.join(PROVIDERS)})")
    return PROVIDERS[name](runner, spec)
