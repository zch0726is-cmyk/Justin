"""Linux backend: systemd, apt/dnf/pacman caches, flatpak and snap permissions."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from .base import Posix, Task

_FLATPAK_FLAG = re.compile(
    r"^--(filesystem|nofilesystem|device|nodevice|socket|nosocket|share|unshare|"
    r"talk-name|no-talk-name|env)=[\w.:/~@*+=-]+$|^--reset$")
_SNAP_PLUG = re.compile(r"^[a-z0-9-]+:[a-z0-9-]+$")
_UNIT = re.compile(r"^[\w@.:-]+$")


def _cols(text: str, skip: int = 0) -> list[dict]:
    rows = []
    for line in text.splitlines()[skip:]:
        p = line.split()
        if p:
            rows.append({"name": p[0], "version": p[1] if len(p) > 1 else ""})
    return rows


class Linux(Posix):
    name = "linux"
    install_sources = ("apt", "brew", "flatpak", "snap", "pip", "npm", "cargo")

    def os_name(self) -> str:
        import platform
        try:
            distro = platform.freedesktop_os_release().get("PRETTY_NAME", "")
        except OSError:
            distro = ""
        return f"Linux {platform.release()}" + (f" ({distro})" if distro else "")

    def memory(self) -> dict:
        info = {}
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
        except OSError:
            return {}
        return {"total": info.get("MemTotal", 0), "available": info.get("MemAvailable", 0),
                "swap_used": info.get("SwapTotal", 0) - info.get("SwapFree", 0)}

    def services(self) -> list[dict]:
        if not shutil.which("systemctl"):
            return []
        out = self.r.query(["systemctl", "list-unit-files", "--type=service", "--state=enabled",
                            "--no-legend", "--no-pager"]).out
        return [{"name": l.split()[0], "state": "enabled", "kind": "systemd"} for l in out.splitlines() if l.strip()]

    def set_service(self, name: str, enabled: bool) -> bool:
        if not _UNIT.match(name):
            raise ValueError(f"bad unit name {name!r}")
        verb = "enable" if enabled else "disable"
        return self.r.run(self.elevate(["systemctl", verb, "--now", name])).code == 0

    def tasks(self) -> dict[str, Task]:
        t = super().tasks()
        t.update({
            "apt-clean": Task("remove downloaded .deb package cache", [["apt-get", "clean"]], needs="apt-get", admin=True),
            "apt-autoremove": Task("remove packages no longer needed as dependencies",
                                   [["apt-get", "autoremove", "-y"]], needs="apt-get", admin=True),
            "dnf-clean": Task("clear dnf metadata/package cache", [["dnf", "clean", "all"]], needs="dnf", admin=True),
            "pacman-clean": Task("drop old package versions from cache", [["paccache", "-r"]],
                                 needs="paccache", admin=True),
            "journal-vacuum": Task("shrink systemd journal to 200M", [["journalctl", "--vacuum-size=200M"]],
                                   needs="journalctl", admin=True),
            "fstrim": Task("TRIM free SSD blocks", [["fstrim", "-av"]], needs="fstrim", admin=True),
            "swappiness-10": Task("prefer RAM over swap (vm.swappiness=10, until reboot)",
                                  [["sysctl", "-w", "vm.swappiness=10"]], needs="sysctl", admin=True),
            "flatpak-unused": Task("remove unused flatpak runtimes", [["flatpak", "uninstall", "--unused", "-y"]],
                                   needs="flatpak"),
        })
        return t

    def analyze(self) -> list[dict]:
        findings = []
        mem = self.memory()
        try:
            sw = int(Path("/proc/sys/vm/swappiness").read_text(encoding="utf-8-sig"))
            if sw > 30 and mem.get("total", 0) >= 8 << 30:
                findings.append({"issue": f"vm.swappiness={sw} on a machine with ≥8G RAM",
                                 "suggest": "lower swappiness", "task": "swappiness-10"})
        except (OSError, ValueError):
            pass
        if shutil.which("systemctl"):
            failed = self.r.query(["systemctl", "--failed", "--no-legend", "--no-pager"]).out
            units = [l.replace("●", "").split()[0] for l in failed.splitlines() if l.strip()]
            if units:
                findings.append({"issue": "failed systemd units: " + ", ".join(units),
                                 "suggest": "inspect with journalctl -u <unit>", "task": None})
            j = self.r.query(["journalctl", "--disk-usage"]).out
            if re.search(r"\d+(\.\d+)?G", j):
                findings.append({"issue": j.strip(), "suggest": "vacuum the journal", "task": "journal-vacuum"})
        return findings

    # ---- software ---------------------------------------------------------------------
    def app_sources(self) -> list[str]:
        return (["apt"] if shutil.which("dpkg-query") else []) + [s for s in ("brew", "flatpak", "snap")
                                                                   if shutil.which(s)]

    def list_apps(self, source: str) -> list[dict]:
        if source == "apt":
            return _cols(self.r.query(["dpkg-query", "-W", "-f=${Package} ${Version}\n"]).out)
        if source == "brew":
            return (_cols(self.r.query(["brew", "list", "--versions"]).out)
                    + _cols(self.r.query(["brew", "list", "--cask", "--versions"]).out))
        if source == "flatpak":
            out = self.r.query(["flatpak", "list", "--app", "--columns=application,version"]).out
            return [dict(zip(("name", "version"), (l.split("\t") + [""])[:2])) for l in out.splitlines() if l.strip()]
        if source == "snap":
            return _cols(self.r.query(["snap", "list"]).out, skip=1)
        return super().list_apps(source)

    def app_permissions(self, name: str, source: str) -> dict:
        if source == "flatpak":
            return {"source": source,
                    "permissions": self.r.query(["flatpak", "info", "--show-permissions", name]).out,
                    "user_overrides": self.r.query(["flatpak", "override", "--user", "--show", name]).out}
        if source == "snap":
            conns = []
            for line in self.r.query(["snap", "connections", name]).out.splitlines()[1:]:
                p = line.split()
                if len(p) >= 3:
                    conns.append({"interface": p[0], "plug": p[1], "slot": p[2]})
            return {"source": source, "connections": conns}
        return super().app_permissions(name, source)

    def set_app_permission(self, name: str, source: str, change: str) -> bool:
        """flatpak: an override flag ('--nofilesystem=home'); snap: 'connect|disconnect app:plug'."""
        if source == "flatpak":
            if not _FLATPAK_FLAG.match(change):
                raise ValueError(f"unsupported flatpak override {change!r}")
            return self.r.run(["flatpak", "override", "--user", change, name]).code == 0
        if source == "snap":
            verb, _, plug = change.partition(" ")
            if verb not in ("connect", "disconnect") or not _SNAP_PLUG.match(plug) or not plug.startswith(name + ":"):
                raise ValueError("snap change must be 'connect|disconnect <snap>:<plug>'")
            return self.r.run(self.elevate(["snap", verb, plug])).code == 0
        return super().set_app_permission(name, source, change)

    # ---- files ------------------------------------------------------------------------
    def protected_roots(self) -> list[str]:
        return ["/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/proc", "/root",
                "/run", "/sbin", "/sys", "/usr", "/var/lib", "/snap"]

    def junk_candidates(self) -> list[tuple[Path, str]]:
        h = Path.home()
        return [
            (h / ".cache", "user cache (apps rebuild it)"),
            (h / ".npm" / "_cacache", "npm cache"),
            (h / ".gradle" / "caches", "gradle cache"),
            (h / ".local" / "share" / "Trash", "desktop trash"),
        ]
