"""System inspection and low-level optimization.

Optimizations are a fixed catalog of known-safe tasks; nothing here runs an
arbitrary command. `analyze` is read-only and suggests which tasks apply.
"""
from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

from .files import _size, human
from .providers import Runner

IS_MAC = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


def _sudo(argv: list[str]) -> list[str]:
    return argv if not hasattr(os, "geteuid") or os.geteuid() == 0 else ["sudo", *argv]


def _meminfo() -> dict:
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def info() -> dict:
    du = shutil.disk_usage(os.path.expanduser("~"))
    d = {
        "os": f"{platform.system()} {platform.release()}",
        "distro": _distro(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "load": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "disk_home": {"total": human(du.total), "free": human(du.free),
                      "used_pct": round(100 * du.used / du.total, 1)},
        "package_managers": [m for m in ("apt-get", "dnf", "pacman", "brew", "flatpak", "snap",
                                         "pip3", "npm", "cargo", "winget") if shutil.which(m)],
    }
    mem = _meminfo()
    if mem:
        d["memory"] = {"total": human(mem.get("MemTotal", 0)), "available": human(mem.get("MemAvailable", 0))}
        d["swap_used"] = human(mem.get("SwapTotal", 0) - mem.get("SwapFree", 0))
    return d


def _distro() -> str:
    try:
        return platform.freedesktop_os_release().get("PRETTY_NAME", "")
    except (OSError, AttributeError):
        return platform.mac_ver()[0] and f"macOS {platform.mac_ver()[0]}" or ""


def top_processes(runner: Runner, n: int = 10) -> list[dict]:
    r = runner.query(["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pmem"] if IS_LINUX
                     else ["ps", "-Ao", "pid,pcpu,pmem,comm", "-m"])
    rows = []
    for line in r.out.splitlines()[1:n + 1]:
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append({"pid": parts[0], "cpu": parts[1], "mem": parts[2], "cmd": parts[3]})
    return rows


def services(runner: Runner) -> list[dict]:
    """Services that start automatically."""
    if IS_LINUX and shutil.which("systemctl"):
        r = runner.query(["systemctl", "list-unit-files", "--type=service", "--state=enabled",
                          "--no-legend", "--no-pager"])
        return [{"name": l.split()[0], "state": "enabled"} for l in r.out.splitlines() if l.strip()]
    if IS_MAC:
        r = runner.query(["launchctl", "list"])
        return [{"name": l.split("\t")[-1], "state": "loaded"} for l in r.out.splitlines()[1:]]
    return []


def set_service(name: str, enabled: bool, runner: Runner) -> bool:
    if not IS_LINUX:
        raise NotImplementedError("service toggling is implemented for systemd only")
    if not name.replace("-", "").replace("_", "").replace(".", "").replace("@", "").isalnum():
        raise ValueError(f"bad service name {name!r}")
    verb = "enable" if enabled else "disable"
    return runner.run(_sudo(["systemctl", verb, "--now", name])).code == 0


# Catalog of safe optimization tasks: name -> (description, needs, argv)
TASKS: dict[str, tuple[str, str, list[str]]] = {
    "apt-clean": ("remove downloaded .deb package cache", "apt-get", ["apt-get", "clean"]),
    "apt-autoremove": ("remove packages no longer needed as dependencies", "apt-get",
                       ["apt-get", "autoremove", "-y"]),
    "dnf-clean": ("clear dnf metadata/package cache", "dnf", ["dnf", "clean", "all"]),
    "pacman-clean": ("drop old package versions from cache", "paccache", ["paccache", "-r"]),
    "brew-cleanup": ("remove old Homebrew versions and cache", "brew", ["brew", "cleanup", "--prune=all"]),
    "pip-cache-purge": ("clear pip download cache", "pip3", [sys.executable, "-m", "pip", "cache", "purge"]),
    "npm-cache-clean": ("clear npm cache", "npm", ["npm", "cache", "clean", "--force"]),
    "journal-vacuum": ("shrink systemd journal to 200M", "journalctl", ["journalctl", "--vacuum-size=200M"]),
    "fstrim": ("TRIM free SSD blocks", "fstrim", ["fstrim", "-av"]),
    "swappiness-10": ("prefer RAM over swap (vm.swappiness=10, until reboot)", "sysctl",
                      ["sysctl", "-w", "vm.swappiness=10"]),
    "flatpak-unused": ("remove unused flatpak runtimes", "flatpak", ["flatpak", "uninstall", "--unused", "-y"]),
}
ROOT_TASKS = {"apt-clean", "apt-autoremove", "dnf-clean", "pacman-clean", "journal-vacuum",
              "fstrim", "swappiness-10"}


def available_tasks() -> dict[str, str]:
    return {k: v[0] for k, v in TASKS.items() if shutil.which(v[1])}


def run_task(name: str, runner: Runner) -> bool:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; known: {', '.join(TASKS)}")
    argv = TASKS[name][2]
    return runner.run(_sudo(argv) if name in ROOT_TASKS else argv).code == 0


def analyze(runner: Runner) -> list[dict]:
    """Read-only checks; each finding may point at a task from TASKS."""
    findings = []
    i = info()
    if i["disk_home"]["used_pct"] > 85:
        findings.append({"issue": f"disk {i['disk_home']['used_pct']}% full",
                         "suggest": "run `envman file junk` and clean caches", "task": None})
    mem = _meminfo()
    if mem.get("MemTotal") and mem.get("MemAvailable", 0) / mem["MemTotal"] < 0.1:
        findings.append({"issue": "less than 10% memory available",
                         "suggest": "check `envman sys top` for heavy processes", "task": None})
    try:
        with open("/proc/sys/vm/swappiness") as f:
            sw = int(f.read())
        if sw > 30 and mem.get("MemTotal", 0) >= 8 << 30:
            findings.append({"issue": f"vm.swappiness={sw} on a machine with ≥8G RAM",
                             "suggest": "lower swappiness", "task": "swappiness-10"})
    except OSError:
        pass
    if IS_LINUX and shutil.which("systemctl"):
        failed = runner.query(["systemctl", "--failed", "--no-legend", "--no-pager"]).out
        if failed.strip():
            units = [l.replace("●", "").split()[0] for l in failed.splitlines() if l.strip()]
            findings.append({"issue": "failed systemd units: " + ", ".join(units),
                             "suggest": "inspect with journalctl -u <unit>", "task": None})
        j = runner.query(["journalctl", "--disk-usage"]).out
        if "G" in j:
            findings.append({"issue": j.strip(), "suggest": "vacuum the journal", "task": "journal-vacuum"})
    for path, task in ((os.path.expanduser("~/.cache/pip"), "pip-cache-purge"),
                       (os.path.expanduser("~/.npm/_cacache"), "npm-cache-clean"),
                       ("/var/cache/apt/archives", "apt-clean")):
        if os.path.isdir(path) and task in available_tasks():
            s = _size(Path(path))
            if s > 200 << 20:
                findings.append({"issue": f"{path} uses {human(s)}", "suggest": TASKS[task][0], "task": task})
    return findings
