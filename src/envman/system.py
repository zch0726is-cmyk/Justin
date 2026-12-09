"""System inspection and low-level optimization, delegated to the OS backend.

Optimizations are a fixed catalog of known-safe tasks per platform; nothing here
runs an arbitrary command. `analyze` is read-only and suggests which tasks apply.
"""
from __future__ import annotations

import os
import platform as _pyplatform
import shutil
from pathlib import Path

from . import platforms
from .files import _size, human
from .providers import Runner

PACKAGE_MANAGERS = ("apt-get", "dnf", "pacman", "brew", "mas", "flatpak", "snap", "winget", "scoop", "choco",
                    "pip3", "pip", "npm", "cargo")


def info(runner: Runner | None = None) -> dict:
    plat = platforms.current(runner)
    du = shutil.disk_usage(Path.home())
    d = {
        "platform": plat.name,
        "os": plat.os_name(),
        "arch": _pyplatform.machine(),
        "python": _pyplatform.python_version(),
        "cpus": os.cpu_count(),
        "admin": plat.is_admin(),
        "disk_home": {"total": human(du.total), "free": human(du.free),
                      "used_pct": round(100 * du.used / du.total, 1)},
        "package_managers": [m for m in PACKAGE_MANAGERS if shutil.which(m)],
    }
    if hasattr(os, "getloadavg"):
        d["load"] = [round(x, 2) for x in os.getloadavg()]
    mem = plat.memory()
    if mem:
        d["memory"] = {k: human(v) for k, v in mem.items()}
    return d


def top_processes(runner: Runner, n: int = 10) -> list[dict]:
    return platforms.current(runner).top_processes(n)


def services(runner: Runner) -> list[dict]:
    return platforms.current(runner).services()


def set_service(name: str, enabled: bool, runner: Runner) -> bool:
    return platforms.current(runner).set_service(name, enabled)


def _applicable(t) -> bool:
    return t.needs is None or shutil.which(t.needs) is not None


def available_tasks(runner: Runner | None = None) -> dict[str, str]:
    plat = platforms.current(runner)
    return {k: t.description + (" [admin]" if t.admin else "") for k, t in plat.tasks().items() if _applicable(t)}


def run_task(name: str, runner: Runner) -> bool:
    plat = platforms.current(runner)
    tasks = plat.tasks()
    if name not in tasks:
        raise ValueError(f"unknown task {name!r}; known here: {', '.join(tasks)}")
    t = tasks[name]
    if not _applicable(t):
        raise ValueError(f"task {name!r} needs {t.needs}, which is not installed")
    if t.func:
        if runner.dry_run:
            print(f"[dry-run] would run task {name}: {t.description}")
            return True
        print(t.func())
        return True
    for step in t.steps:
        if runner.run(plat.elevate(step) if t.admin else step).code != 0:
            return False
    return True


def analyze(runner: Runner) -> list[dict]:
    """Common checks plus the platform's own."""
    plat = platforms.current(runner)
    findings = []
    du = shutil.disk_usage(Path.home())
    if du.used / du.total > 0.85:
        findings.append({"issue": f"disk {100 * du.used / du.total:.0f}% full",
                         "suggest": "run `envman file junk` and clean caches", "task": None})
    mem = plat.memory()
    if mem.get("total") and mem.get("available", 0) / mem["total"] < 0.1:
        findings.append({"issue": "less than 10% memory available",
                         "suggest": "check `envman sys top` for heavy processes", "task": None})
    findings += plat.analyze()
    avail = available_tasks(runner)
    for path, task in ((Path.home() / ".cache" / "pip", "pip-cache-purge"),
                       (Path.home() / "Library" / "Caches" / "pip", "pip-cache-purge"),
                       (Path.home() / ".npm" / "_cacache", "npm-cache-clean"),
                       (Path("/var/cache/apt/archives"), "apt-clean")):
        if path.is_dir() and task in avail:
            s = _size(path)
            if s > 200 << 20:
                findings.append({"issue": f"{path} uses {human(s)}", "suggest": avail[task], "task": task})
    return findings
