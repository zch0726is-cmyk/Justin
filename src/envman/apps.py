"""Installed-software inventory, install/remove of system packages, app permissions."""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from .providers import PROVIDERS, ProviderError, Runner, get_provider

SOURCES = ("apt", "brew", "flatpak", "snap", "macos")
SYSTEM_SOURCES = ("apt", "brew", "flatpak", "snap", "pip", "npm", "cargo")


def detected_sources() -> list[str]:
    out = []
    if shutil.which("dpkg-query"):
        out.append("apt")
    for s in ("brew", "flatpak", "snap"):
        if shutil.which(s):
            out.append(s)
    if sys.platform == "darwin":
        out.append("macos")
    return out


def _parse_cols(text: str, skip: int = 0) -> list[tuple[str, str]]:
    rows = []
    for line in text.splitlines()[skip:]:
        parts = line.split()
        if parts:
            rows.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return rows


def list_apps(runner: Runner, source: str | None = None, query: str = "") -> list[dict]:
    rows: list[dict] = []
    for src in [source] if source else detected_sources():
        if src == "apt":
            pairs = _parse_cols(runner.query(["dpkg-query", "-W", "-f=${Package} ${Version}\n"]).out)
        elif src == "brew":
            pairs = _parse_cols(runner.query(["brew", "list", "--versions"]).out)
            pairs += _parse_cols(runner.query(["brew", "list", "--cask", "--versions"]).out)
        elif src == "flatpak":
            out = runner.query(["flatpak", "list", "--app", "--columns=application,version"]).out
            pairs = [tuple((l.split("\t") + [""])[:2]) for l in out.splitlines() if l.strip()]
        elif src == "snap":
            pairs = _parse_cols(runner.query(["snap", "list"]).out, skip=1)
        elif src == "macos":
            pairs = [(p.stem, "") for p in Path("/Applications").glob("*.app")]
        else:
            raise ProviderError(f"unknown source {src!r} (known: {', '.join(SOURCES)})")
        rows += [{"name": n, "version": v, "source": src} for n, v in pairs
                 if query.lower() in n.lower()]
    return rows


def install(name: str, source: str, runner: Runner, version: str = "") -> bool:
    if source not in SYSTEM_SOURCES:
        raise ProviderError(f"cannot install from {source!r}; use one of {', '.join(SYSTEM_SOURCES)}")
    return get_provider({"provider": source, "package": name}, runner).install(version)


def remove(name: str, source: str, runner: Runner) -> bool:
    if source not in PROVIDERS or source == "script":
        raise ProviderError(f"cannot remove via {source!r}")
    return get_provider({"provider": source, "package": name}, runner).remove()


# ---- permissions -------------------------------------------------------------------

_FLATPAK_FLAG = re.compile(
    r"^--(filesystem|nofilesystem|device|nodevice|socket|nosocket|share|unshare|"
    r"talk-name|no-talk-name|env)=[\w.:/~@*+=-]+$|^--reset$")
_SNAP_PLUG = re.compile(r"^[a-z0-9-]+:[a-z0-9-]+$")


def permissions(name: str, source: str, runner: Runner) -> dict:
    if source == "flatpak":
        r = runner.query(["flatpak", "info", "--show-permissions", name])
        ov = runner.query(["flatpak", "override", "--user", "--show", name])
        return {"source": source, "permissions": r.out, "user_overrides": ov.out}
    if source == "snap":
        r = runner.query(["snap", "connections", name])
        conns = []
        for line in r.out.splitlines()[1:]:
            p = line.split()
            if len(p) >= 3:
                conns.append({"interface": p[0], "plug": p[1], "slot": p[2]})
        return {"source": source, "connections": conns}
    if source == "macos":
        return {"source": source, "note": "macOS privacy permissions (TCC) can only be reset, "
                "e.g. set_app_permission with change='reset Camera' and the app's bundle id"}
    raise ProviderError(f"permission management not supported for {source!r} (flatpak, snap, macos)")


def set_permission(name: str, source: str, change: str, runner: Runner) -> bool:
    """flatpak: an override flag ('--nofilesystem=home'); snap: 'connect|disconnect app:plug';
    macos: 'reset <Service>'."""
    if source == "flatpak":
        if not _FLATPAK_FLAG.match(change):
            raise ProviderError(f"unsupported flatpak override {change!r}")
        return runner.run(["flatpak", "override", "--user", change, name]).code == 0
    if source == "snap":
        verb, _, plug = change.partition(" ")
        if verb not in ("connect", "disconnect") or not _SNAP_PLUG.match(plug) or not plug.startswith(name + ":"):
            raise ProviderError("snap change must be 'connect|disconnect <snap>:<plug>'")
        return runner.run(["sudo", "snap", verb, plug]).code == 0
    if source == "macos":
        verb, _, service = change.partition(" ")
        if verb != "reset" or not service.isalnum():
            raise ProviderError("macos change must be 'reset <Service>' e.g. 'reset Camera'")
        return runner.run(["tccutil", "reset", service, name]).code == 0
    raise ProviderError(f"permission management not supported for {source!r}")
