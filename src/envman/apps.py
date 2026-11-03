"""Installed-software inventory, install/remove of system packages, app permissions.

Listing and permissions come from the OS backend; installs go through providers.
"""
from __future__ import annotations

from . import platforms
from .providers import PROVIDERS, ProviderError, Runner, get_provider


def detected_sources(runner: Runner | None = None) -> list[str]:
    return platforms.current(runner).app_sources()


def list_apps(runner: Runner, source: str | None = None, query: str = "") -> list[dict]:
    plat = platforms.current(runner)
    rows: list[dict] = []
    for src in [source] if source else plat.app_sources():
        try:
            found = plat.list_apps(src)
        except ValueError as e:
            raise ProviderError(f"{e} (sources here: {', '.join(plat.app_sources())})") from None
        rows += [{**r, "source": src} for r in found if query.lower() in r["name"].lower()]
    return rows


def install(name: str, source: str, runner: Runner, version: str = "") -> bool:
    plat = platforms.current(runner)
    if source not in plat.install_sources:
        raise ProviderError(f"cannot install from {source!r} on {plat.name}; use one of {', '.join(plat.install_sources)}")
    return get_provider({"provider": source, "package": name}, runner).install(version)


def remove(name: str, source: str, runner: Runner) -> bool:
    plat = platforms.current(runner)
    if source not in plat.install_sources or source == "script":
        raise ProviderError(f"cannot remove via {source!r} on {plat.name}")
    return get_provider({"provider": source, "package": name}, runner).remove()


def permissions(name: str, source: str, runner: Runner) -> dict:
    return platforms.current(runner).app_permissions(name, source)


def set_permission(name: str, source: str, change: str, runner: Runner) -> bool:
    return platforms.current(runner).set_app_permission(name, source, change)
