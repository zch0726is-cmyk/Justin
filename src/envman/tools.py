"""Tool lifecycle: install / update / remove / list / outdated / sync."""
from __future__ import annotations

import time

from .config import ConfigError, Profile, load_state, load_tool_registry, save_state
from .providers import Provider, ProviderError, Runner, get_provider


def _provider(name: str, runner: Runner) -> Provider:
    reg = load_tool_registry()
    if name not in reg:
        raise ConfigError(f"tool {name!r} is not defined in tools.toml")
    return get_provider({"name": name, **reg[name]}, runner)


def _record(name: str, p: Provider, version: str | None) -> None:
    st = load_state()
    st.setdefault("installed", {})[name] = {
        "provider": p.name, "version": version or "", "updated": int(time.time())}
    save_state(st)


def install(name: str, version: str, runner: Runner) -> bool:
    p = _provider(name, runner)
    cur = p.installed_version()
    if cur and (not version or version == "latest" or cur == version
                or cur.startswith(version + ".") or cur.startswith(version + "-")):
        print(f"{name}: already installed ({cur})")
        if not runner.dry_run:
            _record(name, p, cur)
        return True
    if not p.install(version):
        print(f"{name}: install failed")
        return False
    if not runner.dry_run:
        _record(name, p, p.installed_version() or version)
    return True


def update(name: str, runner: Runner) -> bool:
    p = _provider(name, runner)
    if not p.installed_version():
        print(f"{name}: not installed")
        return False
    if not p.update():
        print(f"{name}: update failed")
        return False
    if not runner.dry_run:
        _record(name, p, p.installed_version())
    return True


def remove(name: str, runner: Runner) -> bool:
    p = _provider(name, runner)
    if not p.remove():
        print(f"{name}: remove failed")
        return False
    if not runner.dry_run:
        st = load_state()
        st.get("installed", {}).pop(name, None)
        save_state(st)
    return True


def status(runner: Runner, with_latest: bool = False) -> list[dict]:
    rows = []
    for name, spec in sorted(load_tool_registry().items()):
        try:
            p = get_provider({"name": name, **spec}, runner)
            cur = p.installed_version()
            latest = p.latest_version() if with_latest and cur else None
        except ProviderError as e:
            rows.append({"name": name, "provider": spec.get("provider", "?"),
                         "installed": None, "latest": None, "outdated": False, "error": str(e)})
            continue
        rows.append({"name": name, "provider": p.name, "installed": cur, "latest": latest,
                     "outdated": bool(cur and latest and cur != latest)})
    return rows


def sync(profile: Profile, runner: Runner) -> bool:
    """Install every tool a profile requires."""
    ok = True
    for name, version in profile.tools.items():
        ok &= install(name, version, runner)
    return ok
