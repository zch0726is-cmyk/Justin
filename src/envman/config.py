"""Locations and loading of envman configuration (profiles, tool registry, state)."""
from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(Exception):
    pass


def home() -> Path:
    """Config root: $ENVMAN_HOME, else %APPDATA%\\envman on Windows, else ~/.config/envman."""
    env = os.environ.get("ENVMAN_HOME")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "envman"
    return Path.home() / ".config" / "envman"


def expand(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(value))


@dataclass
class Profile:
    name: str
    description: str = ""
    env: dict[str, str] = field(default_factory=dict)
    path_prepend: list[str] = field(default_factory=list)
    tools: dict[str, str] = field(default_factory=dict)  # tool name -> version ("" = any)


def _read_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))  # tolerate BOMs from Windows editors
    except FileNotFoundError:
        raise ConfigError(f"not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from None


def profiles_dir() -> Path:
    return home() / "profiles"


def list_profiles() -> list[str]:
    d = profiles_dir()
    return sorted(p.stem for p in d.glob("*.toml")) if d.is_dir() else []


def load_profile(name: str, _seen: tuple[str, ...] = ()) -> Profile:
    """Load a profile, resolving `extends` (child overrides parent)."""
    if name in _seen:
        raise ConfigError("profile inheritance cycle: " + " -> ".join((*_seen, name)))
    data = _read_toml(profiles_dir() / f"{name}.toml")
    parent = data.get("extends")
    prof = load_profile(parent, (*_seen, name)) if parent else Profile(name=name)
    prof.name = name
    prof.description = data.get("description", prof.description)
    prof.env.update({k: expand(str(v)) for k, v in data.get("env", {}).items()})
    for p in data.get("path", {}).get("prepend", []):
        p = expand(p)
        if p in prof.path_prepend:
            prof.path_prepend.remove(p)
        prof.path_prepend.append(p)
    prof.tools.update({k: str(v) for k, v in data.get("tools", {}).items()})
    return prof


def load_tool_registry() -> dict[str, dict]:
    """Tool definitions from <home>/tools.toml: [tools.<name>] provider/package/..."""
    path = home() / "tools.toml"
    if not path.exists():
        return {}
    return _read_toml(path).get("tools", {})


# ---- installed-tool state -------------------------------------------------

def state_path() -> Path:
    return home() / "state.json"


def load_state() -> dict:
    try:
        return json.loads(state_path().read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"installed": {}}


def save_state(state: dict) -> None:
    state_path().parent.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
