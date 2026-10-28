"""Permission policy for actions (used by the AI agent) plus the audit log.

Every action has a risk level: read < write < system. The policy maps a risk
level (or a single action) to allow / ask / deny. Protected paths can never be
modified, whatever the policy says.
"""
from __future__ import annotations

import json
import os
import time
import tomllib
from pathlib import Path

from . import platforms
from .config import ConfigError, home
from .platforms.base import looks_secret

DECISIONS = ("allow", "ask", "deny")
RISKS = ("read", "write", "system")
DEFAULT_LEVELS = {"read": "allow", "write": "ask", "system": "ask"}
DEFAULT_ACTIONS = {"run_command": "deny"}  # free-form shell is off unless the user opts in


def policy_path() -> Path:
    return home() / "policy.toml"


def load_policy() -> dict:
    data: dict = {}
    if policy_path().exists():
        try:
            data = tomllib.loads(policy_path().read_text(encoding="utf-8-sig"))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"invalid policy.toml: {e}") from None
    levels = {**DEFAULT_LEVELS, **data.get("levels", {})}
    return {"levels": levels, "actions": {**DEFAULT_ACTIONS, **data.get("actions", {})},
            "protected_paths": list(data.get("protected_paths", []))}


def _toml_str(v: str) -> str:
    return json.dumps(v, ensure_ascii=False)


def save_policy(pol: dict) -> None:
    lines = ["# envman permission policy: allow | ask | deny",
             "protected_paths = [" + ", ".join(_toml_str(p) for p in pol["protected_paths"]) + "]",
             "", "[levels]"]
    lines += [f"{k} = {_toml_str(v)}" for k, v in pol["levels"].items()]
    lines += ["", "[actions]"]
    lines += [f"{k} = {_toml_str(v)}" for k, v in sorted(pol["actions"].items())]
    policy_path().parent.mkdir(parents=True, exist_ok=True)
    policy_path().write_text("\n".join(lines) + "\n", encoding="utf-8")


def set_rule(target: str, decision: str) -> None:
    """target is a risk level (read/write/system) or an action name."""
    if decision not in DECISIONS:
        raise ConfigError(f"decision must be one of {DECISIONS}")
    pol = load_policy()
    (pol["levels"] if target in RISKS else pol["actions"])[target] = decision
    save_policy(pol)


def decide(action: str, risk: str, pol: dict | None = None) -> str:
    pol = pol or load_policy()
    return pol["actions"].get(action) or pol["levels"].get(risk, "ask")


# ---- path protection -------------------------------------------------------

def _norm(p: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def _under(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def protected_reason(path: str | Path, pol: dict | None = None) -> str | None:
    """Why `path` must not be modified, or None if it may be.

    Never touched, whatever the policy says: the filesystem root, the OS's system
    directories, the home directory itself, credential stores, envman's own data,
    and paths the user listed in policy.toml.
    """
    plat = platforms.current()
    p = _norm(path)
    real = Path(os.path.realpath(p))
    h = Path.home()
    h_real = Path(os.path.realpath(h))
    if p in (h, h_real) or real in (h, h_real):
        return "home directory itself"
    for cand in (p, real):
        if cand == Path(cand.anchor):
            return "filesystem root"
        # home may itself live under a system path (/root, or /private/var/... via a symlink on macOS)
        in_home = _under(cand, h) or _under(cand, h_real)
        for root in plat.protected_roots() if not in_home else ():
            if _under(cand, Path(root)):
                return f"system path {root}"
        if _under(cand, home()):
            return "envman's own data (backups, trash, policy)"
        for rel in plat.home_protected:
            if _under(cand, h / rel) or _under(cand, h_real / rel):
                return f"protected path ~/{rel}"
        for extra in (pol or load_policy())["protected_paths"]:
            if _under(cand, _norm(extra)):
                return f"user-protected path {extra}"
    return None


def is_secret(path: str | Path) -> bool:
    p = _norm(path)
    return looks_secret(p) or any(_under(p, Path.home() / rel) for rel in platforms.current().home_protected)


# ---- audit log -------------------------------------------------------------

def audit_path() -> Path:
    return home() / "audit.log"


def audit(action: str, args: dict, decision: str, ok: bool | None = None, source: str = "cli") -> None:
    rec = {"ts": int(time.time()), "source": source, "action": action, "args": args,
           "decision": decision, "ok": ok}
    audit_path().parent.mkdir(parents=True, exist_ok=True)
    with audit_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def read_audit(n: int = 20) -> list[dict]:
    try:
        lines = audit_path().read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(x) for x in lines[-n:] if x.strip()]
