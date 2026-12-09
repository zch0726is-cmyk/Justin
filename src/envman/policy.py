"""Permission policy for actions (used by the AI agent) plus the audit log.

Every action has a risk level: read < write < system. The policy maps a risk
level (or a single action) to allow / ask / deny. Protected paths can never be
modified, whatever the policy says.
"""
from __future__ import annotations

import json
import os
import time
import tempfile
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
    path = policy_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(prefix=".policy-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            path.chmod(0o600)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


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
    config_real = Path(os.path.realpath(home()))
    for cand in (p, real):
        if cand == Path(cand.anchor):
            return "filesystem root"
        # home may itself live under a system path (/root, or /private/var/... via a symlink on macOS)
        in_home = _under(cand, h) or _under(cand, h_real)
        for root in plat.protected_roots() if not in_home else ():
            if _under(cand, Path(root)):
                return f"system path {root}"
        if _under(cand, home()) or _under(cand, config_real):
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
    real = Path(os.path.realpath(p))
    h = Path.home()
    return any(
        looks_secret(candidate) or any(
            _under(candidate, home_root / rel)
            for home_root in (h, Path(os.path.realpath(h)))
            for rel in platforms.current().home_protected
        )
        for candidate in (p, real)
    )


# ---- audit log -------------------------------------------------------------

def audit_path() -> Path:
    return home() / "audit.log"


def _redact(value):
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if any(s in k.lower() for s in
                ("password", "passwd", "secret", "token", "api_key", "authorization"))
                else _redact(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def audit(action: str, args: dict, decision: str, ok: bool | None = None, source: str = "cli") -> None:
    safe_args = _redact(args)
    if action == "run_command" and "argv" in safe_args:
        argv = safe_args["argv"]
        safe_args["argv"] = argv[:1] + (["[arguments omitted]"] if len(argv) > 1 else [])
    rec = {"ts": int(time.time()), "source": source, "action": action, "args": safe_args,
           "decision": decision, "ok": ok}
    path = audit_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    if os.name == "posix":
        path.chmod(0o600)


def read_audit(n: int = 20) -> list[dict]:
    try:
        lines = audit_path().read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(x) for x in lines[-n:] if x.strip()]
