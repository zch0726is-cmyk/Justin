"""Discover AI coding tools on this machine and manage their permission settings.

Structured editing is supported where the config format is known:
  - Claude Code: ~/.claude/settings.json  permissions.allow / ask / deny, defaultMode
  - Codex CLI:   ~/.codex/config.toml     approval_policy, sandbox_mode
Other tools are detected and their config files reported for manual review.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import tomllib
from pathlib import Path

from .config import ConfigError

H = Path.home()
KNOWN = {
    "claude-code": {"bin": "claude", "configs": [H / ".claude" / "settings.json"]},
    "codex": {"bin": "codex", "configs": [H / ".codex" / "config.toml"]},
    "gemini-cli": {"bin": "gemini", "configs": [H / ".gemini" / "settings.json"]},
    "copilot-cli": {"bin": "copilot", "configs": [H / ".copilot" / "config.json"]},
    "cursor": {"bin": "cursor", "configs": [H / ".cursor" / "cli-config.json", H / ".cursor" / "mcp.json"]},
    "aider": {"bin": "aider", "configs": [H / ".aider.conf.yml"]},
    "ollama": {"bin": "ollama", "configs": []},
}
KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
            "GITHUB_TOKEN", "GH_TOKEN", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN", "OPENROUTER_API_KEY")
CODEX_VALUES = {"approval_policy": ("untrusted", "on-failure", "on-request", "never"),
                "sandbox_mode": ("read-only", "workspace-write", "danger-full-access")}
CLAUDE_LISTS = ("allow", "ask", "deny")
CLAUDE_MODES = ("default", "acceptEdits", "plan", "bypassPermissions")


def scan() -> list[dict]:
    out = []
    for name, d in KNOWN.items():
        path = shutil.which(d["bin"])
        cfgs = [str(c) for c in d["configs"] if c.exists()]
        if path or cfgs:
            out.append({"tool": name, "binary": path, "configs": cfgs})
    return out


def exposed_keys() -> list[str]:
    """Names (never values) of API credentials visible to every program in this shell."""
    return [k for k in KEY_VARS if os.environ.get(k)]


def show(tool: str) -> dict:
    if tool == "claude-code":
        cfg = _claude_load()
        perms = cfg.get("permissions", {})
        res = {k: perms.get(k, []) for k in CLAUDE_LISTS}
        res["defaultMode"] = perms.get("defaultMode", "default")
        return res
    if tool == "codex":
        p = KNOWN["codex"]["configs"][0]
        data = tomllib.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}
        return {k: data.get(k, "(default)") for k in CODEX_VALUES}
    if tool in KNOWN:
        return {"configs": [str(c) for c in KNOWN[tool]["configs"] if c.exists()],
                "note": "no structured permission editing for this tool; review the files above"}
    raise ConfigError(f"unknown AI tool {tool!r} (known: {', '.join(KNOWN)})")


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(prefix=".envman-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        if os.name == "posix":
            path.chmod(0o600)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


# ---- Claude Code -----------------------------------------------------------------

def _claude_path() -> Path:
    return KNOWN["claude-code"]["configs"][0]


def _claude_load() -> dict:
    p = _claude_path()
    try:
        return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}
    except json.JSONDecodeError as e:
        raise ConfigError(f"{p} is not valid JSON: {e}") from None


def _claude_save(cfg: dict) -> None:
    p = _claude_path()
    if p.exists():
        _write_private(p.with_suffix(".json.envman-bak"), p.read_text(encoding="utf-8-sig"))
    _write_private(p, json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


def claude_rule(kind: str, rule: str, remove: bool = False) -> list[str]:
    """Add/remove a permission rule like 'Bash(npm run test:*)' in allow/ask/deny."""
    if kind not in CLAUDE_LISTS:
        raise ConfigError(f"kind must be one of {CLAUDE_LISTS}")
    if not re.match(r"^[A-Za-z_][\w-]*(\(.*\))?$", rule):
        raise ConfigError(f"malformed rule {rule!r}; expected Tool or Tool(specifier)")
    cfg = _claude_load()
    lst = cfg.setdefault("permissions", {}).setdefault(kind, [])
    if remove:
        if rule in lst:
            lst.remove(rule)
    else:
        for other in CLAUDE_LISTS:  # a rule lives in one list only
            if other != kind and rule in cfg["permissions"].get(other, []):
                cfg["permissions"][other].remove(rule)
        if rule not in lst:
            lst.append(rule)
    _claude_save(cfg)
    return lst


def claude_mode(mode: str) -> None:
    if mode not in CLAUDE_MODES:
        raise ConfigError(f"mode must be one of {CLAUDE_MODES}")
    cfg = _claude_load()
    cfg.setdefault("permissions", {})["defaultMode"] = mode
    _claude_save(cfg)


# ---- Codex -------------------------------------------------------------------------

def codex_set(key: str, value: str) -> None:
    if key not in CODEX_VALUES or value not in CODEX_VALUES[key]:
        raise ConfigError(f"valid: {CODEX_VALUES}")
    p = KNOWN["codex"]["configs"][0]
    text = p.read_text(encoding="utf-8-sig") if p.exists() else ""
    line = f'{key} = "{value}"'
    pat = re.compile(rf"^{key}\s*=.*$", re.M)
    if pat.search(text.split("\n[", 1)[0]):
        head, sep, rest = text.partition("\n[")
        text = pat.sub(line, head, count=1) + sep + rest
    else:
        text = line + "\n" + text  # top-level keys must precede tables
    tomllib.loads(text)  # refuse to write something Codex could not parse
    _write_private(p, text)
