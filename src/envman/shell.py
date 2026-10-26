"""Generate shell code that activates/deactivates a profile in the *current* shell.

A child process cannot change its parent's environment, so `envman use` prints
code and the shell wrapper (see `envman init`) evals it. Everything envman sets
is tracked in ENVMAN_* variables so switching reverts the previous profile first.
"""
from __future__ import annotations

import shlex
from collections.abc import Mapping

from .config import Profile

SHELLS = ("bash", "zsh", "fish")


def _export(shell: str, k: str, v: str) -> str:
    if shell == "fish":
        return f"set -gx {k} {shlex.quote(v)}"
    return f"export {k}={shlex.quote(v)}"


def _unset(shell: str, k: str) -> str:
    return f"set -e {k}" if shell == "fish" else f"unset {k}"


def _split(v: str | None) -> list[str]:
    return [x for x in (v or "").split(":") if x]


def deactivate_lines(environ: Mapping[str, str], shell: str) -> tuple[list[str], dict[str, str]]:
    """Lines reverting the active profile, plus the resulting env (for chaining)."""
    env = dict(environ)
    lines: list[str] = []
    if "ENVMAN_ACTIVE" not in env:
        return lines, env
    for k in _split(env.get("ENVMAN_VARS")):
        orig = env.get(f"ENVMAN_ORIG_{k}")
        if orig is not None:
            lines += [_export(shell, k, orig), _unset(shell, f"ENVMAN_ORIG_{k}")]
            env[k] = orig
        else:
            lines.append(_unset(shell, k))
            env.pop(k, None)
        env.pop(f"ENVMAN_ORIG_{k}", None)
    added = _split(env.get("ENVMAN_PATH"))
    if added:
        path = [p for p in _split(env.get("PATH")) if p not in added]
        env["PATH"] = ":".join(path)
        lines.append(_export(shell, "PATH", env["PATH"]))
    for k in ("ENVMAN_ACTIVE", "ENVMAN_VARS", "ENVMAN_PATH"):
        lines.append(_unset(shell, k))
        env.pop(k, None)
    return lines, env


def activate_script(profile: Profile | None, environ: Mapping[str, str], shell: str) -> str:
    """Script switching to `profile` (None = just deactivate)."""
    lines, env = deactivate_lines(environ, shell)
    if profile is not None:
        for k, v in profile.env.items():
            if k in env:
                lines.append(_export(shell, f"ENVMAN_ORIG_{k}", env[k]))
            lines.append(_export(shell, k, v))
        if profile.path_prepend:
            cur = _split(env.get("PATH"))
            new = profile.path_prepend + [p for p in cur if p not in profile.path_prepend]
            lines.append(_export(shell, "PATH", ":".join(new)))
            lines.append(_export(shell, "ENVMAN_PATH", ":".join(profile.path_prepend)))
        lines.append(_export(shell, "ENVMAN_VARS", ":".join(profile.env)))
        lines.append(_export(shell, "ENVMAN_ACTIVE", profile.name))
    return "\n".join(lines) + ("\n" if lines else "")


def init_script(shell: str) -> str:
    """Wrapper so `envman use/off` affect the current shell."""
    if shell == "fish":
        return (
            "function envman\n"
            "  if test (count $argv) -ge 1; and contains -- $argv[1] use off\n"
            "    command envman $argv --shell fish | source\n"
            "  else\n"
            "    command envman $argv\n"
            "  end\n"
            "end\n"
        )
    return (
        "envman() {\n"
        '  case "$1" in\n'
        "    use|off)\n"
        f'      local __out; __out="$(command envman "$@" --shell {shell})" || return $?\n'
        '      eval "$__out" ;;\n'
        '    *) command envman "$@" ;;\n'
        "  esac\n"
        "}\n"
    )
