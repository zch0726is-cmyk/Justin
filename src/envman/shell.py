"""Generate shell code that activates/deactivates a profile in the *current* shell.

A child process cannot change its parent's environment, so `envman use` prints
code and the shell wrapper (see `envman init`) evals it. Everything envman sets
is tracked in ENVMAN_* variables so switching reverts the previous profile first.
"""
from __future__ import annotations

import os
import shlex
from collections.abc import Mapping

from .config import Profile

SHELLS = ("bash", "zsh", "fish", "powershell")


def _ps_quote(v: str) -> str:
    return "'" + v.replace("'", "''") + "'"


def _export(shell: str, k: str, v: str) -> str:
    if shell == "fish":
        return f"set -gx {k} {shlex.quote(v)}"
    if shell == "powershell":
        return f"$env:{k} = {_ps_quote(v)}"
    return f"export {k}={shlex.quote(v)}"


def _unset(shell: str, k: str) -> str:
    if shell == "fish":
        return f"set -e {k}"
    if shell == "powershell":
        return f"Remove-Item Env:{k} -ErrorAction SilentlyContinue"
    return f"unset {k}"


def path_sep(shell: str) -> str:
    """PATH separator as seen by this shell: ';' for PowerShell on Windows, else ':'."""
    return os.pathsep if shell == "powershell" else ":"


def _split(v: str | None, sep: str = ":") -> list[str]:
    return [x for x in (v or "").split(sep) if x]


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
    if "ENVMAN_ORIG_PATH" in env:
        if env.get("ENVMAN_PATH_WAS_SET") == "0":
            lines.append(_unset(shell, "PATH"))
            env.pop("PATH", None)
        else:
            env["PATH"] = env["ENVMAN_ORIG_PATH"]
            lines.append(_export(shell, "PATH", env["PATH"]))
        lines.append(_unset(shell, "ENVMAN_ORIG_PATH"))
        lines.append(_unset(shell, "ENVMAN_PATH_WAS_SET"))
        env.pop("ENVMAN_ORIG_PATH", None)
        env.pop("ENVMAN_PATH_WAS_SET", None)
    else:
        # Upgrade compatibility for shells activated by older envman versions.
        sep = path_sep(shell)
        added = _split(env.get("ENVMAN_PATH"), sep)
        if added:
            path = [p for p in _split(env.get("PATH"), sep) if p not in added]
            env["PATH"] = sep.join(path)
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
            sep = path_sep(shell)
            lines.append(_export(shell, "ENVMAN_ORIG_PATH", env.get("PATH", "")))
            lines.append(_export(shell, "ENVMAN_PATH_WAS_SET", "1" if "PATH" in env else "0"))
            cur = _split(env.get("PATH"), sep)
            new = profile.path_prepend + [p for p in cur if p not in profile.path_prepend]
            lines.append(_export(shell, "PATH", sep.join(new)))
            lines.append(_export(shell, "ENVMAN_PATH", sep.join(profile.path_prepend)))
        lines.append(_export(shell, "ENVMAN_VARS", ":".join(profile.env)))
        lines.append(_export(shell, "ENVMAN_ACTIVE", profile.name))
    return "\n".join(lines) + ("\n" if lines else "")


def init_script(shell: str) -> str:
    """Wrapper so `envman use/off` affect the current shell."""
    if shell == "powershell":
        return (
            "function envman {\n"
            "  $exe = Get-Command envman -CommandType Application -ErrorAction Stop | Select-Object -First 1\n"
            "  if ($args.Count -ge 1 -and @('use', 'off') -contains $args[0]) {\n"
            "    $out = & $exe @args --shell powershell\n"
            "    if ($LASTEXITCODE -eq 0 -and $out) { Invoke-Expression ($out -join \"`n\") }\n"
            "  } else {\n"
            "    & $exe @args\n"
            "  }\n"
            "}\n"
        )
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
