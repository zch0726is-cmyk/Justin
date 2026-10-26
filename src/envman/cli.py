from __future__ import annotations

import argparse
import os
import sys

from . import __version__, config, shell, tools
from .providers import ProviderError, Runner

PROFILE_TEMPLATE = """\
description = "{name} environment"
# extends = "base"

[env]
# MY_VAR = "value"

[path]
prepend = []   # e.g. ["~/.local/bin"]

[tools]
# ripgrep = "latest"
"""


def _default_shell() -> str:
    s = os.path.basename(os.environ.get("SHELL", "bash"))
    return s if s in shell.SHELLS else "bash"


def cmd_init(a) -> int:
    print(shell.init_script(a.shell), end="")
    return 0


def cmd_use(a) -> int:
    prof = config.load_profile(a.profile)
    print(shell.activate_script(prof, os.environ, a.shell), end="")
    print(f"envman: switched to '{prof.name}'", file=sys.stderr)
    if a.sync and not tools.sync(prof, Runner(a.dry_run)):
        return 1
    return 0


def cmd_off(a) -> int:
    print(shell.activate_script(None, os.environ, a.shell), end="")
    return 0


def cmd_current(a) -> int:
    print(os.environ.get("ENVMAN_ACTIVE", "(none)"))
    return 0


def cmd_profile(a) -> int:
    if a.action == "list":
        active = os.environ.get("ENVMAN_ACTIVE")
        for n in config.list_profiles():
            print(("* " if n == active else "  ") + n)
    elif a.action == "show":
        p = config.load_profile(a.name)
        print(f"{p.name}: {p.description}")
        for k, v in p.env.items():
            print(f"  env   {k}={v}")
        for d in p.path_prepend:
            print(f"  path  {d}")
        for k, v in p.tools.items():
            print(f"  tool  {k} {v or 'any'}")
    elif a.action == "new":
        f = config.profiles_dir() / f"{a.name}.toml"
        if f.exists():
            print(f"{f} already exists", file=sys.stderr)
            return 1
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(PROFILE_TEMPLATE.format(name=a.name))
        print(f"created {f}")
    return 0


def cmd_tool(a) -> int:
    r = Runner(a.dry_run)
    if a.action == "list":
        rows = tools.status(r, with_latest=a.outdated)
        if a.outdated:
            rows = [x for x in rows if x["outdated"]]
        for x in rows:
            line = f"{x['name']:<16}{x['provider']:<8}{x['installed'] or '-':<14}"
            if x["latest"]:
                line += f"-> {x['latest']}"
            print(line + (f"  ! {x['error']}" if x.get("error") else ""))
        return 0
    if a.action == "install":
        ok = True
        for spec in a.names:
            name, _, ver = spec.partition("@")
            ok &= tools.install(name, ver, r)
        return 0 if ok else 1
    if a.action == "update":
        names = [x["name"] for x in tools.status(r) if x["installed"]] if a.all else a.names
        if not names:
            print("nothing to update (give tool names or --all)", file=sys.stderr)
            return 1
        return 0 if all([tools.update(n, r) for n in names]) else 1
    if a.action == "remove":
        return 0 if all([tools.remove(n, r) for n in a.names]) else 1
    return 2


def cmd_sync(a) -> int:
    name = a.profile or os.environ.get("ENVMAN_ACTIVE")
    if not name:
        print("no profile given and none active", file=sys.stderr)
        return 1
    return 0 if tools.sync(config.load_profile(name), Runner(a.dry_run)) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="envman", description="Environment switching & tool management")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-n", "--dry-run", action="store_true", help="print install/update commands without running")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="print shell integration (eval it in your rc file)")
    s.add_argument("shell", choices=shell.SHELLS)
    s.set_defaults(fn=cmd_init)

    for name, fn, help_ in (("use", cmd_use, "switch to a profile"), ("off", cmd_off, "deactivate current profile")):
        s = sub.add_parser(name, help=help_)
        if name == "use":
            s.add_argument("profile")
            s.add_argument("--sync", action="store_true", help="also install the profile's tools")
        s.add_argument("--shell", choices=shell.SHELLS, default=_default_shell())
        s.set_defaults(fn=fn)

    sub.add_parser("current", help="show active profile").set_defaults(fn=cmd_current)

    s = sub.add_parser("profile", help="list/show/create profiles")
    s.add_argument("action", choices=["list", "show", "new"])
    s.add_argument("name", nargs="?")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("tool", help="install/update/remove/list tools")
    s.add_argument("action", choices=["list", "install", "update", "remove"])
    s.add_argument("names", nargs="*", help="tool names (install accepts name@version)")
    s.add_argument("--all", action="store_true", help="update: all installed tools")
    s.add_argument("--outdated", action="store_true", help="list: only tools with a newer version")
    s.set_defaults(fn=cmd_tool)

    s = sub.add_parser("sync", help="install all tools required by a profile")
    s.add_argument("profile", nargs="?")
    s.set_defaults(fn=cmd_sync)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "profile" and a.action in ("show", "new") and not a.name:
        print("profile name required", file=sys.stderr)
        return 2
    try:
        return a.fn(a)
    except (config.ConfigError, ProviderError) as e:
        print(f"envman: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
