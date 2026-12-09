from __future__ import annotations

import argparse
import os
import sys

import json

from . import __version__, aitools, apps, config, files, platforms, policy, shell, system, tools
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
    if os.name == "nt":
        return "powershell"
    s = os.path.basename(os.environ.get("SHELL", "bash"))
    return s if s in shell.SHELLS else "bash"


def cmd_init(a) -> int:
    print(shell.init_script(a.shell), end="")
    return 0


def cmd_use(a) -> int:
    prof = config.load_profile(a.profile)
    if a.sync and not tools.sync(prof, Runner(a.dry_run)):
        print(f"envman: tool synchronization failed; '{prof.name}' was not activated", file=sys.stderr)
        return 1
    print(shell.activate_script(prof, os.environ, a.shell), end="")
    print(f"envman: switched to '{prof.name}'", file=sys.stderr)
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
        config.validate_profile_name(a.name)
        f = config.profiles_dir() / f"{a.name}.toml"
        if f.exists():
            print(f"{f} already exists", file=sys.stderr)
            return 1
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(PROFILE_TEMPLATE.format(name=a.name), encoding="utf-8")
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


def _show(obj) -> None:
    if isinstance(obj, (dict, list)):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    elif obj is not None:
        print(obj)


def _done(action: str, args: dict, ok) -> int:
    policy.audit(action, args, "user", ok=ok is not False)
    return 0 if ok is not False else 1


def cmd_ai(a) -> int:
    from .ai.agent import Agent, tty_confirm

    # --yes may streamline ordinary writes; system-level changes still need
    # an explicit terminal confirmation unless the policy says allow.
    confirm = (lambda name, risk, args: risk == "write" or tty_confirm(name, risk, args)) if a.yes else tty_confirm
    agent = Agent(runner=Runner(a.dry_run), confirm=confirm)
    if a.prompt:
        print(agent.ask(" ".join(a.prompt)))
        return 0
    print("envman AI — describe what you need; empty line or Ctrl-D to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            return 0
        print(agent.ask(q))


def cmd_perm(a) -> int:
    if a.action == "list":
        pol = policy.load_policy()
        from .ai.actions import ACTIONS
        print("levels: " + ", ".join(f"{k}={v}" for k, v in pol["levels"].items()))
        for name, act in ACTIONS.items():
            print(f"  {name:<26}{act.risk:<8}{policy.decide(name, act.risk, pol)}")
        print("protected (extra): " + (", ".join(pol["protected_paths"]) or "-"))
    elif a.action == "set":
        if len(a.args) != 2:
            print("usage: envman perm set <read|write|system|ACTION> <allow|ask|deny>", file=sys.stderr)
            return 2
        policy.set_rule(*a.args)
    elif a.action == "protect":
        pol = policy.load_policy()
        pol["protected_paths"] += [os.path.abspath(os.path.expanduser(p)) for p in a.args]
        policy.save_policy(pol)
    elif a.action == "reset":
        policy.policy_path().unlink(missing_ok=True)
    return 0


def cmd_audit(a) -> int:
    import time
    for r in policy.read_audit(a.n):
        ts = time.strftime("%m-%d %H:%M", time.localtime(r["ts"]))
        ok = {True: "ok", False: "FAIL", None: ""}[r.get("ok")]
        print(f"{ts} {r['source']:<4}{r['decision']:<9}{ok:<5}{r['action']} {json.dumps(r['args'], ensure_ascii=False)}")
    return 0


def cmd_file(a) -> int:
    act, p = a.action, a.args
    if a.dry_run and act in ("backup", "restore", "trash", "untrash", "empty-trash", "chmod"):
        print(f"[dry-run] would run: file {act} {' '.join(p)}")
        return 0
    if act == "backup":
        return _done("backup_files", {"paths": p}, _show(files.backup(p, a.label)))
    if act == "backups":
        for b in files.list_backups():
            print(f"{b['id']:<40}{files.human(b['size']):>8}  " + ", ".join(b["paths"]))
        return 0
    if act == "restore":
        return _done("restore_backup", {"id": p[0]}, _show(files.restore_backup(p[0], a.to)))
    if act == "trash":
        for m in files.trash(p):
            print(f"trashed {m['original']}  (undo: envman file untrash {m['id']})")
        return _done("trash_files", {"paths": p}, True)
    if act == "trash-list":
        for m in files.list_trash():
            print(f"{m['id']:<24}{files.human(m['size']):>8}  {m['original']}")
        return 0
    if act == "untrash":
        return _done("restore_trash", {"id": p[0]}, _show(files.restore_trash(p[0])))
    if act == "empty-trash":
        result = files.empty_trash(a.days)
        _show(result)
        return _done("empty_trash", {"older_days": a.days}, not result["failed"])
    if act == "junk":
        rows = files.find_junk(scan_dir=p[0] if p else None)
        for r in rows:
            print(f"{r['human']:>8}  {r['path']}  ({r['reason']})")
        return 0
    if act == "perms":
        _show(files.find_loose_permissions(p[0] if p else "~"))
        return 0
    if act == "chmod":
        return _done("chmod_path", {"path": p[0], "mode": p[1]}, _show(files.chmod(p[0], p[1])))
    return 2


def cmd_sys(a) -> int:
    r = Runner(a.dry_run)
    if a.action == "info":
        _show(system.info())
    elif a.action == "top":
        _show(system.top_processes(r))
    elif a.action == "services":
        for s in system.services(r):
            print(s["name"])
    elif a.action == "analyze":
        for f in system.analyze(r):
            print(f"- {f['issue']}\n    → {f['suggest']}" + (f"  (envman sys optimize {f['task']})" if f["task"] else ""))
    elif a.action == "tasks":
        for k, v in system.available_tasks().items():
            print(f"  {k:<18}{v}")
    elif a.action == "optimize":
        return _done("run_optimization", {"task": a.args[0]}, system.run_task(a.args[0], r))
    elif a.action == "service":
        name, state = a.args
        return _done("set_service", {"name": name, "enabled": state == "on"}, system.set_service(name, state == "on", r))
    return 0


def cmd_app(a) -> int:
    r = Runner(a.dry_run)
    if a.action == "list":
        for x in apps.list_apps(r, a.source, a.args[0] if a.args else ""):
            print(f"{x['source']:<8}{x['name']:<40}{x['version']}")
        return 0
    if not a.source:
        print("--source is required; sources here: " + ", ".join(apps.detected_sources(r))
              + "; installers: " + ", ".join(platforms.current(r).install_sources), file=sys.stderr)
        return 2
    name = a.args[0]
    if a.action == "install":
        return _done("app_install", {"name": name, "source": a.source}, apps.install(name, a.source, r))
    if a.action == "remove":
        return _done("app_remove", {"name": name, "source": a.source}, apps.remove(name, a.source, r))
    if a.action == "perms":
        _show(apps.permissions(name, a.source, r))
        return 0
    if a.action == "perm-set":
        change = " ".join(a.args[1:])
        return _done("set_app_permission", {"name": name, "source": a.source, "change": change},
                     apps.set_permission(name, a.source, change, r))
    return 2


def cmd_aitools(a) -> int:
    p = a.args
    if a.action == "scan":
        _show({"tools": aitools.scan(), "exposed_key_vars": aitools.exposed_keys()})
    elif a.action == "show":
        _show(aitools.show(p[0]))
    elif a.action == "rule":  # rule <allow|ask|deny> <Rule> (claude-code)
        _show(aitools.claude_rule(p[0], p[1], remove=a.remove))
        return _done("set_ai_tool_permission", {"tool": "claude-code", "kind": p[0], "rule": p[1]}, True)
    elif a.action == "mode":
        aitools.claude_mode(p[0])
        return _done("set_ai_tool_permission", {"tool": "claude-code", "kind": "mode", "rule": p[0]}, True)
    elif a.action == "codex":
        aitools.codex_set(p[0], p[1])
        return _done("set_ai_tool_permission", {"tool": "codex", "kind": p[0], "rule": p[1]}, True)
    return 0


def cmd_doctor(a) -> int:
    """Report platform, config location, AI readiness and shell integration."""
    import shutil
    plat = platforms.current()
    try:
        import anthropic
        sdk = f"anthropic {anthropic.__version__}"
    except ImportError:
        sdk = "missing (pip install 'envman[ai]')"
    creds = [k for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE") if os.environ.get(k)]
    rows = [
        ("envman", __version__),
        ("platform", f"{plat.name} — {plat.os_name()}"),
        ("admin", "yes" if plat.is_admin() else "no"),
        ("config dir", str(config.home())),
        ("shell", _default_shell()),
        ("active profile", os.environ.get("ENVMAN_ACTIVE", "none")),
        ("shell hook", _hook_hint()),
        ("AI SDK", sdk),
        ("AI credentials", ", ".join(creds) or "env var not set (ANTHROPIC_API_KEY or `ant auth login`)"),
        ("installers", ", ".join(s for s in plat.install_sources if shutil.which({"cask": "brew"}.get(s, s)))
         or "none found"),
        ("app sources", ", ".join(plat.app_sources()) or "none"),
    ]
    for k, v in rows:
        print(f"{k:<16}{v}")
    return 0


def _hook_hint() -> str:
    sh = _default_shell()
    return {"powershell": "envman init powershell | Out-String | Invoke-Expression  # in $PROFILE",
            "fish": "envman init fish | source  # in config.fish"}.get(sh, f'eval "$(envman init {sh})"  # in ~/.{sh}rc')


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
    sub.add_parser("doctor", help="check platform, config, AI and shell setup").set_defaults(fn=cmd_doctor)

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

    s = sub.add_parser("ai", help="ask the AI assistant (interactive if no prompt)")
    s.add_argument("prompt", nargs="*")
    s.add_argument("-y", "--yes", action="store_true", help="auto-approve write actions only; system actions still prompt")
    s.set_defaults(fn=cmd_ai)

    s = sub.add_parser("perm", help="AI permission policy: list | set TARGET DECISION | protect PATH | reset")
    s.add_argument("action", choices=["list", "set", "protect", "reset"])
    s.add_argument("args", nargs="*")
    s.set_defaults(fn=cmd_perm)

    s = sub.add_parser("audit", help="show the action audit log")
    s.add_argument("-n", type=int, default=20)
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("file", help="backup / trash / junk / permissions of files")
    s.add_argument("action", choices=["backup", "backups", "restore", "trash", "trash-list", "untrash",
                                      "empty-trash", "junk", "perms", "chmod"])
    s.add_argument("args", nargs="*")
    s.add_argument("--label", default="")
    s.add_argument("--to", help="restore: destination folder")
    s.add_argument("--days", type=int, default=30, help="empty-trash: only items older than N days")
    s.set_defaults(fn=cmd_file)

    s = sub.add_parser("sys", help="system info, services, analysis and optimization")
    s.add_argument("action", choices=["info", "top", "services", "analyze", "tasks", "optimize", "service"])
    s.add_argument("args", nargs="*")
    s.set_defaults(fn=cmd_sys)

    s = sub.add_parser("app", help="installed software and app permissions")
    s.add_argument("action", choices=["list", "install", "remove", "perms", "perm-set"])
    s.add_argument("args", nargs="*")
    s.add_argument("--source", help="linux: apt brew flatpak snap | macOS: apps brew cask mas | "
                                    "Windows: programs winget scoop choco | any: pip npm cargo")
    s.set_defaults(fn=cmd_app)

    s = sub.add_parser("aitools", help="AI tools on this machine and their permissions")
    s.add_argument("action", choices=["scan", "show", "rule", "mode", "codex"])
    s.add_argument("args", nargs="*")
    s.add_argument("--remove", action="store_true", help="rule: remove instead of add")
    s.set_defaults(fn=cmd_aitools)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a, extra = parser.parse_known_args(argv)
    if extra and a.cmd == "app" and a.action == "perm-set":
        a.args += extra  # flatpak override flags such as --nofilesystem=home are values here
    elif extra:
        parser.error("unrecognized arguments: " + " ".join(extra))
    if a.cmd == "profile" and a.action in ("show", "new") and not a.name:
        print("profile name required", file=sys.stderr)
        return 2
    need = {("file", "backup"): 1, ("file", "restore"): 1, ("file", "trash"): 1, ("file", "untrash"): 1,
            ("file", "chmod"): 2, ("sys", "optimize"): 1, ("sys", "service"): 2, ("app", "install"): 1,
            ("app", "remove"): 1, ("app", "perms"): 1, ("app", "perm-set"): 2, ("aitools", "show"): 1,
            ("aitools", "rule"): 2, ("aitools", "mode"): 1, ("aitools", "codex"): 2}
    n = need.get((a.cmd, getattr(a, "action", None)), 0)
    if n and len(getattr(a, "args", [])) < n:
        print(f"envman {a.cmd} {a.action}: needs {n} argument(s); see --help", file=sys.stderr)
        return 2
    try:
        return a.fn(a)
    except (config.ConfigError, ProviderError, ValueError, NotImplementedError, FileNotFoundError, PermissionError) as e:
        print(f"envman: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:  # e.g. piped into `head`
        sys.stderr.close()
        return 0


if __name__ == "__main__":
    sys.exit(main())
