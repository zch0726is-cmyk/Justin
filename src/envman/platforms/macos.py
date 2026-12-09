"""macOS backend: launchd agents/daemons and login items, Homebrew (formulae and
casks), Mac App Store, .app bundles, TCC privacy permissions, maintenance tasks."""
from __future__ import annotations

import os
import plistlib
import re
import shutil
import sqlite3
from pathlib import Path

from .base import Posix, Task

_LABEL = re.compile(r"^[\w.-]+$")
# TCC service name -> System Settings privacy pane anchor
TCC_PANES = {
    "Camera": "Privacy_Camera", "Microphone": "Privacy_Microphone", "ScreenCapture": "Privacy_ScreenCapture",
    "Accessibility": "Privacy_Accessibility", "SystemPolicyAllFiles": "Privacy_AllFiles",
    "AddressBook": "Privacy_Contacts", "Calendar": "Privacy_Calendars", "Reminders": "Privacy_Reminders",
    "Photos": "Privacy_Photos", "ListenEvent": "Privacy_ListenEvent", "PostEvent": "Privacy_Accessibility",
    "SystemPolicyDesktopFolder": "Privacy_FilesAndFolders", "SystemPolicyDocumentsFolder": "Privacy_FilesAndFolders",
    "SystemPolicyDownloadsFolder": "Privacy_FilesAndFolders", "AppleEvents": "Privacy_Automation",
    "BluetoothAlways": "Privacy_Bluetooth",
}
TCC_AUTH = {0: "denied", 1: "unknown", 2: "allowed", 3: "limited"}


class MacOS(Posix):
    name = "macos"
    install_sources = ("brew", "cask", "mas", "pip", "npm", "cargo")
    home_protected = Posix.home_protected + ("Library/Keychains", "Library/Application Support/com.apple.TCC")

    def os_name(self) -> str:
        import platform
        return f"macOS {platform.mac_ver()[0]} ({platform.machine()})"

    def uid(self) -> int:
        return os.getuid()

    def memory(self) -> dict:
        total = self.r.query(["sysctl", "-n", "hw.memsize"]).out
        vm = self.r.query(["vm_stat"]).out
        if not total.isdigit():
            return {}
        page = int((re.search(r"page size of (\d+) bytes", vm) or [0, 4096])[1])
        pages = {k: int(v) for k, v in re.findall(r"Pages (free|inactive|speculative|purgeable):\s+(\d+)", vm)}
        avail = page * (pages.get("free", 0) + pages.get("inactive", 0) + pages.get("speculative", 0))
        return {"total": int(total), "available": avail}

    # ---- launchd and login items ------------------------------------------------------
    def _launch_dirs(self) -> list[tuple[Path, str]]:
        return [(Path.home() / "Library" / "LaunchAgents", "user-agent"),
                (Path("/Library/LaunchAgents"), "agent"),
                (Path("/Library/LaunchDaemons"), "daemon")]

    def _plists(self) -> list[tuple[str, Path, str]]:
        out = []
        for d, kind in self._launch_dirs():
            for f in sorted(d.glob("*.plist")) if d.is_dir() else []:
                try:
                    label = plistlib.loads(f.read_bytes()).get("Label", f.stem)
                except (plistlib.InvalidFileException, OSError, ValueError):
                    label = f.stem
                out.append((label, f, kind))
        return out

    def _disabled(self, domain: str) -> set[str]:
        out = self.r.query(["launchctl", "print-disabled", domain]).out
        return {m[0] for m in re.findall(r'"([^"]+)"\s*=>\s*(disabled|true)', out)}

    def login_items(self) -> list[str]:
        r = self.r.query(["osascript", "-e", 'tell application "System Events" to get the name of every login item'])
        return [x.strip() for x in r.out.split(",") if x.strip()] if r.code == 0 else []

    def services(self) -> list[dict]:
        user_off = self._disabled(f"gui/{self.uid()}")
        sys_off = self._disabled("system")
        rows = []
        for label, path, kind in self._plists():
            off = (sys_off if kind == "daemon" else user_off)
            rows.append({"name": label, "state": "disabled" if label in off else "enabled",
                         "kind": kind, "path": str(path)})
        rows += [{"name": f"loginitem:{n}", "state": "enabled", "kind": "login-item"} for n in self.login_items()]
        return rows

    def set_service(self, name: str, enabled: bool) -> bool:
        if name.startswith("loginitem:"):
            item = name.split(":", 1)[1]
            if enabled:
                raise ValueError("re-adding a login item needs the app path; use System Settings > General > Login Items")
            if '"' in item or "\\" in item:
                raise ValueError("bad login item name")
            script = f'tell application "System Events" to delete login item "{item}"'
            return self.r.run(["osascript", "-e", script]).code == 0
        if not _LABEL.match(name):
            raise ValueError(f"bad launchd label {name!r}")
        match = [(p, k) for label, p, k in self._plists() if label == name]
        if not match:
            raise ValueError(f"no launchd job {name!r} (see `envman sys services`)")
        plist, kind = match[0]
        domain = "system" if kind == "daemon" else f"gui/{self.uid()}"
        wrap = self.elevate if kind == "daemon" else (lambda a: a)
        target = f"{domain}/{name}"
        if enabled:
            ok = self.r.run(wrap(["launchctl", "enable", target])).code == 0
            self.r.run(wrap(["launchctl", "bootstrap", domain, str(plist)]))  # fails harmlessly if loaded
        else:
            ok = self.r.run(wrap(["launchctl", "disable", target])).code == 0
            self.r.run(wrap(["launchctl", "bootout", target]))  # fails harmlessly if not running
        return ok

    # ---- maintenance ------------------------------------------------------------------
    def tasks(self) -> dict[str, Task]:
        t = super().tasks()
        t.update({
            "flush-dns": Task("flush the DNS cache", [["dscacheutil", "-flushcache"],
                                                      ["killall", "-HUP", "mDNSResponder"]], admin=True),
            "purge-memory": Task("release inactive/cached memory", [["purge"]], needs="purge", admin=True),
            "thin-snapshots": Task("thin local Time Machine snapshots to free disk space",
                                   [["tmutil", "thinlocalsnapshots", "/", "999999999999", "4"]],
                                   needs="tmutil", admin=True),
            "reindex-spotlight": Task("rebuild the Spotlight index (slow; fixes broken search)",
                                      [["mdutil", "-E", "/"]], needs="mdutil", admin=True),
            "mas-upgrade": Task("upgrade Mac App Store apps", [["mas", "upgrade"]], needs="mas"),
        })
        return t

    def analyze(self) -> list[dict]:
        findings = []
        mp = self.r.query(["memory_pressure"]).out
        m = re.search(r"free percentage:\s*(\d+)%", mp)
        if m and int(m.group(1)) < 15:
            findings.append({"issue": f"memory free {m.group(1)}%", "suggest": "check `envman sys top`",
                             "task": "purge-memory"})
        snaps = [l for l in self.r.query(["tmutil", "listlocalsnapshots", "/"]).out.splitlines()
                 if "com.apple.TimeMachine" in l]
        if snaps:
            findings.append({"issue": f"{len(snaps)} local Time Machine snapshots hold disk space",
                             "suggest": "thin local snapshots", "task": "thin-snapshots"})
        agents = [x for x in self._plists() if x[2] != "daemon"]
        if len(agents) > 15:
            findings.append({"issue": f"{len(agents)} launch agents start at login",
                             "suggest": "review with `envman sys services` and disable unneeded ones", "task": None})
        return findings

    # ---- software ---------------------------------------------------------------------
    def app_sources(self) -> list[str]:
        return ["apps"] + [s for s in ("brew", "mas") if shutil.which(s)]

    def _bundles(self) -> list[dict]:
        rows = []
        for d in (Path("/Applications"), Path("/Applications/Utilities"), Path.home() / "Applications"):
            for app in sorted(d.glob("*.app")) if d.is_dir() else []:
                info = {}
                try:
                    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
                except (OSError, plistlib.InvalidFileException, ValueError):
                    pass
                rows.append({"name": app.stem, "version": info.get("CFBundleShortVersionString", ""),
                             "id": info.get("CFBundleIdentifier", ""), "path": str(app)})
        return rows

    def list_apps(self, source: str) -> list[dict]:
        if source == "apps":
            return self._bundles()
        if source in ("brew", "cask"):
            rows = []
            for argv, kind in ((["brew", "list", "--versions"], "formula"),
                               (["brew", "list", "--cask", "--versions"], "cask")):
                for line in self.r.query(argv).out.splitlines():
                    p = line.split()
                    if p:
                        rows.append({"name": p[0], "version": p[-1] if len(p) > 1 else "", "kind": kind})
            return rows
        if source == "mas":
            rows = []
            for line in self.r.query(["mas", "list"]).out.splitlines():
                m = re.match(r"\s*(\d+)\s+(.+?)\s+\(([^)]*)\)\s*$", line)
                if m:
                    rows.append({"name": m.group(2), "version": m.group(3), "id": m.group(1)})
            return rows
        return super().list_apps(source)

    def bundle_id(self, name: str) -> str:
        if re.match(r"^[\w-]+(\.[\w-]+)+$", name):
            return name
        hits = [b for b in self._bundles() if b["name"].lower() == name.lower() and b["id"]]
        if not hits:
            raise ValueError(f"no app named {name!r} in /Applications; pass its bundle id instead")
        return hits[0]["id"]

    def app_permissions(self, name: str, source: str) -> dict:
        if source not in ("apps", "macos"):
            return super().app_permissions(name, source)
        bid = self.bundle_id(name)
        db = Path.home() / "Library" / "Application Support" / "com.apple.TCC" / "TCC.db"
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute("SELECT service, auth_value FROM access WHERE client = ?", (bid,)).fetchall()
            con.close()
        except sqlite3.Error as e:
            return {"source": "macos", "bundle_id": bid,
                    "note": f"cannot read the privacy database ({e}); grant your terminal Full Disk Access "
                            "to list permissions, or use change='open <Service>' to view them in System Settings"}
        return {"source": "macos", "bundle_id": bid,
                "permissions": {s.replace("kTCCService", ""): TCC_AUTH.get(v, str(v)) for s, v in rows}}

    def set_app_permission(self, name: str, source: str, change: str) -> bool:
        """'reset <Service>' revokes (app asks again); 'open <Service>' opens the System Settings pane.
        macOS does not let programs grant privacy permissions."""
        if source not in ("apps", "macos"):
            return super().set_app_permission(name, source, change)
        verb, _, service = change.partition(" ")
        if not service.isalnum():
            raise ValueError("change must be 'reset <Service>' or 'open <Service>', e.g. 'reset Camera'")
        if verb == "reset":
            return self.r.run(["tccutil", "reset", service, self.bundle_id(name)]).code == 0
        if verb == "open":
            pane = TCC_PANES.get(service, "Privacy")
            return self.r.run(["open", f"x-apple.systempreferences:com.apple.preference.security?{pane}"]).code == 0
        raise ValueError("change must start with 'reset' or 'open'")

    # ---- files ------------------------------------------------------------------------
    def protected_roots(self) -> list[str]:
        return ["/System", "/Library", "/usr", "/bin", "/sbin", "/private", "/cores", "/dev", "/Volumes"]

    def junk_candidates(self) -> list[tuple[Path, str]]:
        h, lib = Path.home(), Path.home() / "Library"
        dev = lib / "Developer"
        return [
            (lib / "Caches", "user caches (apps rebuild them)"),
            (lib / "Logs", "user log files"),
            (h / ".Trash", "Trash"),
            (dev / "Xcode" / "DerivedData", "Xcode build data"),
            (dev / "Xcode" / "iOS DeviceSupport", "Xcode device symbols (re-downloaded on demand)"),
            (dev / "CoreSimulator" / "Caches", "simulator caches"),
            (h / ".npm" / "_cacache", "npm cache"),
            (h / ".gradle" / "caches", "gradle cache"),
        ]
