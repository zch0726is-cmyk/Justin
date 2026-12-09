"""Windows backend.

- installed programs: the registry Uninstall keys (what "Apps & features" shows)
- startup apps: Run keys, toggled through StartupApproved like Task Manager does
- services: Win32_Service via PowerShell; start mode changed with sc.exe
- app privacy permissions (camera, microphone, location, ...): CapabilityAccessManager ConsentStore
- file permissions: icacls
The registry is reached through `Registry`, so tests can substitute a fake.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from .base import Platform, Task, looks_secret

HKCU, HKLM = "HKCU", "HKLM"
UNINSTALL = [(HKLM, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
             (HKLM, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
             (HKCU, r"Software\Microsoft\Windows\CurrentVersion\Uninstall")]
RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
APPROVED = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"
CONSENT = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore"
_SVC = re.compile(r"^[\w.$ -]+$")
_CAP = re.compile(r"^[A-Za-z]+$")


class Registry:
    """Thin winreg wrapper. Paths are backslash-separated, roots are 'HKCU' / 'HKLM'."""

    def _open(self, root, path, write=False):
        import winreg
        hive = {HKCU: winreg.HKEY_CURRENT_USER, HKLM: winreg.HKEY_LOCAL_MACHINE}[root]
        access = winreg.KEY_READ | (winreg.KEY_SET_VALUE if write else 0)
        return winreg.OpenKey(hive, path, 0, access)

    def subkeys(self, root: str, path: str) -> list[str]:
        import winreg
        try:
            with self._open(root, path) as k:
                return [winreg.EnumKey(k, i) for i in range(winreg.QueryInfoKey(k)[0])]
        except OSError:
            return []

    def values(self, root: str, path: str) -> dict:
        import winreg
        try:
            with self._open(root, path) as k:
                return {n: v for n, v, _ in (winreg.EnumValue(k, i) for i in range(winreg.QueryInfoKey(k)[1]))}
        except OSError:
            return {}

    def set_value(self, root: str, path: str, name: str, value) -> None:
        import winreg
        kind = winreg.REG_BINARY if isinstance(value, bytes) else winreg.REG_SZ
        with winreg.CreateKeyEx({HKCU: winreg.HKEY_CURRENT_USER, HKLM: winreg.HKEY_LOCAL_MACHINE}[root],
                                path, 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, name, 0, kind, value)


def _ps(script: str) -> list[str]:
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def _json_rows(text: str) -> list[dict]:
    try:
        data = json.loads(text) if text.strip() else []
    except ValueError:
        return []
    return data if isinstance(data, list) else [data]


class Windows(Platform):
    name = "windows"
    install_sources = ("winget", "scoop", "choco", "pip", "npm", "cargo")
    home_protected = Platform.home_protected + (
        "NTUSER.DAT", r"AppData\Roaming\Microsoft\Protect", r"AppData\Roaming\Microsoft\Credentials",
        r"AppData\Local\Microsoft\Credentials", r"AppData\Roaming\Microsoft\SystemCertificates")

    def __init__(self, runner, registry: Registry | None = None):
        super().__init__(runner)
        self.reg = registry or Registry()

    def os_name(self) -> str:
        import platform
        rel, ver, _, _ = platform.win32_ver()
        return f"Windows {rel} ({ver})"

    def is_admin(self) -> bool:
        try:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except (AttributeError, OSError):
            return False

    def elevate(self, argv: list[str]) -> list[str]:
        if not self.is_admin():
            raise PermissionError("this needs Administrator rights: rerun from an elevated terminal "
                                  "(right-click Terminal > Run as administrator)")
        return argv

    def memory(self) -> dict:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return {}
        return {"total": st.ullTotalPhys, "available": st.ullAvailPhys}

    def top_processes(self, n: int = 10) -> list[dict]:
        script = (f"Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First {int(n)} "
                  "Id,CPU,WorkingSet64,ProcessName | ConvertTo-Json -Compress")
        return [{"pid": str(p.get("Id")), "cpu_seconds": round(p.get("CPU") or 0, 1),
                 "mem_mb": round((p.get("WorkingSet64") or 0) / 2**20), "cmd": p.get("ProcessName")}
                for p in _json_rows(self.r.query(_ps(script)).out)]

    # ---- startup apps and services ----------------------------------------------------
    def startup_apps(self) -> list[dict]:
        rows = []
        for root in (HKCU, HKLM):
            approved = self.reg.values(root, APPROVED)
            for name, cmd in self.reg.values(root, RUN).items():
                flag = approved.get(name)
                off = isinstance(flag, (bytes, bytearray)) and len(flag) > 0 and flag[0] % 2 == 1
                rows.append({"name": f"startup:{name}", "state": "disabled" if off else "enabled",
                             "kind": f"startup-{root.lower()}", "command": cmd})
        return rows

    def services(self) -> list[dict]:
        script = ("Get-CimInstance Win32_Service -Filter \"StartMode='Auto'\" | "
                  "Select-Object Name,DisplayName,State | ConvertTo-Json -Compress")
        svc = [{"name": s.get("Name"), "state": (s.get("State") or "").lower(), "kind": "service",
                "display": s.get("DisplayName")} for s in _json_rows(self.r.query(_ps(script)).out)]
        return self.startup_apps() + svc

    def set_service(self, name: str, enabled: bool) -> bool:
        if name.startswith("startup:"):
            item = name.split(":", 1)[1]
            for root in (HKCU, HKLM):
                if item in self.reg.values(root, RUN):
                    if root == HKLM:
                        self.elevate([])  # HKLM needs admin; raises with guidance otherwise
                    # Task Manager's format: 4-byte flag (2=on, 3=off) + 8-byte FILETIME
                    ft = int((time.time() + 11644473600) * 10_000_000).to_bytes(8, "little")
                    flag = (2 if enabled else 3).to_bytes(4, "little")
                    if self.r.dry_run:
                        print(f"[dry-run] would set {root}\\{APPROVED}\\{item}", flush=True)
                        return True
                    self.reg.set_value(root, APPROVED, item, flag + (b"\0" * 8 if enabled else ft))
                    return True
            raise ValueError(f"no startup app named {item!r} (see `envman sys services`)")
        if not _SVC.match(name):
            raise ValueError(f"bad service name {name!r}")
        mode = "auto" if enabled else "demand"   # 'demand' = manual: still starts if something needs it
        ok = self.r.run(self.elevate(["sc.exe", "config", name, "start=", mode])).code == 0
        if ok and not enabled:
            self.r.run(["sc.exe", "stop", name])
        return ok

    # ---- maintenance ------------------------------------------------------------------
    def _temp_dir(self) -> Path:
        return Path(os.environ.get("TEMP") or Path.home() / "AppData" / "Local" / "Temp")

    def _clean_temp(self, days: int = 7) -> dict:
        cutoff = time.time() - days * 86400
        removed = freed = 0
        for dirpath, _, names in os.walk(self._temp_dir(), topdown=False):
            for n in names:
                p = Path(dirpath, n)
                try:
                    st = p.stat()
                    if st.st_mtime < cutoff:
                        p.unlink()
                        removed += 1
                        freed += st.st_size
                except OSError:
                    pass  # in use or not ours
            try:
                if dirpath != str(self._temp_dir()):
                    os.rmdir(dirpath)  # only succeeds when empty
            except OSError:
                pass
        return {"removed_files": removed, "freed_mb": round(freed / 2**20)}

    def tasks(self) -> dict[str, Task]:
        t = super().tasks()
        drive = os.environ.get("SystemDrive", "C:")
        t.update({
            "temp-clean": Task("delete files older than 7 days from %TEMP%", func=self._clean_temp),
            "flush-dns": Task("flush the DNS resolver cache", [["ipconfig", "/flushdns"]]),
            "component-cleanup": Task("remove superseded Windows Update components (DISM)",
                                      [["Dism.exe", "/Online", "/Cleanup-Image", "/StartComponentCleanup"]],
                                      admin=True),
            "optimize-drives": Task(f"TRIM (SSD) or defragment (HDD) {drive}", [["defrag.exe", drive, "/O"]],
                                    admin=True),
            "disable-hibernation": Task("turn off hibernation and delete hiberfil.sys (also disables Fast Startup)",
                                        [["powercfg.exe", "/hibernate", "off"]], admin=True),
            "scoop-cleanup": Task("remove old Scoop app versions and download cache",
                                  [["scoop", "cleanup", "--all"], ["scoop", "cache", "rm", "*"]], needs="scoop"),
            "winget-upgrade": Task("upgrade all apps winget can update",
                                   [["winget", "upgrade", "--all", "--accept-source-agreements",
                                     "--accept-package-agreements"]], needs="winget"),
        })
        return t

    def analyze(self) -> list[dict]:
        findings = []
        tmp = self._temp_dir()
        size = 0
        for dirpath, _, names in os.walk(tmp, onerror=lambda e: None):
            for n in names:
                try:
                    size += os.lstat(os.path.join(dirpath, n)).st_size
                except OSError:
                    pass
        if size > 1 << 30:
            findings.append({"issue": f"%TEMP% holds {size / 2**30:.1f}G", "suggest": "clean old temp files",
                             "task": "temp-clean"})
        hib = Path(os.environ.get("SystemDrive", "C:") + "\\hiberfil.sys")
        try:
            if hib.exists() and hib.stat().st_size > 4 << 30:
                findings.append({"issue": f"hiberfil.sys uses {hib.stat().st_size / 2**30:.1f}G",
                                 "suggest": "disable hibernation if you never hibernate",
                                 "task": "disable-hibernation"})
        except OSError:
            pass
        on = [s for s in self.startup_apps() if s["state"] == "enabled"]
        if len(on) > 8:
            findings.append({"issue": f"{len(on)} apps start at sign-in",
                             "suggest": "disable unneeded ones: envman sys service startup:<name> off", "task": None})
        return findings

    # ---- software ---------------------------------------------------------------------
    def app_sources(self) -> list[str]:
        return ["programs"] + [s for s in ("scoop", "choco") if shutil.which(s)]

    def list_apps(self, source: str) -> list[dict]:
        if source in ("programs", "windows"):
            rows, seen = [], set()
            for root, path in UNINSTALL:
                for sub in self.reg.subkeys(root, path):
                    v = self.reg.values(root, path + "\\" + sub)
                    name = v.get("DisplayName")
                    if not name or v.get("SystemComponent") == 1 or v.get("ParentKeyName"):
                        continue
                    key = (name, v.get("DisplayVersion", ""))
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({"name": name, "version": v.get("DisplayVersion", ""),
                                 "publisher": v.get("Publisher", ""), "id": sub,
                                 "uninstall": v.get("QuietUninstallString") or v.get("UninstallString", "")})
            return sorted(rows, key=lambda r: r["name"].lower())
        if source == "scoop":
            rows = []
            for line in self.r.query(["scoop", "list"]).out.splitlines():
                p = line.split()
                if len(p) >= 2 and not set(p[0]) <= {"-"} and p[0] not in ("Name", "Installed"):
                    rows.append({"name": p[0], "version": p[1]})
            return rows
        if source == "choco":
            return [dict(zip(("name", "version"), l.split("|", 1)))
                    for l in self.r.query(["choco", "list", "-r"]).out.splitlines() if "|" in l]
        return super().list_apps(source)

    def _consent_keys(self, name: str, cap: str | None = None) -> list[tuple[str, str, str]]:
        """(capability, registry path, display name) of app entries matching `name`."""
        out = []
        caps = [cap] if cap else self.reg.subkeys(HKCU, CONSENT)
        for c in caps:
            base = f"{CONSENT}\\{c}"
            for sub in self.reg.subkeys(HKCU, base):
                if sub == "NonPackaged":
                    for exe in self.reg.subkeys(HKCU, base + "\\NonPackaged"):
                        disp = exe.replace("#", "\\")
                        if name.lower() in disp.lower():
                            out.append((c, f"{base}\\NonPackaged\\{exe}", disp))
                elif name.lower() in sub.lower():
                    out.append((c, f"{base}\\{sub}", sub))
        return out

    def app_permissions(self, name: str, source: str) -> dict:
        if source not in ("programs", "windows"):
            return super().app_permissions(name, source)
        perms: dict[str, list] = {}
        for cap, path, disp in self._consent_keys(name):
            perms.setdefault(cap, []).append({"app": disp, "value": self.reg.values(HKCU, path).get("Value", "")})
        system = {c: self.reg.values(HKCU, f"{CONSENT}\\{c}").get("Value", "")
                  for c in self.reg.subkeys(HKCU, CONSENT)}
        return {"source": "windows", "permissions": perms,
                "global_switches": {c: v for c, v in system.items() if v}}

    def set_app_permission(self, name: str, source: str, change: str) -> bool:
        """change = 'allow <capability>' or 'deny <capability>', e.g. 'deny webcam'."""
        if source not in ("programs", "windows"):
            return super().set_app_permission(name, source, change)
        verb, _, cap = change.partition(" ")
        if verb not in ("allow", "deny") or not _CAP.match(cap):
            raise ValueError("change must be 'allow <capability>' or 'deny <capability>', e.g. 'deny webcam'")
        caps = {c.lower(): c for c in self.reg.subkeys(HKCU, CONSENT)}
        if cap.lower() not in caps:
            raise ValueError(f"unknown capability {cap!r}; known: {', '.join(sorted(caps.values()))}")
        hits = self._consent_keys(name, caps[cap.lower()])
        exact = [h for h in hits if h[2].lower() == name.lower() or Path(h[2]).name.lower() == name.lower()]
        hits = exact or hits
        if len(hits) != 1:
            names = ", ".join(h[2] for h in hits) or "none"
            raise ValueError(f"{len(hits)} apps match {name!r} for {cap}: {names}. Use a more specific name.")
        if self.r.dry_run:
            print(f"[dry-run] would set {hits[0][2]} {cap} = {verb.title()}", flush=True)
            return True
        self.reg.set_value(HKCU, hits[0][1], "Value", verb.title())
        return True

    # ---- files ------------------------------------------------------------------------
    def protected_roots(self) -> list[str]:
        e = os.environ
        drive = e.get("SystemDrive", "C:")
        return [e.get("SystemRoot", drive + "\\Windows"), e.get("ProgramFiles", drive + "\\Program Files"),
                e.get("ProgramFiles(x86)", drive + "\\Program Files (x86)"), e.get("ProgramData", drive + "\\ProgramData"),
                drive + "\\Recovery", drive + "\\System Volume Information", drive + "\\$Recycle.Bin",
                drive + "\\pagefile.sys", drive + "\\hiberfil.sys", drive + "\\swapfile.sys"]

    def junk_candidates(self) -> list[tuple[Path, str]]:
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return [
            (self._temp_dir(), "temporary files"),
            (local / "Microsoft" / "Windows" / "INetCache", "internet cache"),
            (local / "CrashDumps", "application crash dumps"),
            (local / "D3DSCache", "DirectX shader cache"),
            (local / "npm-cache", "npm cache"),
            (local / "pip" / "Cache", "pip cache"),
            (local / "Google" / "Chrome" / "User Data" / "Default" / "Cache", "Chrome cache"),
            (local / "Microsoft" / "Edge" / "User Data" / "Default" / "Cache", "Edge cache"),
        ]

    def set_mode(self, path: Path, mode: str) -> str:
        """Windows has no Unix modes; 600/700/400/'owner' mean 'only my account can access it'."""
        if mode not in ("600", "700", "400", "owner"):
            raise ValueError("on Windows only owner-only access is supported (mode 600, 700, 400 or 'owner')")
        # Granting USER:F with icacls does not remove other explicit ACEs.
        # Construct and verify a new protected DACL instead of claiming that
        # /grant:r made the file private.
        literal = "'" + str(path).replace("'", "''") + "'"
        script = (
            "$ErrorActionPreference = 'Stop'; "
            f"$p = {literal}; "
            "$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User; "
            "$acl = Get-Acl -LiteralPath $p -ErrorAction Stop; "
            "$acl.SetAccessRuleProtection($true, $false); "
            "foreach ($entry in @($acl.Access)) { $acl.PurgeAccessRules($entry.IdentityReference) }; "
            "$flags = if (Test-Path -LiteralPath $p -PathType Container) { "
            "[System.Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit' "
            "} else { [System.Security.AccessControl.InheritanceFlags]::None }; "
            "$rule = [System.Security.AccessControl.FileSystemAccessRule]::new("
            "$sid, [System.Security.AccessControl.FileSystemRights]::FullControl, "
            "$flags, [System.Security.AccessControl.PropagationFlags]::None, "
            "[System.Security.AccessControl.AccessControlType]::Allow); "
            "$acl.AddAccessRule($rule); "
            "Set-Acl -LiteralPath $p -AclObject $acl -ErrorAction Stop; "
            "$actual = Get-Acl -LiteralPath $p -ErrorAction Stop; "
            "$aces = @($actual.Access); "
            "if ($aces.Count -ne 1 -or "
            "$aces[0].IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value "
            "-ne $sid.Value -or "
            "$aces[0].AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow) "
            "{ throw 'Owner-only ACL verification failed' }"
        )
        # Prefer PowerShell 7 when installed: the parent may carry its module
        # paths, which Windows PowerShell cannot always load. Keep the inbox
        # Windows PowerShell fallback for systems without PowerShell 7.
        cmd = _ps(script)
        if pwsh := shutil.which("pwsh"):
            cmd[0] = pwsh
        r = self.r.run(cmd)
        if r.code != 0:
            raise OSError(f"owner-only ACL change or verification failed for {path}")
        return "owner-only (verified ACL)"

    def loose_permissions(self, root: Path, limit: int = 50) -> list[dict]:
        """Secret-looking files that groups like Everyone/Users can read."""
        out, checked = [], 0
        for dirpath, dirs, names in os.walk(root, onerror=lambda e: None):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "AppData")]
            for n in names:
                p = Path(dirpath, n)
                if not looks_secret(p):
                    continue
                checked += 1
                acl = self.r.query(["icacls", str(p)]).out
                broad = re.findall(r"(Everyone|BUILTIN\\Users|NT AUTHORITY\\Authenticated Users):\S+", acl)
                if broad:
                    out.append({"path": str(p), "issue": "secret readable by " + ", ".join(sorted(set(broad))),
                                "fix": f"envman file chmod \"{p}\" 600"})
                if len(out) >= limit or checked >= 300:
                    return out
        return out
