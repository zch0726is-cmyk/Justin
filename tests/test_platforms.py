import json
import os
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from envman import shell
from envman.config import Profile
from envman.platforms import linux, macos, windows
from envman.providers import Choco, Mas, Result, Runner, Winget


class FakeRunner(Runner):
    def __init__(self, queries=None, dry_run=False):
        super().__init__(dry_run)
        self.ran, self.queries = [], queries or {}

    def run(self, argv, shell=False):
        self.ran.append(argv)
        return Result(0)

    def query(self, argv, shell=False):
        key = argv if isinstance(argv, str) else tuple(argv)
        for k, v in self.queries.items():  # prefix match keeps tests short
            if key[:len(k)] == k:
                return v
        return Result(1)


class FakeRegistry:
    def __init__(self):
        self.keys: dict[tuple[str, str], dict] = {}

    def add(self, root, path, **values):
        self.keys.setdefault((root, path), {}).update(values)
        parts = path.split("\\")
        for i in range(1, len(parts)):  # make parents exist
            self.keys.setdefault((root, "\\".join(parts[:i])), {})

    def subkeys(self, root, path):
        pre = path + "\\"
        return sorted({p[len(pre):].split("\\")[0] for r, p in self.keys if r == root and p.startswith(pre)})

    def values(self, root, path):
        return dict(self.keys.get((root, path), {}))

    def set_value(self, root, path, name, value):
        self.add(root, path, **{name: value})


# ---- Windows ---------------------------------------------------------------------

class WindowsTests(unittest.TestCase):
    def setUp(self):
        self.reg = FakeRegistry()
        self.r = FakeRunner()
        self.w = windows.Windows(self.r, self.reg)

    def test_installed_programs(self):
        u = windows.UNINSTALL
        self.reg.add(*u[0][:1], u[0][1] + "\\{A}", DisplayName="Git", DisplayVersion="2.47", Publisher="Git")
        self.reg.add(*u[1][:1], u[1][1] + "\\{A}", DisplayName="Git", DisplayVersion="2.47")  # duplicate
        self.reg.add(*u[2][:1], u[2][1] + "\\Zoom", DisplayName="Zoom", DisplayVersion="6.1")
        self.reg.add(*u[0][:1], u[0][1] + "\\KB1", DisplayName="Update", SystemComponent=1)
        rows = self.w.list_apps("programs")
        self.assertEqual([(r["name"], r["version"]) for r in rows], [("Git", "2.47"), ("Zoom", "6.1")])

    def test_startup_apps_toggle(self):
        self.reg.add("HKCU", windows.RUN, Spotify="spotify.exe", OneDrive="onedrive.exe")
        self.reg.add("HKCU", windows.APPROVED, Spotify=b"\x03" + b"\0" * 11)
        states = {s["name"]: s["state"] for s in self.w.startup_apps()}
        self.assertEqual(states, {"startup:Spotify": "disabled", "startup:OneDrive": "enabled"})
        self.assertTrue(self.w.set_service("startup:OneDrive", False))
        flag = self.reg.values("HKCU", windows.APPROVED)["OneDrive"]
        self.assertEqual((len(flag), flag[0]), (12, 3))
        self.w.set_service("startup:OneDrive", True)
        self.assertEqual(self.reg.values("HKCU", windows.APPROVED)["OneDrive"][0], 2)
        with self.assertRaises(ValueError):
            self.w.set_service("startup:Nope", False)

    def test_hklm_startup_needs_admin(self):
        self.reg.add("HKLM", windows.RUN, Vendor="v.exe")
        with mock.patch.object(windows.Windows, "is_admin", return_value=False):
            with self.assertRaises(PermissionError):
                self.w.set_service("startup:Vendor", False)

    def test_service_needs_admin_and_uses_sc(self):
        with mock.patch.object(windows.Windows, "is_admin", return_value=False):
            with self.assertRaises(PermissionError):
                self.w.set_service("SysMain", False)
        with mock.patch.object(windows.Windows, "is_admin", return_value=True):
            self.w.set_service("SysMain", False)
        self.assertEqual(self.r.ran[0], ["sc.exe", "config", "SysMain", "start=", "demand"])
        with self.assertRaises(ValueError):
            self.w.set_service("bad;name", False)

    def test_privacy_permissions(self):
        cs = windows.CONSENT
        self.reg.add("HKCU", cs + "\\webcam", Value="Allow")
        self.reg.add("HKCU", cs + "\\webcam\\Microsoft.WindowsCamera_8wekyb3d8bbwe", Value="Allow")
        self.reg.add("HKCU", cs + "\\webcam\\NonPackaged\\C:#Program Files#Zoom#bin#Zoom.exe", Value="Allow")
        self.reg.add("HKCU", cs + "\\microphone\\NonPackaged\\C:#Program Files#Zoom#bin#Zoom.exe", Value="Deny")
        perms = self.w.app_permissions("zoom", "programs")["permissions"]
        self.assertEqual(perms["webcam"][0]["value"], "Allow")
        self.assertEqual(perms["microphone"][0]["value"], "Deny")
        self.assertTrue(self.w.set_app_permission("Zoom.exe", "programs", "deny webcam"))
        key = cs + "\\webcam\\NonPackaged\\C:#Program Files#Zoom#bin#Zoom.exe"
        self.assertEqual(self.reg.values("HKCU", key)["Value"], "Deny")
        with self.assertRaises(ValueError):
            self.w.set_app_permission("zoom", "programs", "grant webcam")
        with self.assertRaises(ValueError):
            self.w.set_app_permission("zoom", "programs", "deny teleport")

    def test_ambiguous_permission_target(self):
        cs = windows.CONSENT + "\\webcam"
        self.reg.add("HKCU", cs + "\\NonPackaged\\C:#a#chat.exe", Value="Allow")
        self.reg.add("HKCU", cs + "\\NonPackaged\\C:#b#chatter.exe", Value="Allow")
        with self.assertRaises(ValueError):
            self.w.set_app_permission("chat", "programs", "deny webcam")

    def test_processes_and_services_json(self):
        self.r.queries[("powershell",)] = Result(0, json.dumps(
            [{"Id": 4, "CPU": 1.234, "WorkingSet64": 104857600, "ProcessName": "chrome"}]))
        self.assertEqual(self.w.top_processes(1)[0], {"pid": "4", "cpu_seconds": 1.2, "mem_mb": 100, "cmd": "chrome"})
        self.r.queries[("powershell",)] = Result(0, json.dumps({"Name": "Spooler", "DisplayName": "Print", "State": "Running"}))
        svc = [s for s in self.w.services() if s["kind"] == "service"]
        self.assertEqual(svc[0]["name"], "Spooler")

    def test_set_mode_and_tasks(self):
        with mock.patch.object(windows.shutil, "which", return_value=None):
            self.w.set_mode(Path("C:/x/token.txt"), "600")
        self.assertEqual(self.r.ran[-1][:3], ["powershell", "-NoProfile", "-NonInteractive"])
        self.assertIn("SetAccessRuleProtection($true, $false)", self.r.ran[-1][-1])
        self.assertIn("Owner-only ACL verification failed", self.r.ran[-1][-1])
        with self.assertRaises(ValueError):
            self.w.set_mode(Path("x"), "755")
        self.assertTrue({"temp-clean", "flush-dns", "component-cleanup", "optimize-drives"} <= set(self.w.tasks()))

    def test_set_mode_prefers_installed_powershell_7(self):
        exe = r"C:\Program Files\PowerShell\7\pwsh.exe"
        with mock.patch.object(windows.shutil, "which", return_value=exe):
            self.assertEqual(self.w.set_mode(Path("C:/x/token.txt"), "600"),
                             "owner-only (verified ACL)")
        self.assertEqual(self.r.ran[-1][:4], [exe, "-NoProfile", "-NonInteractive", "-Command"])
        self.assertIn("Owner-only ACL verification failed", self.r.ran[-1][-1])

    def test_temp_clean_only_old_files(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d, "old.tmp"), Path(d, "new.tmp")
            old.write_text("x")
            new.write_text("x")
            os.utime(old, (1, 1))
            with mock.patch.dict(os.environ, {"TEMP": d}):
                res = self.w._clean_temp()
            self.assertEqual((old.exists(), new.exists(), res["removed_files"]), (False, True, 1))


class WindowsProviderTests(unittest.TestCase):
    def test_winget(self):
        table = "Name   Id        Version  Available\n---\nGit    Git.Git   2.45.1   2.47.0\n"
        r = FakeRunner({("winget", "list"): Result(0, table),
                        ("winget", "show"): Result(0, "Found Git [Git.Git]\nVersion: 2.47.0\n")})
        w = Winget(r, {"package": "Git.Git"})
        self.assertEqual((w.installed_version(), w.latest_version()), ("2.45.1", "2.47.0"))
        self.assertIn("--accept-package-agreements", w.install_cmd(""))

    def test_choco(self):
        r = FakeRunner({("choco", "list"): Result(0, "git|2.45.1\ngit.install|2.45.1")})
        self.assertEqual(Choco(r, {"package": "git"}).installed_version(), "2.45.1")


# ---- macOS -------------------------------------------------------------------------

class MacTests(unittest.TestCase):
    def setUp(self):
        self.r = FakeRunner()
        self.m = macos.MacOS(self.r)

    def test_memory(self):
        self.r.queries[("sysctl",)] = Result(0, str(16 << 30))
        self.r.queries[("vm_stat",)] = Result(0, "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                                                  "Pages free:  1000.\nPages inactive:  500.\nPages speculative:  100.\n")
        self.assertEqual(self.m.memory(), {"total": 16 << 30, "available": 1600 * 16384})

    def test_mas_list_and_provider(self):
        out = "497799835  Xcode        (16.0)\n409183694  Keynote      (14.2)\n"
        self.r.queries[("mas", "list")] = Result(0, out)
        self.assertEqual(self.m.list_apps("mas")[0], {"name": "Xcode", "version": "16.0", "id": "497799835"})
        self.assertEqual(Mas(self.r, {"package": "409183694"}).installed_version(), "14.2")

    def test_tcc(self):
        self.assertTrue(self.m.set_app_permission("us.zoom.xos", "apps", "reset Camera"))
        self.assertEqual(self.r.ran[-1], ["tccutil", "reset", "Camera", "us.zoom.xos"])
        self.m.set_app_permission("us.zoom.xos", "apps", "open Camera")
        self.assertTrue(self.r.ran[-1][1].endswith("Privacy_Camera"))
        with self.assertRaises(ValueError):
            self.m.set_app_permission("us.zoom.xos", "apps", "grant Camera")
        with self.assertRaises(ValueError):
            self.m.set_app_permission("us.zoom.xos", "apps", "reset Camera; rm")

    def test_launchd(self):
        with tempfile.TemporaryDirectory() as d:
            agents = Path(d)
            (agents / "com.vendor.helper.plist").write_bytes(plistlib.dumps({"Label": "com.vendor.helper"}))
            self.r.queries[("launchctl", "print-disabled")] = Result(0, '"com.vendor.helper" => disabled\n')
            with mock.patch.object(macos.MacOS, "_launch_dirs", return_value=[(agents, "user-agent")]), \
                    mock.patch.object(macos.MacOS, "uid", return_value=501):
                svc = [s for s in self.m.services() if s["kind"] == "user-agent"]
                self.assertEqual(svc[0]["state"], "disabled")
                self.m.set_service("com.vendor.helper", False)
                self.assertEqual(self.r.ran[0], ["launchctl", "disable", "gui/501/com.vendor.helper"])
                with self.assertRaises(ValueError):
                    self.m.set_service("com.unknown", False)

    def test_login_items(self):
        self.m.set_service("loginitem:Dropbox", False)
        self.assertIn('delete login item "Dropbox"', self.r.ran[-1][2])
        with self.assertRaises(ValueError):
            self.m.set_service('loginitem:x" & do shell script "rm', False)
        with self.assertRaises(ValueError):
            self.m.set_service("loginitem:Dropbox", True)


# ---- Linux -------------------------------------------------------------------------

class LinuxTests(unittest.TestCase):
    def test_flatpak_and_snap_validation(self):
        r = FakeRunner()
        lx = linux.Linux(r)
        self.assertTrue(lx.set_app_permission("org.app", "flatpak", "--nofilesystem=home"))
        with self.assertRaises(ValueError):
            lx.set_app_permission("org.app", "flatpak", "--filesystem=home; rm")
        with self.assertRaises(ValueError):
            lx.set_app_permission("spotify", "snap", "disconnect other:camera")


# ---- PowerShell integration ---------------------------------------------------------

class PowerShellTests(unittest.TestCase):
    def test_activate_and_restore(self):
        sep = shell.path_sep("powershell")
        env = {"PATH": sep.join(["/a", "/b"]), "FOO": "o'ld"}
        prof = Profile(name="w", env={"FOO": "new", "BAR": "it's"}, path_prepend=["/x"])
        s = shell.activate_script(prof, env, "powershell")
        self.assertIn("$env:BAR = 'it''s'", s)
        self.assertIn("$env:ENVMAN_ORIG_FOO = 'o''ld'", s)
        self.assertIn(f"$env:PATH = '{sep.join(['/x', '/a', '/b'])}'", s)
        active = {**env, "FOO": "new", "BAR": "it's", "PATH": sep.join(["/x", "/a", "/b"]), "ENVMAN_ACTIVE": "w",
                  "ENVMAN_VARS": "FOO:BAR", "ENVMAN_PATH": "/x", "ENVMAN_ORIG_FOO": "o'ld"}
        off = shell.activate_script(None, active, "powershell")
        self.assertIn("$env:FOO = 'o''ld'", off)
        self.assertIn("Remove-Item Env:BAR", off)
        self.assertIn(f"$env:PATH = '{sep.join(['/a', '/b'])}'", off)

    def test_init(self):
        self.assertIn("Invoke-Expression", shell.init_script("powershell"))


if __name__ == "__main__":
    unittest.main()
