"""Security and data-integrity regressions for envman."""
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from envman import aitools, apps, config, files, policy, shell
from envman.ai.actions import _public_profile, _set_ai_perm
from envman.platforms.windows import Windows
from envman.providers import ProviderError, Result, Runner, Script


class Sandbox(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.user_home = self.root / "user"
        self.user_home.mkdir()
        env = {
            "ENVMAN_HOME": str(self.root / "envman"),
            "HOME": str(self.user_home),
            "USERPROFILE": str(self.user_home),
        }
        for patch in (mock.patch.dict(os.environ, env),
                      mock.patch("pathlib.Path.home", return_value=self.user_home)):
            patch.start()
            self.addCleanup(patch.stop)

    def apply(self, source, environ):
        """Interpret POSIX exports and unsets without invoking an external shell."""
        out = dict(environ)
        for line in source.splitlines():
            if line.startswith("export "):
                key, _, value = line[7:].partition("=")
                out[key] = shlex.split(value)[0]
            elif line.startswith("unset "):
                out.pop(line[6:], None)
        return out


class ProfileSafetyTests(Sandbox):
    def test_path_existing_prefix_and_duplicates_are_restored_exactly(self):
        original = {"PATH": "/already:/already:/bin", "LANG": "C"}
        a = config.Profile("a", path_prepend=["/already", "/new"])
        enabled = self.apply(shell.activate_script(a, original, "bash"), original)
        self.assertEqual(enabled["PATH"], "/already:/new:/bin")
        disabled = self.apply(shell.activate_script(None, enabled, "bash"), enabled)
        self.assertEqual(disabled, original)

    def test_switch_profiles_restores_exact_original_path(self):
        original = {"PATH": "/a:/b:/a", "X": "original"}
        a = config.Profile("a", env={"X": "a"}, path_prepend=["/a"])
        b = config.Profile("b", env={"Y": "b"}, path_prepend=["/b"])
        first = self.apply(shell.activate_script(a, original, "bash"), original)
        second = self.apply(shell.activate_script(b, first, "bash"), first)
        self.assertEqual(second["PATH"], "/b:/a:/a")
        done = self.apply(shell.activate_script(None, second, "bash"), second)
        self.assertEqual(done, original)

    def test_unset_original_path_stays_unset(self):
        original = {"X": "1"}
        activated = self.apply(shell.activate_script(
            config.Profile("test", path_prepend=["/new"]), original, "bash"), original)
        self.assertNotIn("PATH", self.apply(shell.activate_script(None, activated, "bash"), activated))

    def test_profile_name_traversal_rejected(self):
        for name in ("../policy", "/tmp/escape", "a/b", "..", "bad name"):
            with self.subTest(name=name), self.assertRaises(config.ConfigError):
                config.load_profile(name)

    def test_profile_rejects_shell_metacharacters_and_reserved_variables(self):
        directory = config.profiles_dir()
        directory.mkdir(parents=True)
        for idx, key in enumerate(("BAD;name", "ENVMAN_ACTIVE", "PATH", "Path", "envman_orig_secret")):
            with self.subTest(key=key):
                (directory / f"p{idx}.toml").write_text(
                    f'[env]\n"{key}"="value"\n', encoding="utf-8")
                with self.assertRaises(config.ConfigError):
                    config.load_profile(f"p{idx}")

    def test_ai_profile_view_redacts_key_values(self):
        directory = config.profiles_dir()
        directory.mkdir(parents=True)
        (directory / "work.toml").write_text(
            '[env]\nANTHROPIC_API_KEY="secret-key"\nCOLOR="blue"\n', encoding="utf-8")
        visible = _public_profile("work")
        self.assertEqual(visible["env"]["ANTHROPIC_API_KEY"], "[REDACTED]")
        self.assertEqual(visible["env"]["COLOR"], "blue")

    def test_ai_cannot_grant_wildcard_permissions(self):
        with self.assertRaises(ValueError):
            _set_ai_perm({"tool": "claude-code", "kind": "allow", "rule": "Bash(*)"})

    def test_state_is_private_and_recovers_from_invalid_json(self):
        config.save_state({"installed": {"x": {"version": "1"}}})
        self.assertEqual(config.load_state()["installed"]["x"]["version"], "1")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(config.state_path().stat().st_mode), 0o600)
        config.state_path().write_text("{broken", encoding="utf-8")
        with self.assertRaises(config.ConfigError):
            config.load_state()


class FileSafetyTests(Sandbox):
    def test_backup_recovery_never_overwrites_existing_destination(self):
        source = self.user_home / "important.txt"
        source.write_text("original", encoding="utf-8")
        meta = files.backup([str(source)], "project")
        target = self.user_home / "restore"
        target.mkdir()
        existing = target / "important.txt"
        existing.write_text("do not replace", encoding="utf-8")
        with self.assertRaises(config.ConfigError):
            files.restore_backup(meta["id"], str(target))
        self.assertEqual(existing.read_text(encoding="utf-8"), "do not replace")
        fresh = self.user_home / "fresh"
        result = Path(files.restore_backup(meta["id"], str(fresh)))
        self.assertEqual(next(result.rglob("important.txt")).read_text(encoding="utf-8"), "original")
        with self.assertRaises(config.ConfigError):
            files.restore_backup(meta["id"], str(fresh))

    def test_private_backup_artifacts_and_sanitized_label(self):
        source = self.user_home / "note"
        source.write_text("secret content")
        meta = files.backup([str(source)], "../../escape")
        self.assertNotIn("/", meta["id"])
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(files.backups_dir().stat().st_mode), 0o700)
            for suffix in ("tar.gz", "json"):
                self.assertEqual(stat.S_IMODE(
                    (files.backups_dir() / (meta["id"] + "." + suffix)).stat().st_mode), 0o600)

    def test_symlink_alias_cannot_read_credentials(self):
        secret = self.user_home / ".ssh" / "id_rsa"
        secret.parent.mkdir()
        secret.write_text("PRIVATE KEY")
        alias = self.user_home / "ordinary.txt"
        try:
            alias.symlink_to(secret)
        except (OSError, NotImplementedError):
            self.skipTest("Creating symlinks is not available")
        with self.assertRaises(config.ConfigError):
            files.read_text(str(alias))

    def test_trash_preflight_prevents_partial_moves(self):
        good = self.user_home / "good"
        good.write_text("keep")
        protected = self.user_home / ".ssh" / "id_rsa"
        protected.parent.mkdir()
        protected.write_text("secret")
        with self.assertRaises(config.ConfigError):
            files.trash([str(good), str(protected)])
        self.assertTrue(good.exists())
        self.assertEqual(files.list_trash(), [])

    def test_trash_rejects_overlapping_paths(self):
        parent = self.user_home / "parent"
        parent.mkdir()
        child = parent / "child"
        child.write_text("keep")
        with self.assertRaises(config.ConfigError):
            files.trash([str(parent), str(child)])
        self.assertTrue(child.exists())

    def test_bad_backup_and_trash_ids_are_rejected(self):
        with self.assertRaises(config.ConfigError):
            files.restore_backup("../etc/passwd")
        with self.assertRaises(config.ConfigError):
            files.restore_trash("../../other")
        with self.assertRaises(config.ConfigError):
            files.empty_trash(-1)

    def test_ai_tool_configs_and_policy_are_private(self):
        cpath = self.user_home / ".claude" / "settings.json"
        codex = self.user_home / ".codex" / "config.toml"
        with mock.patch.dict(aitools.KNOWN["claude-code"], {"configs": [cpath]}):
            aitools.claude_rule("deny", "Bash(rm *)")
        with mock.patch.dict(aitools.KNOWN["codex"], {"configs": [codex]}):
            aitools.codex_set("sandbox_mode", "read-only")
        policy.set_rule("read", "allow")
        for path in (cpath, codex, policy.policy_path()):
            self.assertTrue(path.exists())
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_audit_redacts_sensitive_fields_and_command_args(self):
        policy.audit("run_command", {
            "argv": ["program", "token-value"], "api_key": "secret",
            "nested": {"password": "123"}
        }, "deny")
        rows = policy.read_audit()
        self.assertEqual(rows[-1]["args"]["api_key"], "[REDACTED]")
        self.assertEqual(rows[-1]["args"]["nested"]["password"], "[REDACTED]")
        self.assertEqual(rows[-1]["args"]["argv"], ["program", "[arguments omitted]"])
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(policy.audit_path().stat().st_mode), 0o600)

    def test_config_home_alias_cannot_be_trashed(self):
        actual = self.root / "underlying-config"
        actual.mkdir()
        alias = self.root / "linked-config"
        try:
            alias.symlink_to(actual, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Creating directory symlinks is not available")
        with mock.patch.dict(os.environ, {"ENVMAN_HOME": str(alias)}):
            self.assertIsNotNone(policy.protected_reason(actual / "backups"))


class ProviderSafetyTests(Sandbox):
    def test_script_provider_blocks_shell_metacharacters_in_version(self):
        provider = Script(Runner(dry_run=True), {
            "install": "echo {version}",
            "update": "echo update",
            "remove": "echo remove",
        })
        for version in ("1;touch /tmp/unsafe", "$(echo x)", "1 && echo unsafe", "a\nb"):
            with self.subTest(version=version), self.assertRaises(ProviderError):
                provider.install(version)
        self.assertTrue(provider.install("1.2.3-rc.1"))

    def test_app_remove_rejects_provider_from_other_platform(self):
        from envman import platforms
        platform = platforms.current()
        other = "winget" if platform.name != "windows" else "apt"
        with self.assertRaises(ProviderError):
            apps.remove("nothing", other, Runner(dry_run=True))

    def test_windows_acl_failure_does_not_report_owner_only(self):
        class FailedRunner(Runner):
            def run(self, argv, shell=False):
                return Result(1)
        win = Windows(FailedRunner())
        with self.assertRaises(OSError):
            win.set_mode(Path("C:/temporary-file.txt"), "600")


class ManifestTests(Sandbox):
    def test_release_manifest_hashes_match_assets(self):
        root = Path(__file__).resolve().parents[1]
        assets = ("envman-macos-arm64.tar.gz", "envman-macos-x86_64.tar.gz",
                  "envman-windows-x64.zip")
        dist = self.root / "dist"
        dist.mkdir()
        for name in assets:
            (dist / name).write_bytes(name.encode("ascii"))
        out = self.root / "manifest"
        subprocess.run([
            sys.executable, str(root / "scripts" / "render_manifests.py"),
            "v0.2.0", "example/repository", str(dist), str(out)
        ], check=True, capture_output=True)
        import hashlib
        formula = (out / "envman.rb").read_text()
        scoop = (out / "envman.json").read_text()
        for name in assets:
            digest = hashlib.sha256(name.encode("ascii")).hexdigest()
            self.assertIn(digest, formula + scoop)
        self.assertEqual(json.loads(scoop)["version"], "0.2.0")


if __name__ == "__main__":
    unittest.main()
