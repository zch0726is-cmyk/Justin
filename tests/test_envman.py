import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from envman import config, shell, tools
from envman.providers import Apt, Npm, Pip, Result, Runner, Script, get_provider, ProviderError


class FakeRunner(Runner):
    def __init__(self, queries=None):
        super().__init__(False)
        self.ran, self.queries = [], queries or {}

    def run(self, argv, shell=False):
        self.ran.append(argv)
        return Result(0)

    def query(self, argv, shell=False):
        return self.queries.get(argv if isinstance(argv, str) else tuple(argv), Result(1))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"ENVMAN_HOME": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)
        self.home = Path(self.tmp.name)

    def write(self, rel, text):
        f = self.home / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


class ProfileTests(Base):
    def test_extends_and_override(self):
        self.write("profiles/base.toml", '[env]\nA="1"\nB="2"\n[path]\nprepend=["/x"]\n[tools]\nrg="1"\n')
        self.write("profiles/dev.toml", 'extends="base"\n[env]\nB="3"\n[path]\nprepend=["/y"]\n')
        p = config.load_profile("dev")
        self.assertEqual(p.env, {"A": "1", "B": "3"})
        self.assertEqual(p.path_prepend, ["/x", "/y"])
        self.assertEqual(p.tools, {"rg": "1"})

    def test_cycle(self):
        self.write("profiles/a.toml", 'extends="b"')
        self.write("profiles/b.toml", 'extends="a"')
        with self.assertRaises(config.ConfigError):
            config.load_profile("a")

    def test_missing(self):
        with self.assertRaises(config.ConfigError):
            config.load_profile("nope")


class ShellTests(unittest.TestCase):
    def prof(self, name, env, path=()):
        return config.Profile(name=name, env=env, path_prepend=list(path))

    def apply(self, script, env):
        """Tiny interpreter for the exported/unset lines, to simulate eval."""
        import shlex
        env = dict(env)
        for line in script.splitlines():
            if line.startswith("export "):
                k, _, v = line[7:].partition("=")
                env[k] = shlex.split(v)[0]
            elif line.startswith("unset "):
                env.pop(line[6:], None)
        return env

    def test_switch_restores_and_unsets(self):
        base = {"PATH": "/usr/bin", "FOO": "orig"}
        a = self.prof("a", {"FOO": "a", "BAR": "a"}, ["/opt/a"])
        b = self.prof("b", {"BAR": "b"})
        e1 = self.apply(shell.activate_script(a, base, "bash"), base)
        self.assertEqual((e1["FOO"], e1["PATH"], e1["ENVMAN_ACTIVE"]), ("a", "/opt/a:/usr/bin", "a"))
        e2 = self.apply(shell.activate_script(b, e1, "bash"), e1)
        self.assertEqual((e2["FOO"], e2["BAR"], e2["PATH"]), ("orig", "b", "/usr/bin"))
        e3 = self.apply(shell.activate_script(None, e2, "bash"), e2)
        self.assertEqual(e3, base)

    def test_quoting_and_fish(self):
        s = shell.activate_script(self.prof("a", {"X": "it's $1"}), {}, "bash")
        self.assertIn("export X='it'\"'\"'s $1'", s)
        self.assertIn("set -gx X ", shell.activate_script(self.prof("a", {"X": "1"}), {}, "fish"))

    def test_init_scripts(self):
        for sh in shell.SHELLS:
            self.assertIn("envman", shell.init_script(sh))


class ProviderTests(unittest.TestCase):
    def test_commands(self):
        r = FakeRunner()
        self.assertEqual(Pip(r, {"package": "httpie"}).install_cmd("3.0")[-1], "httpie==3.0")
        self.assertEqual(Npm(r, {"package": "p"}).install_cmd("")[-1], "p@latest")
        self.assertIn("ripgrep=14", Apt(r, {"package": "ripgrep"}).install_cmd("14")[-1])

    def test_versions(self):
        r = FakeRunner({("npm", "view", "p", "version"): Result(0, "2.0.0")})
        self.assertEqual(Npm(r, {"package": "p"}).latest_version(), "2.0.0")

    def test_script(self):
        r = FakeRunner({"echo 1.2": Result(0, "1.2")})
        s = Script(r, {"install": "get {version}", "version": "echo 1.2"})
        s.install("3")
        self.assertEqual(r.ran, ["get 3"])
        self.assertEqual(s.installed_version(), "1.2")
        with self.assertRaises(ProviderError):
            s.remove()

    def test_unknown(self):
        with self.assertRaises(ProviderError):
            get_provider({"provider": "zzz"}, FakeRunner())


class ToolTests(Base):
    def setUp(self):
        super().setUp()
        self.write("tools.toml", '[tools.rg]\nprovider="apt"\npackage="ripgrep"\n')

    def test_install_records_state(self):
        r = FakeRunner({("dpkg-query", "-W", "-f=${Version}", "ripgrep"): Result(1)})
        self.assertTrue(tools.install("rg", "", r))
        self.assertEqual(len(r.ran), 1)
        # after install the package reports a version
        r.queries[("dpkg-query", "-W", "-f=${Version}", "ripgrep")] = Result(0, "14.1")
        tools.update("rg", r)
        self.assertEqual(config.load_state()["installed"]["rg"]["version"], "14.1")

    def test_already_installed_skips(self):
        r = FakeRunner({("dpkg-query", "-W", "-f=${Version}", "ripgrep"): Result(0, "14.1")})
        self.assertTrue(tools.install("rg", "14", r))
        self.assertEqual(r.ran, [])

    def test_undefined_tool(self):
        with self.assertRaises(config.ConfigError):
            tools.install("nope", "", FakeRunner())

    def test_outdated(self):
        r = FakeRunner({("dpkg-query", "-W", "-f=${Version}", "ripgrep"): Result(0, "1"),
                        ("apt-cache", "policy", "ripgrep"): Result(0, "  Candidate: 2")})
        row = tools.status(r, with_latest=True)[0]
        self.assertTrue(row["outdated"])


if __name__ == "__main__":
    unittest.main()
