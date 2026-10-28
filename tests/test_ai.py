import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from envman import aitools, files, platforms, policy
from envman.ai.agent import Agent
from envman.providers import Runner


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.fake_home = root / "home"
        self.fake_home.mkdir()
        local = self.fake_home / "AppData" / "Local"
        env = {"ENVMAN_HOME": str(root / "envman"), "HOME": str(self.fake_home),
               "USERPROFILE": str(self.fake_home), "LOCALAPPDATA": str(local), "TEMP": str(local / "Temp")}
        patches = [mock.patch.dict(os.environ, env),
                   mock.patch("pathlib.Path.home", return_value=self.fake_home),
                   mock.patch.object(aitools, "H", self.fake_home)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        aitools.KNOWN["claude-code"]["configs"] = [self.fake_home / ".claude" / "settings.json"]
        aitools.KNOWN["codex"]["configs"] = [self.fake_home / ".codex" / "config.toml"]


class PolicyTests(Base):
    def test_defaults_and_overrides(self):
        self.assertEqual(policy.decide("list_dir", "read"), "allow")
        self.assertEqual(policy.decide("trash_files", "write"), "ask")
        self.assertEqual(policy.decide("run_command", "system"), "deny")
        policy.set_rule("write", "allow")
        policy.set_rule("trash_files", "deny")
        self.assertEqual(policy.decide("backup_files", "write"), "allow")
        self.assertEqual(policy.decide("trash_files", "write"), "deny")

    def test_protected(self):
        h = self.fake_home
        sys_root = platforms.current().protected_roots()[0]
        self.assertIsNotNone(policy.protected_reason(os.path.join(sys_root, "hosts")))
        self.assertIsNotNone(policy.protected_reason(os.path.abspath(os.sep)))
        self.assertIsNotNone(policy.protected_reason(h))
        self.assertIsNotNone(policy.protected_reason(h / ".ssh" / "id_rsa"))
        self.assertIsNotNone(policy.protected_reason(os.environ["ENVMAN_HOME"] + "/backups"))
        self.assertIsNone(policy.protected_reason(h / "Downloads" / "x.zip"))
        pol = policy.load_policy()
        pol["protected_paths"].append(str(h / "work"))
        policy.save_policy(pol)
        self.assertIsNotNone(policy.protected_reason(h / "work" / "a"))


class FileTests(Base):
    def test_trash_roundtrip_and_backup(self):
        f = self.fake_home / "doc.txt"
        f.write_text("important")
        b = files.backup([str(f)], "t")
        meta = files.trash([str(f)])[0]
        self.assertFalse(f.exists())
        self.assertEqual(files.restore_trash(meta["id"]), str(f))
        self.assertEqual(f.read_text(), "important")
        out = Path(files.restore_backup(b["id"], str(self.fake_home / "r")))
        self.assertEqual(next(out.rglob("doc.txt")).read_text(), "important")

    def test_refusals(self):
        with self.assertRaises(Exception):
            files.trash([os.path.join(platforms.current().protected_roots()[0], "x")])
        with self.assertRaises(Exception):
            files.read_text(str(self.fake_home / ".env"))
        f = self.fake_home / "x"
        f.write_text("")
        with self.assertRaises(Exception):
            files.chmod(str(f), "777")
        if os.name != "nt":
            self.assertEqual(files.chmod(str(f), "600"), "-rw-------")

    def test_junk_scan(self):
        cand = [p for p, _ in platforms.current().junk_candidates() if self.fake_home in p.parents][0]
        cand.mkdir(parents=True)
        (cand / "blob").write_bytes(b"0" * 2048)
        proj = self.fake_home / "proj" / "__pycache__"
        proj.mkdir(parents=True)
        (proj / "m.pyc").write_bytes(b"0" * 2048)
        found = {r["path"] for r in files.find_junk(min_size=1024, scan_dir=str(self.fake_home / "proj"))}
        self.assertTrue({str(cand), str(proj)} <= found)


class AiToolsTests(Base):
    def test_claude_rules(self):
        aitools.claude_rule("allow", "Bash(git status)")
        aitools.claude_rule("deny", "Bash(git status)")  # moves between lists
        self.assertEqual(aitools.show("claude-code")["deny"], ["Bash(git status)"])
        self.assertEqual(aitools.show("claude-code")["allow"], [])
        with self.assertRaises(Exception):
            aitools.claude_rule("allow", "bad rule; rm")

    def test_codex(self):
        p = self.fake_home / ".codex" / "config.toml"
        p.parent.mkdir()
        p.write_text('model = "x"\n\n[profiles.a]\nsandbox_mode = "danger-full-access"\n')
        aitools.codex_set("sandbox_mode", "read-only")
        self.assertEqual(aitools.show("codex")["sandbox_mode"], "read-only")
        self.assertIn('[profiles.a]\nsandbox_mode = "danger-full-access"', p.read_text())


# ---- agent with a scripted fake client -------------------------------------------

def tool_use(name, inp, id_="t1"):
    return NS(type="tool_use", name=name, input=inp, id=id_)


def text(t):
    return NS(type="text", text=t)


class FakeClient:
    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=lambda o: o.__dict__)))
        content, stop = self.turns.pop(0)
        return NS(content=content, stop_reason=stop)


class AgentTests(Base):
    def agent(self, turns, confirm=lambda *a: True, dry=False):
        c = FakeClient(turns)
        return Agent(runner=Runner(dry), confirm=confirm, client=c, log=lambda s: None), c

    def last_result(self, client):
        return client.requests[-1][-1]["content"][0]

    def test_read_action_runs_without_confirm(self):
        asked = []
        a, c = self.agent([([tool_use("list_trash", {})], "tool_use"), ([text("done")], "end_turn")],
                          confirm=lambda *x: asked.append(x) or False)
        self.assertEqual(a.ask("what's in trash?"), "done")
        self.assertEqual(asked, [])
        self.assertFalse(self.last_result(c)["is_error"])

    def test_denied_and_declined(self):
        a, c = self.agent([([tool_use("run_command", {"argv": ["rm", "-rf", "/"]})], "tool_use"),
                           ([tool_use("trash_files", {"paths": ["/tmp/x"]}, "t2")], "tool_use"),
                           ([text("ok")], "end_turn")], confirm=lambda *x: False)
        a.ask("clean up")
        self.assertIn("DENIED", c.requests[1][-1]["content"][0]["content"])
        self.assertIn("declined", self.last_result(c)["content"])
        self.assertEqual([r["decision"] for r in policy.read_audit()], ["deny", "declined"])

    def test_dry_run_and_validation(self):
        f = self.fake_home / "keep.txt"
        f.write_text("x")
        a, c = self.agent([([tool_use("trash_files", {"paths": [str(f)]})], "tool_use"),
                           ([tool_use("trash_files", {"paths": "nope"}, "t2")], "tool_use"),
                           ([text("ok")], "end_turn")], dry=True)
        a.ask("delete keep.txt")
        self.assertTrue(f.exists())
        self.assertIn("dry-run", c.requests[1][-1]["content"][0]["content"])
        self.assertIn("invalid input", self.last_result(c)["content"])

    def test_truncated_tool_call_not_run(self):
        f = self.fake_home / "keep.txt"
        f.write_text("x")
        a, c = self.agent([([tool_use("trash_files", {"paths": [str(f)]})], "max_tokens"),
                           ([text("ok")], "end_turn")])
        a.ask("delete")
        self.assertTrue(f.exists())
        self.assertTrue(self.last_result(c)["is_error"])

    def test_ai_cannot_grant_full_access(self):
        a, c = self.agent([([tool_use("set_ai_tool_permission",
                                      {"tool": "claude-code", "kind": "mode", "rule": "bypassPermissions"})],
                            "tool_use"), ([text("ok")], "end_turn")])
        a.ask("give claude full access")
        self.assertTrue(self.last_result(c)["is_error"])


if __name__ == "__main__":
    unittest.main()
