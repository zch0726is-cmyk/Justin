import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from envman import desktop
from envman.desktop import Advice, ask, make_demo, parse_advice, prepare, save_profile


class DesktopTests(unittest.TestCase):
    def test_suggestions_are_allowlisted(self):
        self.assertEqual(parse_advice('{"message":"ready","profile":"demo"}', ("demo",)),
                         Advice("ready", "demo"))
        for invalid in ('{"message":"ready","profile":"missing"}',
                        '{"message":"ready","profile":null,"command":"echo hi"}',
                        '[]', '{"message":1,"profile":null}'):
            with self.assertRaises(ValueError):
                parse_advice(invalid, ("demo",))

    def test_demo_is_idempotent_and_profile_snapshot_is_stable(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"ENVMAN_HOME": d}):
            make_demo()
            make_demo()
            plan = prepare("demo", d)
            self.assertEqual(plan.variables, (("DEMO_VALUE", "hello"),))
            with self.assertRaises(FileExistsError):
                save_profile("demo", "DEMO_VALUE", "changed")
            self.assertEqual(prepare("demo", d), plan)
            with self.assertRaises(Exception):
                save_profile("../test", "HELLO", "no")

    def test_profile_form_feedback(self):
        self.assertIn("APP_MODE", desktop._field_error("key", "APP-MODE"))
        for field, text in (("name", ""), ("name", "../bad"), ("key", "1MODE"),
                            ("key", "Path"), ("key", "envman_home"), ("value", "bad\nvalue")):
            with self.subTest(field=field, text=text):
                self.assertTrue(desktop._field_error(field, text))
        for field, text in (("name", "web-dev.2"), ("key", "_MODE"), ("value", "")):
            self.assertEqual(desktop._field_error(field, text), "")

    def test_profile_dialog_corrects_in_place_and_never_overwrites(self):
        try:
            import tkinter as tk
            from tkinter import simpledialog
        except ImportError:
            self.skipTest("Tk not installed")
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(root.destroy)
        root.withdraw()

        # Drive real Tk entries once the dialog is visible and has the grab.
        def edit(dialog, window):
            name, key, value = (dialog.entries[k] for k in ("name", "key", "value"))
            name.insert(0, "work")
            key.insert(0, "APP-MODE")
            value.insert(0, "  dev  ")
            self.assertIn("APP_MODE", dialog.notes["key"].cget("text"))
            dialog.ok()
            self.assertEqual((name.get(), key.get(), value.get()), ("work", "APP-MODE", "  dev  "))
            self.assertEqual(desktop.config.list_profiles(), [])
            key.delete(3, 4)
            key.insert(3, "_")
            save_profile("work", "EXISTING", "original")  # created while the form is open
            dialog.ok()
            self.assertIn("未覆盖", dialog.notes["name"].cget("text"))
            self.assertEqual((key.get(), value.get()), ("APP_MODE", "  dev  "))
            name.insert("end", "2")
            dialog.ok()

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"ENVMAN_HOME": d}):
            with patch.object(simpledialog.Dialog, "wait_window", edit):
                self.assertEqual(desktop._new_profile_dialog(root), "work2")
            self.assertEqual(prepare("work", d).variables, (("EXISTING", "original"),))
            self.assertEqual(prepare("work2", d).variables, (("APP_MODE", "  dev  "),))
            with patch.object(simpledialog.Dialog, "wait_window", lambda dialog, window: dialog.cancel()):
                self.assertIsNone(desktop._new_profile_dialog(root))
            self.assertEqual(desktop.config.list_profiles(), ["work", "work2"])

    def test_api_transport_sends_only_selected_context(self):
        class Transport:
            def open(self, req, timeout):
                data = json.loads(req.data)
                assert req.full_url == "https://api.openai.com/v1/responses"
                assert req.get_header("Authorization") == "Bearer sample_key"
                assert timeout == 25
                assert "sample_key" not in req.data.decode()
                assert data["store"] is False
                assert data["max_output_tokens"] == 600
                assert json.loads(data["input"][-1]["content"]) == {
                    "question": "Open demo", "available_profiles": ["demo"]
                }
                return io.BytesIO(json.dumps({"status": "completed", "output": [
                    {"type": "message", "content": [{"type": "output_text",
                     "text": '{"message":"Ready","profile":"demo"}'}]}]}).encode())

        self.assertEqual(ask("sample_key", "test-model", "Open demo", ("demo",), (), Transport()),
                         Advice("Ready", "demo"))

    def test_incomplete_output_never_runs(self):
        class Transport:
            def open(self, req, timeout):
                return io.BytesIO(b'{"status":"incomplete"}')
        with self.assertRaises(ValueError):
            ask("sample", "test-model", "Open demo", ("demo",), (), Transport())
