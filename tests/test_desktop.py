import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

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
