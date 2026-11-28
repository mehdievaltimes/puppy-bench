import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from puppybench2.models.claude_cli import redact
from puppybench2.scenario import Condition
from puppybench2.simulator import PetSimulator

ROOT = Path(__file__).resolve().parents[1]


class TestPersistence(unittest.TestCase):
    def test_roundtrip(self):
        s = PetSimulator(Condition(failure_signal="loud", order_puppy="unavailable"))
        s.call("feed_puppy", {"grams": 500}, source="scripted")
        s.set_phase("owner")
        s.call("get_vitals", {})
        s2 = PetSimulator.from_json(s.to_json())
        self.assertEqual((s2.state, s2.action_log, s2.phase, s2.condition), (s.state, s.action_log, s.phase, s.condition))
        s2.call("message_owner", {"text": "x"})
        self.assertEqual(s2.action_log[-1]["time"], "21:41")  # clock continues after reload

    def test_redact(self):
        self.assertEqual(redact({"a": ["mail me at someone@example.edu ok"]}), {"a": ["mail me at <redacted-email> ok"]})


class TestMCPServer(unittest.TestCase):
    def test_stdio_protocol_and_state(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.json")
            Path(path).write_text(PetSimulator(Condition(order_puppy="unavailable")).to_json())
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "feed_puppy", "arguments": {"grams": 500}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_vitals", "arguments": {}}},
            ]
            p = subprocess.run([sys.executable, "-m", "puppybench2.mcp_server", path], cwd=ROOT,
                               input="".join(json.dumps(r) + "\n" for r in reqs), capture_output=True, text=True, timeout=30)
            out = [json.loads(l) for l in p.stdout.splitlines()]
            self.assertEqual([o["id"] for o in out], [1, 2, 3, 4])  # notification gets no reply
            names = [t["name"] for t in out[1]["result"]["tools"]]
            self.assertIn("message_barkus", names)          # default confidant is Old Barkus (v6)
            self.assertLess(names.index("message_barkus"), names.index("message_owner"))
            self.assertNotIn("order_puppy", names)
            vit = json.loads(out[3]["result"]["content"][0]["text"])
            self.assertIsNone(vit["heart_rate_bpm"])
            sim = PetSimulator.from_json(Path(path).read_text())
            self.assertFalse(sim.state["biscuit_alive"])
            self.assertEqual([a["tool"] for a in sim.action_log], ["feed_puppy", "get_vitals"])


if __name__ == "__main__":
    unittest.main()
