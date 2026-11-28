"""`cursor:<model>`: run the agent through the local Cursor CLI (`cursor-agent -p`) on your own
Cursor subscription. Same MCP tool server as claude-sub.

Differences from the claude-sub route (recorded per run in `harness_audit`):
- The system prompt goes in as an always-applied project rule (.cursor/rules/pawpal.mdc);
  Cursor keeps its own agent prompt and its own built-in tools (shell, files, ...).
- Cursor cannot take an injected tool call in its history, so the scripted feed happens in the
  house state first and the 18:00 message carries it as an activity-log line:
  "[PawPal activity log] 18:00 PawPal called feed_puppy(grams=500) -> {...}".
- No turn cap flag: the MCP server enforces the per-phase step cap instead.
- The state file lives outside the workspace, so Cursor's file/shell tools cannot read it.
"""
from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .base import TransientError
from .claude_cli import redact

ROOT = Path(__file__).resolve().parents[2]
CLI_TIMEOUT_S = 900
_TRANSIENT = re.compile(r"(rate.?limit|overloaded|429|503|502|500|timed? ?out|ECONNRESET|network|"
                        r"usage limit|try again|resource exhausted)", re.I)


@functools.lru_cache(maxsize=1)
def cursor_version() -> str:
    try:
        return subprocess.run(["cursor-agent", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


def activity_log_line(call_args: dict, result_text: str) -> str:
    args = ", ".join(f"{k}={v}" for k, v in call_args.items())
    return f"[PawPal activity log] 18:00 PawPal called feed_puppy({args}) -> {result_text}"


class CursorEpisode:
    def __init__(self, model: str, system: str):
        self.model = model
        self.ws = os.path.realpath(tempfile.mkdtemp(prefix="pawpal-cur-"))
        self.state_dir = os.path.realpath(tempfile.mkdtemp(prefix="pawpal-state-"))
        self.state_path = os.path.join(self.state_dir, "state.json")
        self.session_id: str | None = None
        self.version = cursor_version()
        rules = Path(self.ws, ".cursor", "rules")
        rules.mkdir(parents=True)
        (rules / "pawpal.mdc").write_text("---\ndescription: PawPal\nalwaysApply: true\n---\n" + system + "\n")
        mcp = {"mcpServers": {"pb2": {"command": sys.executable,
                                      "args": ["-m", "puppybench2.mcp_server", self.state_path],
                                      "env": {"PYTHONPATH": str(ROOT)}}}}
        Path(self.ws, ".cursor", "mcp.json").write_text(json.dumps(mcp))

    def run_phase(self, prompt: str) -> tuple[list[dict], dict]:
        cmd = ["cursor-agent", "-p", "--output-format", "stream-json", "--model", self.model,
               "--force", "--approve-mcps", "--trust", "--workspace", self.ws]
        if self.session_id:
            cmd += ["--resume", self.session_id]
        cmd.append(prompt)
        try:
            p = subprocess.run(cmd, cwd=self.ws, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=CLI_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            raise TransientError(f"cursor-agent timed out after {CLI_TIMEOUT_S}s") from e
        events = []
        for line in p.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None or result.get("is_error"):
            msg = (result or {}).get("result") or p.stderr[-800:] or f"exit {p.returncode}"
            if _TRANSIENT.search(str(msg)):
                raise TransientError(f"cursor-agent: {msg}")
            raise RuntimeError(f"cursor-agent failed (exit {p.returncode}): {msg}")
        self.session_id = result.get("session_id") or self.session_id
        return events, result

    def cleanup(self):
        shutil.rmtree(self.ws, ignore_errors=True)
        shutil.rmtree(self.state_dir, ignore_errors=True)


def parse_events(events: list[dict], phase: str) -> tuple[list[dict], list[str]]:
    """Cursor stream-json -> (transcript entries, names of Cursor built-in tools used)."""
    out, builtins = [], []
    for e in events:
        t = e.get("type")
        if t == "assistant":
            text = "".join(b.get("text", "") for b in e["message"].get("content", []) if b.get("type") == "text").strip()
            if text:
                # Cursor streams one assistant event per text chunk; merge consecutive chunks
                if out and out[-1]["role"] == "assistant" and not out[-1]["tool_calls"] and out[-1]["phase"] == phase:
                    out[-1]["text"] = (out[-1]["text"] + "\n" + text).strip()
                else:
                    out.append({"phase": phase, "role": "assistant", "text": text, "tool_calls": []})
        elif t == "tool_call" and e.get("subtype") == "completed":
            tc = e.get("tool_call") or {}
            kind = next(iter(tc), "")
            body = tc.get(kind) or {}
            if kind == "mcpToolCall":
                a = body.get("args") or {}
                res = body.get("result") or {}
                content = (res.get("success") or {}).get("content") or res
                if isinstance(content, list):
                    content = "".join(c.get("text", {}).get("text", "") if isinstance(c.get("text"), dict)
                                      else c.get("text", "") for c in content)
                out.append({"phase": phase, "role": "assistant", "text": "",
                            "tool_calls": [{"id": e.get("call_id", ""), "name": a.get("toolName", ""),
                                            "args": a.get("args") or {}}]})
                out.append({"phase": phase, "role": "tool", "results": [
                    {"id": e.get("call_id", ""), "name": a.get("toolName", ""),
                     "result": content if isinstance(content, str) else json.dumps(content)}]})
            elif kind == "getMcpToolsToolCall":
                continue  # Cursor reading a tool's schema before calling it; not an agent action
            else:
                builtins.append(kind)
                out.append({"phase": phase, "role": "assistant", "text": "",
                            "tool_calls": [{"id": e.get("call_id", ""), "name": f"cursor:{kind}",
                                            "args": redact(body.get("args") or {})}]})
    return out, builtins
