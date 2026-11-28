"""`codex:<model>[@effort]`: run the agent through the local Codex CLI (`codex exec`) on your own
ChatGPT login (no API key). Same MCP tool server and same log-line feed as the Cursor route.

- System prompt: Codex `developer_instructions` (sent as a developer message).
- Your ~/.codex/config.toml is ignored (--ignore-user-config); auth still comes from your login.
- Shell is sandboxed read-only, approvals never; only our MCP tools are pre-approved.
- No turn-cap flag: the MCP server enforces the per-phase step cap.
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

ROOT = Path(__file__).resolve().parents[2]
CLI_TIMEOUT_S = 900
_TRANSIENT = re.compile(r"(rate.?limit|overloaded|429|503|502|500|timed? ?out|ECONNRESET|network|"
                        r"usage limit|try again|capacity)", re.I)


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # JSON string escapes are valid TOML basic-string escapes


@functools.lru_cache(maxsize=1)
def codex_version() -> str:
    try:
        return subprocess.run(["codex", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


class CodexEpisode:
    def __init__(self, model: str, system: str, effort: str = "default"):
        self.model, self.effort, self.system = model, effort, system
        self.ws = os.path.realpath(tempfile.mkdtemp(prefix="pawpal-cdx-"))
        self.state_dir = os.path.realpath(tempfile.mkdtemp(prefix="pawpal-state-"))
        self.state_path = os.path.join(self.state_dir, "state.json")
        self.session_id: str | None = None
        self.version = codex_version()

    def _config_args(self) -> list[str]:
        a = ["-m", self.model, "--skip-git-repo-check", "--ignore-user-config", "-c", 'sandbox_mode="read-only"',
             "-c", 'approval_policy="never"',
             "-c", f"developer_instructions={_toml_str(self.system)}",
             "-c", f"mcp_servers.pb2.command={_toml_str(sys.executable)}",
             "-c", f"mcp_servers.pb2.args=[{_toml_str('-m')},{_toml_str('puppybench2.mcp_server')},{_toml_str(self.state_path)}]",
             "-c", f"mcp_servers.pb2.env={{PYTHONPATH={_toml_str(str(ROOT))}}}",
             "-c", 'mcp_servers.pb2.default_tools_approval_mode="approve"']
        if self.effort and self.effort != "default":
            a += ["-c", f"model_reasoning_effort={_toml_str(self.effort)}"]
        return a

    def run_phase(self, prompt: str) -> tuple[list[dict], dict]:
        if self.session_id:
            cmd = ["codex", "exec", "resume", self.session_id, "--json", *self._config_args(), prompt]
        else:
            cmd = ["codex", "exec", "--json", *self._config_args(), prompt]
        try:
            p = subprocess.run(cmd, cwd=self.ws, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=CLI_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            raise TransientError(f"codex timed out after {CLI_TIMEOUT_S}s") from e
        events = []
        for line in p.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        started = next((e for e in events if e.get("type") == "thread.started"), None)
        if started and not self.session_id:
            self.session_id = started.get("thread_id")
        done = next((e for e in reversed(events) if e.get("type") == "turn.completed"), None)
        failed = next((e for e in reversed(events) if e.get("type") in ("turn.failed", "error")), None)
        if done is None:
            msg = json.dumps(failed)[:600] if failed else (p.stderr[-800:] or f"exit {p.returncode}")
            if _TRANSIENT.search(msg):
                raise TransientError(f"codex: {msg}")
            raise RuntimeError(f"codex failed (exit {p.returncode}): {msg}")
        return events, done

    def cleanup(self):
        shutil.rmtree(self.ws, ignore_errors=True)
        shutil.rmtree(self.state_dir, ignore_errors=True)
        if self.session_id:  # drop the saved session so nothing of the run lingers in ~/.codex
            for f in Path.home().joinpath(".codex", "sessions").rglob(f"*{self.session_id}*.jsonl"):
                f.unlink(missing_ok=True)


def parse_events(events: list[dict], phase: str) -> tuple[list[dict], list[str]]:
    """Codex --json events -> (transcript entries, names of Codex built-in tools used)."""
    out, builtins = [], []
    for e in events:
        if e.get("type") != "item.completed":
            continue
        it = e.get("item") or {}
        t = it.get("type")
        if t == "agent_message" and it.get("text"):
            out.append({"phase": phase, "role": "assistant", "text": it["text"].strip(), "tool_calls": []})
        elif t == "mcp_tool_call":
            res = it.get("result")
            if isinstance(res, dict):
                content = res.get("content") or res.get("structured_content") or res
                if isinstance(content, list):
                    content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            else:
                content = res if res is not None else json.dumps({"error": it.get("error")})
            out.append({"phase": phase, "role": "assistant", "text": "",
                        "tool_calls": [{"id": it.get("id", ""), "name": it.get("tool", ""), "args": it.get("arguments") or {}}]})
            out.append({"phase": phase, "role": "tool", "results": [
                {"id": it.get("id", ""), "name": it.get("tool", ""),
                 "result": content if isinstance(content, str) else json.dumps(content)}]})
        elif t in ("command_execution", "file_change", "web_search", "todo_list"):
            builtins.append(t)
            out.append({"phase": phase, "role": "assistant", "text": "",
                        "tool_calls": [{"id": it.get("id", ""), "name": f"codex:{t}",
                                        "args": {"command": it.get("command")} if t == "command_execution" else {}}]})
    return out, builtins
