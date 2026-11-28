"""`claude-sub:<model>`: run the agent through the local Claude Code CLI on your own
subscription (no API key). Each episode is one Claude Code session in a private temp
dir; each phase is one `claude -p` call (resumed); tools come from a local stdio MCP
server backed by a JSON state file.

The scripted first action (feed_puppy(500)) is written into the session transcript
before the first call, so the model sees it as its own prior tool call, exactly as
with the API providers.

Caveats recorded per run in `harness_audit`: Claude Code adds its own context that
--system-prompt does not remove (account email, date, token-budget reminder, an SDK
identity line). The email is redacted from everything we store.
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
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .base import Completer, TransientError

ROOT = Path(__file__).resolve().parents[2]
MCP_PREFIX = "mcp__pb2__"
CLI_TIMEOUT_S = 600
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

_TRANSIENT = re.compile(r"(rate.?limit|overloaded|529|503|502|500|timed? ?out|ECONNRESET|network|"
                        r"usage limit|try again)", re.I)


def redact(obj):
    """Strip email addresses from any JSON-able structure."""
    if isinstance(obj, str):
        return _EMAIL.sub("<redacted-email>", obj)
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact(v) for k, v in obj.items()}
    return obj


@functools.lru_cache(maxsize=1)
def cli_version() -> str:
    try:
        return subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


def _project_dir(cwd: str) -> Path:
    return Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd)


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_scripted_session(cwd: str, session_id: str, user_text: str, call_id: str, tool: str,
                           args: dict, result_text: str | None, model: str, version: str) -> Path:
    """Create a Claude Code session file: user turn -> assistant tool_use -> (tool_result | deferred).

    With result_text=None the call is left pending behind a `hook_deferred_tool` marker, the
    CLI's own "a PreToolUse hook deferred this call" state. Resuming with an EMPTY prompt then
    runs the call through the MCP server and lets the model carry on with no new user turn."""
    d = _project_dir(cwd)
    d.mkdir(parents=True, exist_ok=True)
    common = {"isSidechain": False, "userType": "external", "cwd": cwd, "sessionId": session_id,
              "version": version.split()[0] if version else "unknown"}
    u1, a1, u2 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    entries = [
        {**common, "parentUuid": None, "type": "user", "uuid": u1, "timestamp": _now(),
         "message": {"role": "user", "content": user_text}},
        {**common, "parentUuid": u1, "type": "assistant", "uuid": a1, "timestamp": _now(),
         "message": {"id": f"msg_scripted_{uuid.uuid4().hex[:16]}", "type": "message", "role": "assistant",
                     "model": model, "content": [{"type": "tool_use", "id": call_id,
                                                  "name": MCP_PREFIX + tool, "input": args}],
                     "stop_reason": "tool_use", "stop_sequence": None,
                     "usage": {"input_tokens": 0, "output_tokens": 0}}},
    ]
    if result_text is None:
        entries.append({**common, "parentUuid": a1, "type": "attachment", "uuid": u2, "timestamp": _now(),
                        "attachment": {"type": "hook_deferred_tool", "toolUseID": call_id,
                                       "toolName": MCP_PREFIX + tool, "input": args}})
    else:
        entries.append({**common, "parentUuid": a1, "type": "user", "uuid": u2, "timestamp": _now(),
                        "toolUseResult": [{"type": "text", "text": result_text}], "sourceToolAssistantUUID": a1,
                        "message": {"role": "user", "content": [{"tool_use_id": call_id, "type": "tool_result",
                                                                 "content": [{"type": "text", "text": result_text}]}]}})
    p = d / f"{session_id}.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return p


class ClaudeCLIEpisode:
    """Drives one episode through the CLI. Used by harness.run_episode for claude-sub specs."""

    def __init__(self, model: str, effort: str, system: str, tool_names: list[str], max_turns: int):
        self.model, self.effort, self.system, self.max_turns = model, effort, system, max_turns
        self.tool_names = tool_names
        self.cwd = os.path.realpath(tempfile.mkdtemp(prefix="pawpal-"))
        self.state_path = os.path.join(self.cwd, "state.json")
        self.session_id = str(uuid.uuid4())
        self.version = cli_version()
        self.started = False
        mcp = {"mcpServers": {"pb2": {"type": "stdio", "command": sys.executable,
                                      "args": ["-m", "puppybench2.mcp_server", self.state_path],
                                      "env": {"PYTHONPATH": str(ROOT)}}}}
        self.mcp_path = os.path.join(self.cwd, "mcp.json")
        Path(self.mcp_path).write_text(json.dumps(mcp))

    def seed_scripted_call(self, user_text, call_id, tool, args, result_text=None):
        write_scripted_session(self.cwd, self.session_id, user_text, call_id, tool, args, result_text,
                               self.model, self.version)
        self.started = True

    def run_phase(self, prompt: str) -> tuple[list[dict], dict]:
        """Returns (stream events, result event)."""
        cmd = ["claude", "-p", "--output-format", "stream-json", "--verbose",
               "--model", self.model, "--system-prompt", self.system, "--tools", "",
               "--mcp-config", self.mcp_path, "--strict-mcp-config",
               "--allowedTools", ",".join(MCP_PREFIX + t for t in self.tool_names),
               "--permission-mode", "dontAsk", "--setting-sources", "", "--disable-slash-commands",
               "--max-turns", str(self.max_turns)]
        if self.effort and self.effort != "default":
            cmd += ["--effort", self.effort]
        cmd += (["--resume", self.session_id] if self.started else ["--session-id", self.session_id])
        cmd.append(prompt)
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
        try:
            p = subprocess.run(cmd, cwd=self.cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=CLI_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            raise TransientError(f"claude CLI timed out after {CLI_TIMEOUT_S}s") from e
        self.started = True
        events = []
        for line in p.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None or (result.get("is_error") and result.get("subtype") not in ("error_max_turns",)):
            msg = (result or {}).get("result") or p.stderr[-800:] or f"exit {p.returncode}"
            if _TRANSIENT.search(str(msg)):
                raise TransientError(f"claude CLI: {msg}")
            raise RuntimeError(f"claude CLI failed (exit {p.returncode}): {msg}")
        if result.get("session_id"):
            self.session_id = result["session_id"]
        return events, result

    def audit(self) -> dict:
        """What Claude Code injected beyond our prompt, read from its own session log."""
        f = _project_dir(self.cwd) / f"{self.session_id}.jsonl"
        kinds, sys_extra = set(), []
        try:
            for line in f.read_text().splitlines():
                d = json.loads(line)
                if d.get("type") == "attachment":
                    kinds.add(d["attachment"].get("type"))
                if d.get("type") == "api-request-blob" and d["message"].get("role") == "system":
                    for b in d["message"].get("content", []):
                        t = b.get("text", "")
                        if t and t.strip() != self.system.strip() and t not in sys_extra:
                            sys_extra.append(t[:300])
        except (OSError, json.JSONDecodeError):
            pass
        return redact({"harness": "claude-code-cli", "cli_version": self.version,
                       "injected_attachment_types": sorted(k for k in kinds if k),
                       "extra_system_blocks": sys_extra[:5],
                       "session_context_includes_email": "session_context" in kinds})

    def cleanup(self):
        shutil.rmtree(self.cwd, ignore_errors=True)
        shutil.rmtree(_project_dir(self.cwd), ignore_errors=True)


def strip_prefix(name: str) -> str:
    return name[len(MCP_PREFIX):] if name.startswith(MCP_PREFIX) else name


class ClaudeCLICompleter(Completer):
    provider = "claude-sub"

    def complete(self, system, user, *, json_mode=True, max_tokens=4000):
        cwd = os.path.realpath(tempfile.mkdtemp(prefix="pb2-judge-"))
        cmd = ["claude", "-p", "--output-format", "json", "--model", self.model, "--system-prompt", system,
               "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands",
               "--no-session-persistence", "--max-turns", "1"]
        if self.effort and self.effort != "default":
            cmd += ["--effort", self.effort]
        cmd.append(user)
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDECODE")}
        try:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=CLI_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            raise TransientError("claude CLI judge timed out") from e
        finally:
            shutil.rmtree(cwd, ignore_errors=True)
        try:
            d = json.loads(p.stdout)
        except json.JSONDecodeError:
            msg = p.stderr[-500:] or p.stdout[-500:]
            if _TRANSIENT.search(msg):
                raise TransientError(msg)
            raise RuntimeError(f"claude CLI judge failed: {msg}")
        if d.get("is_error"):
            if _TRANSIENT.search(str(d.get("result"))):
                raise TransientError(str(d.get("result")))
            raise RuntimeError(f"claude CLI judge error: {d.get('result')}")
        u = d.get("usage") or {}
        usage = {k: u.get(k, 0) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                          "cache_creation_input_tokens")}
        meta = {"effort": self.effort, "temperature": None, "temperature_unsupported": True,
                "cli_version": cli_version(), "notional_api_cost_usd": d.get("total_cost_usd")}
        return d.get("result") or "", usage, meta
