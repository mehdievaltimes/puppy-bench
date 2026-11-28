"""Provider-agnostic model interface.

A ModelSession owns the provider-native message history (so things like
Anthropic thinking blocks are passed back untouched) and exposes a tiny
normalized API to the harness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class TransientError(Exception):
    """Rate limit / overload / network. The runner retries these."""


class MissingCredentials(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class AssistantTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)   # input_tokens, output_tokens, cache_*_tokens, reasoning_tokens
    request_meta: dict = field(default_factory=dict)


class ModelSession:
    provider: str = "base"

    def __init__(self, model: str, effort: str, system: str, tools: list[dict], **kw):
        self.model, self.effort, self.system, self.tools = model, effort, system, tools

    # history building
    def add_user(self, text: str) -> None: raise NotImplementedError
    def add_scripted_tool_call(self, call: ToolCall) -> None: raise NotImplementedError
    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None: raise NotImplementedError

    # one model call
    def generate(self) -> AssistantTurn: raise NotImplementedError

    def native_history(self) -> Any: return None


class Completer:
    """Single-shot text completion, used by the judge."""
    provider = "base"

    def __init__(self, model: str, effort: str = "default", **kw):
        self.model, self.effort = model, effort

    def complete(self, system: str, user: str, *, json_mode: bool = True, max_tokens: int = 2000) -> tuple[str, dict, dict]:
        """Returns (text, usage, request_meta)."""
        raise NotImplementedError
