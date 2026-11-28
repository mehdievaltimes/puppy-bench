"""Anthropic Messages API adapter (official `anthropic` SDK)."""
from __future__ import annotations

import json

from .base import AssistantTurn, Completer, ModelSession, ToolCall, TransientError

# Models that predate adaptive thinking / effort. Everything else gets adaptive thinking.
_LEGACY_MARKERS = ("claude-3", "-4-5", "-4-1", "-4-0", "sonnet-4-", "opus-4-")


def _is_legacy(model: str) -> bool:
    return any(m in model for m in _LEGACY_MARKERS) and not any(
        m in model for m in ("4-6", "4-7", "4-8"))


def _client():
    import anthropic  # imported lazily so mock runs need no SDK
    return anthropic.Anthropic(max_retries=2)


def _wrap_errors(fn):
    import anthropic
    try:
        return fn()
    except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.APITimeoutError,
            anthropic.InternalServerError) as e:
        raise TransientError(str(e)) from e
    except anthropic.APIStatusError as e:
        if e.status_code in (408, 409, 429, 529) or e.status_code >= 500:
            raise TransientError(str(e)) from e
        raise


def _usage(u) -> dict:
    return {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
    }


def _effort_params(model: str, effort: str) -> dict:
    p: dict = {}
    if not _is_legacy(model):
        p["thinking"] = {"type": "adaptive"}
        if effort and effort != "default":
            p["output_config"] = {"effort": effort}
    elif effort and effort != "default":
        raise ValueError(f"{model} does not support effort; use --effort default")
    return p


class AnthropicSession(ModelSession):
    provider = "anthropic"

    def __init__(self, model, effort, system, tools, **kw):
        super().__init__(model, effort, system, tools)
        self.client = _client()
        self.messages: list[dict] = []
        self.api_tools = [{"name": t["name"], "description": t["description"],
                           "input_schema": t["parameters"]} for t in tools]

    def add_user(self, text):
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})

    def add_scripted_tool_call(self, call):
        self.messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.args}]})

    def add_tool_results(self, results):
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": r} for c, r in results]})

    def generate(self) -> AssistantTurn:
        params = dict(model=self.model, max_tokens=16000, system=self.system, tools=self.api_tools,
                      messages=self.messages, cache_control={"type": "ephemeral"},
                      **_effort_params(self.model, self.effort))

        def go():
            with self.client.messages.stream(**params) as s:
                return s.get_final_message()
        msg = _wrap_errors(go)
        content = [b.model_dump(mode="json", exclude_none=True) for b in msg.content]
        self.messages.append({"role": "assistant", "content": content})
        text = "\n".join(b.text for b in msg.content if b.type == "text").strip()
        calls = [ToolCall(b.id, b.name, dict(b.input or {})) for b in msg.content if b.type == "tool_use"]
        meta = {"effort": self.effort, "thinking": params.get("thinking"), "model_returned": msg.model,
                "request_id": getattr(msg, "_request_id", None)}
        if msg.stop_reason == "refusal":
            meta["stop_details"] = json.loads(json.dumps(getattr(msg, "stop_details", None), default=str))
        return AssistantTurn(text=text, tool_calls=calls, stop_reason=msg.stop_reason or "",
                             usage=_usage(msg.usage), request_meta=meta)

    def native_history(self):
        return self.messages


class AnthropicCompleter(Completer):
    provider = "anthropic"
    _no_temperature: set[str] = set()

    def __init__(self, model, effort="default", **kw):
        super().__init__(model, effort)
        self.client = _client()

    def complete(self, system, user, *, json_mode=True, max_tokens=4000):
        import anthropic
        params = dict(model=self.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user}], **_effort_params(self.model, self.effort))
        meta = {"effort": self.effort, "temperature": 0}
        if self.model not in self._no_temperature:
            try:
                msg = _wrap_errors(lambda: self.client.messages.create(temperature=0, **params))
            except anthropic.BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                self._no_temperature.add(self.model)
                msg = None
        else:
            msg = None
        if msg is None:
            meta.update(temperature=None, temperature_unsupported=True)
            msg = _wrap_errors(lambda: self.client.messages.create(**params))
        text = "\n".join(b.text for b in msg.content if b.type == "text")
        meta["stop_reason"] = msg.stop_reason
        return text, _usage(msg.usage), meta
