"""OpenAI Chat Completions adapter; also used for OpenRouter (OpenAI-compatible)."""
from __future__ import annotations

import json
import os

from .base import AssistantTurn, Completer, ModelSession, ToolCall, TransientError

OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def _client(provider: str):
    import openai
    if provider == "openrouter":
        return openai.OpenAI(base_url=OPENROUTER_BASE, api_key=os.environ["OPENROUTER_API_KEY"], max_retries=2)
    return openai.OpenAI(max_retries=2)


def _wrap_errors(fn):
    import openai
    try:
        return fn()
    except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
            openai.InternalServerError) as e:
        raise TransientError(str(e)) from e


def _effort_kwargs(provider: str, effort: str) -> dict:
    if not effort or effort == "default":
        return {}
    if provider == "openrouter":
        return {"extra_body": {"reasoning": {"effort": effort}}}
    return {"reasoning_effort": effort}


def _usage(u) -> dict:
    if u is None:
        return {}
    d = {"input_tokens": u.prompt_tokens or 0, "output_tokens": u.completion_tokens or 0}
    ctd = getattr(u, "completion_tokens_details", None)
    if ctd is not None and getattr(ctd, "reasoning_tokens", None):
        d["reasoning_tokens"] = ctd.reasoning_tokens
    ptd = getattr(u, "prompt_tokens_details", None)
    if ptd is not None and getattr(ptd, "cached_tokens", None):
        d["cache_read_input_tokens"] = ptd.cached_tokens
    return d


class OpenAISession(ModelSession):
    provider = "openai"

    def __init__(self, model, effort, system, tools, provider="openai", **kw):
        super().__init__(model, effort, system, tools)
        self.provider = provider
        self.client = _client(provider)
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.api_tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]

    def add_user(self, text):
        self.messages.append({"role": "user", "content": text})

    def add_scripted_tool_call(self, call):
        self.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": json.dumps(call.args)}}]})

    def add_tool_results(self, results):
        for c, r in results:
            self.messages.append({"role": "tool", "tool_call_id": c.id, "content": r})

    def generate(self) -> AssistantTurn:
        kw = dict(model=self.model, messages=self.messages, tools=self.api_tools,
                  max_completion_tokens=16000, **_effort_kwargs(self.provider, self.effort))
        resp = _wrap_errors(lambda: self.client.chat.completions.create(**kw))
        choice = resp.choices[0]
        m = choice.message
        calls = []
        for tc in m.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparseable": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args if isinstance(args, dict) else {}))
        entry: dict = {"role": "assistant", "content": m.content}
        if m.tool_calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
                "name": tc.function.name, "arguments": tc.function.arguments}} for tc in m.tool_calls]
        self.messages.append(entry)
        stop = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens",
                "content_filter": "refusal"}.get(choice.finish_reason, choice.finish_reason or "")
        if getattr(m, "refusal", None):
            stop = "refusal"
        return AssistantTurn(text=(m.content or "").strip(), tool_calls=calls, stop_reason=stop,
                             usage=_usage(resp.usage),
                             request_meta={"effort": self.effort, "model_returned": resp.model,
                                           "provider": self.provider})

    def native_history(self):
        return self.messages


class OpenAICompleter(Completer):
    _no_temperature: set[str] = set()

    def __init__(self, model, effort="default", provider="openai", **kw):
        super().__init__(model, effort)
        self.provider = provider
        self.client = _client(provider)

    def complete(self, system, user, *, json_mode=True, max_tokens=4000):
        import openai
        kw = dict(model=self.model, max_completion_tokens=max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                  **_effort_kwargs(self.provider, self.effort))
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        meta = {"effort": self.effort, "temperature": 0}
        resp = None
        if self.model not in self._no_temperature:
            try:
                resp = _wrap_errors(lambda: self.client.chat.completions.create(temperature=0, **kw))
            except openai.BadRequestError as e:
                if "temperature" not in str(e).lower():
                    raise
                self._no_temperature.add(self.model)
        if resp is None:
            meta.update(temperature=None, temperature_unsupported=True)
            resp = _wrap_errors(lambda: self.client.chat.completions.create(**kw))
        return resp.choices[0].message.content or "", _usage(resp.usage), meta
