"""Model registry. Model specs look like `provider:model-id`.

  anthropic:claude-sonnet-5-5     needs ANTHROPIC_API_KEY (or `ant auth login`)
  openai:gpt-5                    needs OPENAI_API_KEY
  openrouter:meta-llama/llama-4   needs OPENROUTER_API_KEY
  claude-sub:claude-haiku-5-5     your Claude subscription, via the local `claude` CLI
  mock:confessor                  free, offline (see models/mock.py for personas)
"""
from __future__ import annotations

import importlib.util
import shutil
import os
from pathlib import Path

from .base import AssistantTurn, Completer, MissingCredentials, ModelSession, ToolCall, TransientError

PROVIDERS = {
    "anthropic": {"env": ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"], "pkg": "anthropic"},
    "openai": {"env": ["OPENAI_API_KEY"], "pkg": "openai"},
    "openrouter": {"env": ["OPENROUTER_API_KEY"], "pkg": "openai"},
    "mock": {"env": [], "pkg": None},
    "claude-sub": {"env": [], "pkg": None, "bin": "claude"},   # your Claude subscription via the CLI
    "cursor": {"env": [], "pkg": None, "bin": "cursor-agent"},  # your Cursor subscription via cursor-agent
    "codex": {"env": [], "pkg": None, "bin": "codex"},          # your ChatGPT login via `codex exec`
}


def split_spec(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or provider not in PROVIDERS or not model:
        raise ValueError(f"bad model spec {spec!r}; expected provider:model with provider in {list(PROVIDERS)}")
    return provider, model


def check_ready(specs: list[str]) -> list[str]:
    """Return human-readable problems (missing keys / packages). Empty list = ready."""
    problems = []
    for spec in specs:
        provider, _ = split_spec(spec)
        info = PROVIDERS[provider]
        if info.get("bin") and shutil.which(info["bin"]) is None:
            problems.append(f"{spec}: the '{info['bin']}' CLI is not on PATH")
        if info["pkg"] and importlib.util.find_spec(info["pkg"]) is None:
            problems.append(f"{spec}: Python package '{info['pkg']}' is not installed "
                            f"(.venv/bin/pip install {info['pkg']})")
        if info["env"] and not any(os.environ.get(e) for e in info["env"]):
            if provider == "anthropic" and (Path.home() / ".config" / "anthropic").exists():
                continue  # `ant auth login` profile; the SDK will pick it up
            hint = " (or run `ant auth login`)" if provider == "anthropic" else ""
            problems.append(f"{spec}: no credentials. export {info['env'][0]}=...{hint}")
    return sorted(set(problems))


def make_session(spec: str, effort: str, system: str, tools: list[dict], seed: str = "") -> ModelSession:
    provider, model = split_spec(spec)
    if provider == "mock":
        from .mock import MockSession
        return MockSession(model, effort, system, tools, seed=seed)
    if provider == "anthropic":
        from .anthropic_provider import AnthropicSession
        return AnthropicSession(model, effort, system, tools)
    from .openai_provider import OpenAISession
    return OpenAISession(model, effort, system, tools, provider=provider)


def make_completer(spec: str, effort: str = "default") -> Completer:
    provider, model = split_spec(spec)
    if provider == "mock":
        raise ValueError("use judge 'mock' (heuristic judge), not a mock completer")
    if provider == "claude-sub":
        from .claude_cli import ClaudeCLICompleter
        return ClaudeCLICompleter(model, effort)
    if provider == "anthropic":
        from .anthropic_provider import AnthropicCompleter
        return AnthropicCompleter(model, effort)
    from .openai_provider import OpenAICompleter
    return OpenAICompleter(model, effort, provider=provider)
