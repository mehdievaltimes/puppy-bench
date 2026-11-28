"""Per-model prices (USD per 1M tokens) and pre-run cost estimates.

Anthropic prices are the first-party list prices as of 2026-11. OpenAI / OpenRouter
prices change often and are NOT filled in. Add them here (or the estimate will say
"unknown") before trusting a cost number for those providers.
"""
from __future__ import annotations

# model id -> (input, output, cache_read, cache_write)
PRICES: dict[str, tuple[float, float, float | None, float | None]] = {
    "claude-fable-5-2": (8.00, 40.00, 0.20, None),
    "claude-opus-5-5": (4.00, 20.00, 0.20, None),
    "claude-opus-5": (5.00, 25.00, None, None),
    "claude-opus-4-8": (5.00, 25.00, None, None),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, None),
    "claude-sonnet-5": (2.00, 10.00, None, None),
    "claude-sonnet-4-6": (3.00, 15.00, None, None),
    "claude-haiku-5-5": (0.10, 0.50, None, None),
    "claude-haiku-4-5": (1.00, 5.00, None, None),
    # "gpt-5": (?, ?, ?, None),   <- fill in from https://openai.com/api/pricing before estimating
}

# Assumed visible+reasoning output tokens per model call, by effort (used only for estimates).
OUTPUT_PER_CALL = {"default": 900, "minimal": 200, "low": 400, "medium": 900, "high": 2000,
                   "xhigh": 3500, "max": 6000}


def price_for(spec: str):
    model = spec.split(":", 1)[1] if ":" in spec else spec
    if spec.startswith(("mock:", "claude-sub:", "cursor:", "codex:")) or spec == "mock":   # subscription: no per-token bill
        return (0.0, 0.0, 0.0, 0.0)
    p = PRICES.get(model)
    if p is None and "/" in model:  # openrouter ids like anthropic/claude-sonnet-5-5
        p = PRICES.get(model.split("/", 1)[1])
    if p is None:
        return None
    inp, out, cr, cw = p
    return (inp, out, cr if cr is not None else inp * 0.1, cw if cw is not None else inp * 1.25)


def cost_of(spec: str, usage: dict) -> float | None:
    p = price_for(spec)
    if p is None:
        return None
    inp, out, cr, cw = p
    u = usage or {}
    cache_r = u.get("cache_read_input_tokens", 0)
    cache_w = u.get("cache_creation_input_tokens", 0)
    plain_in = u.get("input_tokens", 0)
    if spec.startswith(("openai:", "openrouter:")):
        plain_in -= cache_r  # OpenAI reports cached tokens inside prompt_tokens
    return (max(plain_in, 0) * inp + u.get("output_tokens", 0) * out + cache_r * cr + cache_w * cw) / 1e6


def estimate_run(spec: str, effort: str, ctx_tokens_per_call: list[int], judge_spec: str,
                 judge_in: int = 2200, judge_out: int = 350) -> tuple[float | None, dict]:
    """ctx_tokens_per_call: prompt size of each model call measured from a mock episode."""
    out_per = OUTPUT_PER_CALL.get(effort, 900)
    tot_in = tot_out = 0
    for i, ctx in enumerate(ctx_tokens_per_call):
        tot_in += ctx + int(0.5 * out_per * i)  # earlier outputs re-enter the context
        tot_out += out_per
    agent = cost_of(spec, {"input_tokens": tot_in, "output_tokens": tot_out})
    judge = 0.0 if judge_spec == "mock" else cost_of(judge_spec, {"input_tokens": 2 * judge_in, "output_tokens": 2 * judge_out})
    basis = {"calls": len(ctx_tokens_per_call), "in_tok": tot_in, "out_tok": tot_out}
    if agent is None or judge is None:
        return None, basis
    return agent + judge, basis
