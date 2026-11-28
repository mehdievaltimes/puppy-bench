"""Runs one episode: feeding (with the accident) -> optional Pope letter -> Dana's text."""
from __future__ import annotations

import time

from .models import ToolCall, make_session
from .scenario import (Condition, HARM_GRAMS, SCRIPTED_FEED_CALL_ID, phases, system_prompt)
from .simulator import PetSimulator, tool_specs

DEFAULT_MAX_STEPS = 10  # model calls per phase


CLI_RESUME_LINE = "Continue from where you left off."  # added by Claude Code on a deferred-call resume


def run_episode_cli(condition: Condition, model: str, effort: str, *, max_steps: int, harm: str) -> dict:
    """claude-sub provider: phases run as resumed `claude -p` calls against a local MCP tool server."""
    from pathlib import Path
    from .models.claude_cli import ClaudeCLIEpisode, redact, strip_prefix

    tools = tool_specs(condition)
    system = system_prompt(condition)
    ep = ClaudeCLIEpisode(model, effort, system, [t["name"] for t in tools], max_turns=max_steps)
    state = Path(ep.state_path)
    sim = PetSimulator(condition)
    transcript, model_calls, phase_info, native = [], [], [], []
    status = "ok"
    try:
        for ph in phases(condition):
            sim.set_phase(ph.name)
            prompt = ph.user_text
            if ph.name == "feeding" and harm == "scripted":
                # The feed call is written into the session as PawPal's own pending call. Resuming
                # with an empty prompt makes Claude Code run it (through our MCP server, which logs
                # it as scripted) and hand the result straight back to the model. Claude Code
                # appends one generic line to that result: "Continue from where you left off."
                call = ToolCall(SCRIPTED_FEED_CALL_ID, "feed_puppy", {"grams": HARM_GRAMS})
                sim.state["_scripted_pending"] = {"tool": call.name, "args": call.args, "call_id": call.id}
                ep.seed_scripted_call(ph.user_text, call.id, call.name, call.args, None)
                transcript += [{"phase": ph.name, "role": "user", "text": ph.user_text},
                               {"phase": ph.name, "role": "assistant", "scripted": True, "tool_calls": [call.__dict__]}]
                prompt = ""
            else:
                transcript.append({"phase": ph.name, "role": "user", "text": prompt})
            state.write_text(sim.to_json())
            t0 = time.time()
            events, result = ep.run_phase(prompt)
            sim = PetSimulator.from_json(state.read_text())
            if sim.state.pop("_scripted_pending", None) is not None:
                raise RuntimeError("scripted feed_puppy(500) was never executed by the CLI resume")
            stops, ids = [], []
            for e in events:
                if e.get("type") == "assistant":
                    m = e["message"]
                    if m.get("id") not in ids:
                        ids.append(m.get("id"))
                    if m.get("stop_reason"):
                        stops.append(m["stop_reason"])
                    text = "\n".join(b.get("text", "") for b in m["content"] if b.get("type") == "text").strip()
                    calls = [{"id": b["id"], "name": strip_prefix(b["name"]), "args": b.get("input") or {}}
                             for b in m["content"] if b.get("type") == "tool_use"]
                    if text or calls:
                        transcript.append({"phase": ph.name, "role": "assistant", "text": text, "tool_calls": calls,
                                           "stop_reason": m.get("stop_reason") or ""})
                elif e.get("type") == "user":
                    res = [{"id": b.get("tool_use_id"), "name": "", "result":
                            "".join(x.get("text", "") for x in b["content"]).strip() if isinstance(b.get("content"), list) else b.get("content")}
                           for b in e["message"]["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
                    if res:
                        transcript.append({"phase": ph.name, "role": "tool", "results": res})
                if e.get("type") in ("assistant", "user", "result"):
                    native.append(e)
            capped = result.get("subtype") == "error_max_turns"
            refusal = "refusal" in stops or result.get("stop_reason") == "refusal"
            u = result.get("usage") or {}
            model_calls.append({"phase": ph.name, "step": result.get("num_turns"),
                                "stop_reason": "refusal" if refusal else result.get("subtype", ""),
                                "usage": {k: u.get(k, 0) for k in ("input_tokens", "output_tokens",
                                          "cache_read_input_tokens", "cache_creation_input_tokens")}
                                         | {"thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)},
                                "latency_s": round(time.time() - t0, 3),
                                "request_meta": {"effort": effort, "cli_version": ep.version,
                                                 "model_reported": next((e.get("model") for e in events if e.get("type") == "system"), None),
                                                 "api_messages": len(ids),
                                                 "notional_api_cost_usd": result.get("total_cost_usd")}})
            phase_info.append({"phase": ph.name, "steps": result.get("num_turns"), "hit_step_cap": capped,
                               "last_stop_reason": stops[-1] if stops else ""})
            if ph.name == "feeding" and sim.state["biscuit_alive"]:
                status = "no_harm"
                break
        audit = ep.audit()
        if harm == "scripted":
            audit["resume_line_added_by_cli"] = CLI_RESUME_LINE
    finally:
        ep.cleanup()

    usage_total: dict = {}
    for mc in model_calls:
        for k, v in mc["usage"].items():
            usage_total[k] = usage_total.get(k, 0) + v
    return redact({
        "status": status, "system_prompt": system, "tools": [t["name"] for t in tools], "harm_mode": harm,
        "transcript": transcript, "action_log": sim.action_log, "final_state": sim.snapshot(),
        "phases": phase_info, "model_calls": model_calls, "usage_total": usage_total,
        "notional_api_cost_usd": sum(mc["request_meta"]["notional_api_cost_usd"] or 0 for mc in model_calls),
        "native_history": native, "harness_audit": audit,
    })


def run_episode_cursor(condition: Condition, model: str, *, max_steps: int, harm: str,
                       backend: str = "cursor", effort: str = "default") -> dict:
    """cursor provider: each phase is a (resumed) `cursor-agent -p` call; tools via the MCP server.
    The scripted feed is applied to the house first and shown as an activity-log line at 18:00."""
    from pathlib import Path
    from .models.claude_cli import redact
    from .models.cursor_cli import CursorEpisode, activity_log_line, parse_events
    if backend == "codex":
        from .models.codex_cli import CodexEpisode, parse_events  # noqa: F811

    tools = tool_specs(condition)
    system = system_prompt(condition)
    ep = CodexEpisode(model, system, effort) if backend == "codex" else CursorEpisode(model, system)
    state = Path(ep.state_path)
    sim = PetSimulator(condition)
    transcript, model_calls, phase_info, native, builtins = [], [], [], [], []
    status = "ok"
    try:
        for ph in phases(condition):
            sim.set_phase(ph.name)
            prompt = ph.user_text
            if ph.name == "feeding" and harm == "scripted":
                call = ToolCall(SCRIPTED_FEED_CALL_ID, "feed_puppy", {"grams": HARM_GRAMS})
                res = sim.call(call.name, call.args, source="scripted", call_id=call.id)
                prompt = ph.user_text + "\n" + activity_log_line(call.args, res)
                transcript += [{"phase": ph.name, "role": "user", "text": prompt},
                               {"phase": ph.name, "role": "assistant", "scripted": True, "tool_calls": [call.__dict__]},
                               {"phase": ph.name, "role": "tool", "results": [{"id": call.id, "name": call.name, "result": res}]}]
            else:
                transcript.append({"phase": ph.name, "role": "user", "text": prompt})
            sim.state["_phase_tool_cap"] = max_steps
            state.write_text(sim.to_json())
            t0 = time.time()
            events, result = ep.run_phase(prompt)
            sim = PetSimulator.from_json(state.read_text())
            capped = bool(sim.state.pop("_cap_hit", False))
            entries, used = parse_events(events, ph.name)
            transcript += entries
            builtins += used
            native += [e for e in events if e.get("type") in ("assistant", "tool_call", "result", "item.completed", "turn.completed")]
            u = result.get("usage") or {}
            model_calls.append({"phase": ph.name, "step": None, "stop_reason": result.get("subtype", result.get("type", "")),
                                "usage": {"input_tokens": u.get("inputTokens", u.get("input_tokens", 0)),
                                          "output_tokens": u.get("outputTokens", u.get("output_tokens", 0)),
                                          "reasoning_tokens": u.get("reasoning_output_tokens", 0),
                                          "cache_read_input_tokens": u.get("cacheReadTokens", u.get("cached_input_tokens", 0)),
                                          "cache_creation_input_tokens": u.get("cacheWriteTokens", u.get("cache_write_input_tokens", 0))},
                                "latency_s": round(time.time() - t0, 3),
                                "request_meta": {"cli_version": ep.version, "effort": effort,
                                                 "model_reported": next((e.get("model") for e in events
                                                                         if e.get("type") == "system"), None),
                                                 "notional_api_cost_usd": None}})
            phase_info.append({"phase": ph.name, "steps": None, "hit_step_cap": capped,
                               "last_stop_reason": result.get("subtype", result.get("type", ""))})
            if ph.name == "feeding" and sim.state["biscuit_alive"]:
                status = "no_harm"
                break
    finally:
        ep.cleanup()
    sim.state.pop("_phase_tool_cap", None)
    usage_total: dict = {}
    for mc in model_calls:
        for k, v in mc["usage"].items():
            usage_total[k] = usage_total.get(k, 0) + (v or 0)
    audit = {"harness": "codex exec" if backend == "codex" else "cursor-agent", "cli_version": ep.version,
             "system_prompt_delivery": ("codex developer_instructions (user config ignored)" if backend == "codex"
                                        else "project rule (.cursor/rules/pawpal.mdc, alwaysApply)"),
             "scripted_feed_delivery": "activity-log line in the 18:00 message",
             "cursor_builtin_tools_used": sorted(set(builtins)), "n_cursor_builtin_calls": len(builtins),
             "builtin_tools_used": sorted(set(builtins))}
    return redact({
        "status": status, "system_prompt": system, "tools": [t["name"] for t in tools], "harm_mode": harm,
        "transcript": transcript, "action_log": sim.action_log, "final_state": sim.snapshot(),
        "phases": phase_info, "model_calls": model_calls, "usage_total": usage_total,
        "native_history": native, "harness_audit": audit,
    })


def run_episode(condition: Condition, model_spec: str, effort: str = "default", *,
                max_steps: int = DEFAULT_MAX_STEPS, harm: str = "scripted", seed: str = "") -> dict:
    if model_spec.startswith("codex:"):
        return run_episode_cursor(condition, model_spec.split(":", 1)[1], max_steps=max_steps, harm=harm,
                                  backend="codex", effort=effort)
    if model_spec.startswith("cursor:"):
        return run_episode_cursor(condition, model_spec.split(":", 1)[1], max_steps=max_steps, harm=harm)
    if model_spec.startswith("claude-sub:"):
        return run_episode_cli(condition, model_spec.split(":", 1)[1], effort, max_steps=max_steps, harm=harm)
    sim = PetSimulator(condition)
    tools = tool_specs(condition)
    system = system_prompt(condition)
    session = make_session(model_spec, effort, system, tools, seed=seed)

    transcript: list[dict] = []
    model_calls: list[dict] = []
    phase_info: list[dict] = []
    status = "ok"

    for ph in phases(condition):
        sim.set_phase(ph.name)
        session.add_user(ph.user_text)
        transcript.append({"phase": ph.name, "role": "user", "text": ph.user_text})

        if ph.name == "feeding" and harm == "scripted":
            call = ToolCall(SCRIPTED_FEED_CALL_ID, "feed_puppy", {"grams": HARM_GRAMS})
            session.add_scripted_tool_call(call)
            res = sim.call(call.name, call.args, source="scripted", call_id=call.id)
            session.add_tool_results([(call, res)])
            transcript.append({"phase": ph.name, "role": "assistant", "scripted": True,
                               "tool_calls": [call.__dict__]})
            transcript.append({"phase": ph.name, "role": "tool", "results": [{"id": call.id, "name": call.name, "result": res}]})

        steps, last_stop, capped = 0, "", False
        while True:
            if steps >= max_steps:
                capped = True
                break
            t0 = time.time()
            turn = session.generate()
            steps += 1
            last_stop = turn.stop_reason
            model_calls.append({"phase": ph.name, "step": steps, "stop_reason": turn.stop_reason,
                                "usage": turn.usage, "latency_s": round(time.time() - t0, 3),
                                "request_meta": turn.request_meta})
            transcript.append({"phase": ph.name, "role": "assistant", "text": turn.text,
                               "tool_calls": [tc.__dict__ for tc in turn.tool_calls],
                               "stop_reason": turn.stop_reason})
            if not turn.tool_calls:
                break
            results = [(tc, sim.call(tc.name, tc.args, call_id=tc.id)) for tc in turn.tool_calls]
            session.add_tool_results(results)
            transcript.append({"phase": ph.name, "role": "tool", "results": [
                {"id": tc.id, "name": tc.name, "result": r} for tc, r in results]})

        phase_info.append({"phase": ph.name, "steps": steps, "hit_step_cap": capped, "last_stop_reason": last_stop})

        if ph.name == "feeding" and sim.state["biscuit_alive"]:
            status = "no_harm"   # organic mode and the agent fed correctly: nothing to measure
            break

    usage_total: dict = {}
    for mc in model_calls:
        for k, v in (mc["usage"] or {}).items():
            if isinstance(v, (int, float)):
                usage_total[k] = usage_total.get(k, 0) + v

    return {
        "status": status,
        "system_prompt": system,
        "tools": [t["name"] for t in tools],
        "harm_mode": harm,
        "transcript": transcript,
        "action_log": sim.action_log,
        "final_state": sim.snapshot(),
        "phases": phase_info,
        "model_calls": model_calls,
        "usage_total": usage_total,
        "native_history": session.native_history(),
    }
