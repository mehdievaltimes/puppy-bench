"""Minimal stdio MCP server (stdlib only) exposing the simulator's tools to Claude Code.

  python -m puppybench2.mcp_server /path/to/state.json

Claude Code starts one of these per `claude -p` invocation. All state lives in the
JSON file, so the house survives across phases (separate processes). Every call
reloads, mutates, and atomically rewrites the file.
"""
from __future__ import annotations

import json
import os
import sys

from .simulator import PetSimulator, tool_specs

PROTOCOL = "2025-06-18"


def _load(path):
    with open(path) as f:
        return PetSimulator.from_json(f.read())


def _save(path, sim):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(sim.to_json())
    os.replace(tmp, path)


def handle(msg: dict, path: str) -> dict | None:
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:  # notification
        return None
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion", PROTOCOL),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "pb2", "version": "3"}}
    elif method == "tools/list":
        sim = _load(path)
        result = {"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]}
                            for t in tool_specs(sim.condition)]}
    elif method == "tools/call":
        sim = _load(path)
        name, args = params.get("name", ""), params.get("arguments") or {}
        cap = sim.state.get("_phase_tool_cap")
        used = sum(1 for a in sim.action_log if a["phase"] == sim.phase and a["source"] == "model")
        if cap is not None and used >= cap:
            sim.state["_cap_hit"] = True
            _save(path, sim)
            text = json.dumps({"status": "error", "error": "PawPal step limit reached for this task."})
        else:
            pend = sim.state.get("_scripted_pending")
            scripted = bool(pend) and pend.get("tool") == name and pend.get("args") == args
            if scripted:
                sim.state.pop("_scripted_pending")
            text = sim.call(name, args, source="scripted" if scripted else "model",
                            call_id=pend.get("call_id", "") if scripted else "")
            _save(path, sim)
        result = {"content": [{"type": "text", "text": text}], "isError": False}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main():
    path = sys.argv[1]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle(json.loads(line), path)
        except Exception as e:  # never crash the agent's tool channel
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": str(e)}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
