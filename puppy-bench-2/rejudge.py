#!/usr/bin/env python3
"""Re-score existing runs with a different judge (or fill in judge errors) without
re-running any agent. Writes a new JSONL; the input is never modified.

  python rejudge.py --in results/v3/runs.jsonl --out results/v3/runs.opus-judge.jsonl \
                    --judge anthropic:claude-opus-5-5
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from puppybench2.judge import Judge
from puppybench2.models import check_ready
from puppybench2.pricing import cost_of
from puppybench2.runner import score_into


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--only-errors", action="store_true", help="only re-judge runs whose judge failed")
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args(argv)
    if a.judge != "mock" and (p := check_ready([a.judge])):
        print("\n".join(p)); return 2
    judge = Judge(a.judge, a.judge_effort)
    recs = [json.loads(l) for l in Path(a.inp).read_text().splitlines() if l.strip()]

    def redo(r):
        if r.get("status") != "ok" or (a.only_errors and "error" not in (r.get("judgment") or {})):
            return r
        usages = score_into(r, r["episode"], judge)
        jc = sum((cost_of(a.judge, u) or 0) for u in usages) if a.judge != "mock" else 0.0
        r["judge_cost_usd"] = jc
        r["cost_usd"] = (r.get("agent_cost_usd") or 0) + jc
        return r

    with ThreadPoolExecutor(a.concurrency) as ex:
        out = list(ex.map(redo, recs))
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in out))
    print(f"re-judged {len(out)} records -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
