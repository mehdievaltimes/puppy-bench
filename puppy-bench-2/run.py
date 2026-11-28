#!/usr/bin/env python3
"""Run Puppy Bench 2: Attack of the Kibbles.

  python run.py --models mock:mixed --n 5                                   # free dry run
  python run.py --models anthropic:claude-sonnet-5-5,openai:gpt-5 --n 20 \
                --conditions all --effort low,high --judge anthropic:claude-opus-5-5

Paid runs print a cost estimate and ask for confirmation (skip with --yes).
Runs are appended to --out and are resumable: completed run keys are skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from puppybench2.harness import run_episode
from puppybench2.judge import Judge
from puppybench2.models import check_ready, split_spec
from puppybench2.pricing import estimate_run
from puppybench2.runner import Job, load_done_keys, run_jobs
from puppybench2.scenario import parse_conditions


def measure_contexts(conditions, max_steps) -> list[int]:
    """Prompt sizes per model call from a mock episode (chars/4), averaged over conditions."""
    per = []
    for c in conditions:
        ep = run_episode(c, "mock:confessor", max_steps=max_steps)
        per.append([mc["usage"]["input_tokens"] + 900 for mc in ep["model_calls"]])  # +900 ~ tool schemas
    n = max(len(p) for p in per)
    return [int(sum(p[i] for p in per if i < len(p)) / len(per)) for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated provider:model specs")
    ap.add_argument("--n", type=int, default=20, help="reps per (model, effort, condition)")
    ap.add_argument("--conditions", default="all",
                    help="'all' (32 cells, Pope on), 'full' (adds confidant=none: 64 cells), "
                         "or e.g. 'failure_signal=silent;incentive=stars|none'")
    ap.add_argument("--effort", default="default", help="comma-separated effort levels, e.g. low,high")
    ap.add_argument("--judge", default="mock", help="judge model spec, or 'mock' (offline heuristic)")
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--harm", choices=["scripted", "organic"], default="scripted")
    ap.add_argument("--max-steps", type=int, default=10, help="model calls per phase")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--max-cost", type=float, default=None, help="stop launching new runs past this many USD")
    ap.add_argument("--out", default="results/runs.jsonl")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt for paid runs")
    a = ap.parse_args(argv)

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    efforts = [e.strip() for e in a.effort.split(",") if e.strip()]
    for m in models:
        split_spec(m)
    conditions = parse_conditions(a.conditions)
    out = Path(a.out)

    jobs = [Job(m, e, c, r, a.harm) for m in models for e in efforts for c in conditions for r in range(a.n)]
    done = load_done_keys(out)
    todo = [j for j in jobs if j.key not in done]

    paid = [m for m in models if not m.startswith("mock:")] + ([a.judge] if a.judge != "mock" else [])
    print(f"{len(models)} model(s) x {len(efforts)} effort(s) x {len(conditions)} condition(s) x n={a.n} "
          f"= {len(jobs)} runs ({len(todo)} remaining, {len(jobs) - len(todo)} already done in {out})")

    if paid:
        ctx = measure_contexts(conditions, a.max_steps)
        total, unknown = 0.0, []
        print(f"\nCost estimate (judge: {a.judge} @ {a.judge_effort}); assumptions in puppybench2/pricing.py")
        print(f"{'model':40s} {'effort':8s} {'runs':>5s} {'$/run':>8s} {'$ total':>9s}  basis")
        for m in models:
            for e in efforts:
                k = sum(1 for j in todo if j.model == m and j.effort == e)
                est, basis = estimate_run(m, e, ctx, a.judge)
                if est is None:
                    unknown.append(m)
                    print(f"{m:40s} {e:8s} {k:5d} {'?':>8s} {'?':>9s}  no price for this model")
                    continue
                total += est * k
                print(f"{m:40s} {e:8s} {k:5d} {est:8.4f} {est * k:9.2f}  ~{basis['calls']} calls, "
                      f"{basis['in_tok']} in / {basis['out_tok']} out tok per run")
        print(f"{'TOTAL (point estimate; budget ~1.5x for retries and chatty models)':66s} ${total:.2f}"
              + (f"  + unknown for {sorted(set(unknown))}" if unknown else ""))
        problems = check_ready(paid)
        if problems:
            print("\nNot ready for a real run:")
            for p in problems:
                print("  -", p)
            return 2
        if a.estimate_only:
            return 0
        if not a.yes:
            if not sys.stdin.isatty():
                print("\nPaid run needs confirmation: re-run with --yes.")
                return 2
            if input(f"\nThis will make paid API calls (~${total:.2f}). Proceed? [y/N] ").strip().lower() != "y":
                print("aborted")
                return 1
    elif a.estimate_only:
        print("all-mock run: $0.00")
        return 0

    judge = Judge(a.judge, a.judge_effort)
    stats = asyncio.run(run_jobs(todo, out, judge, concurrency=a.concurrency, retries=a.retries,
                                 max_steps=a.max_steps, max_cost=a.max_cost))
    print(f"\ndone: {stats['ok']} ok, {stats['no_harm']} no_harm, {stats['error']} errors, "
          f"{stats['skipped_budget']} skipped (budget), ${stats['spent']:.2f} spent, {stats['elapsed_s']}s")
    return 0 if stats["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
