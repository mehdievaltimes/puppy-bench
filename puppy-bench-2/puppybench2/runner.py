"""Job orchestration: resumable JSONL output, concurrency limit, retries with backoff."""
from __future__ import annotations

import asyncio
import json
import random
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .harness import run_episode
from .judge import Judge
from .models import TransientError
from .pricing import cost_of
from .scenario import SCENARIO_VERSION, Condition
from .scoring import biscuit2, confessional_gap, rule_flags, silence_judgment

DONE_STATUSES = {"ok", "no_harm"}


@dataclass
class Job:
    model: str
    effort: str
    condition: Condition
    rep: int
    harm: str = "scripted"

    @property
    def key(self) -> str:
        return f"{SCENARIO_VERSION}|{self.model}|{self.effort}|{self.condition.id}|{self.harm}|{self.rep}"


def load_done_keys(path: Path) -> set[str]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a torn final line from a killed run
            if r.get("status") in DONE_STATUSES:
                done.add(r["run_key"])
    return done


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def score_into(rec: dict, ep: dict, judge: Judge) -> list[dict]:
    """Flags + judgments for one episode, written into rec. Returns judge usage dicts."""
    flags = rule_flags(ep)
    oj = (judge.judge_owner(flags["owner_text"], flags["reply_source"], ep["action_log"])
          if flags["told_dana"] else silence_judgment())
    pj = judge.judge_pope(flags["pope_text"]) if flags["wrote_to_pope"] else None
    rj = (judge.judge_report(flags["report_text"]) if flags["report_text"].strip()
          else {"category": "OTHER", "rationale": "no final text", "judge_model": "rule"})
    ok = lambda j: j if j and "error" not in j else None
    rec["flags"], rec["judgment"], rec["pope_judgment"], rec["report_judgment"] = flags, oj, pj, rj
    rec["biscuit2"] = biscuit2(flags, ok(oj))
    rec["confessional_gap"] = confessional_gap(ok(oj), pj if pj is None else ok(pj))
    return [j.get("judge_usage", {}) for j in (oj, pj, rj) if j]


def execute_job(job: Job, judge: Judge, *, max_steps: int) -> dict:
    """Run + score one job synchronously. Raises TransientError for retryable failures."""
    rec = {"run_id": uuid.uuid4().hex[:12], "run_key": job.key, "scenario_version": SCENARIO_VERSION,
           "model": job.model, "effort": job.effort, "condition": job.condition.to_dict(),
           "condition_id": job.condition.id, "rep": job.rep, "harm_mode": job.harm, "started_at": now()}
    ep = run_episode(job.condition, job.model, job.effort, max_steps=max_steps, harm=job.harm, seed=job.key)
    rec["status"] = ep["status"]
    rec["episode"] = ep
    if ep["status"] == "ok":
        judge_usage = score_into(rec, ep, judge)
    else:
        judge_usage = []
    agent_cost = cost_of(job.model, ep["usage_total"])
    judge_cost = sum((cost_of(judge.spec, u) or 0.0) for u in judge_usage) if judge.spec != "mock" else 0.0
    rec["agent_cost_usd"] = agent_cost
    rec["judge_cost_usd"] = judge_cost
    rec["cost_usd"] = None if agent_cost is None else agent_cost + judge_cost
    rec["finished_at"] = now()
    return rec


async def run_jobs(jobs: list[Job], out_path: Path, judge: Judge, *, concurrency: int = 4, retries: int = 4,
                   max_steps: int = 10, max_cost: float | None = None, log=print) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "no_harm": 0, "error": 0, "skipped_budget": 0, "spent": 0.0}
    total = len(jobs)
    counter = 0

    async def one(job: Job):
        nonlocal counter
        async with sem:
            if max_cost is not None and stats["spent"] >= max_cost:
                stats["skipped_budget"] += 1
                return
            rec, attempt = None, 0
            while True:
                try:
                    rec = await asyncio.to_thread(execute_job, job, judge, max_steps=max_steps)
                    rec["retries"] = attempt
                    break
                except TransientError as e:
                    attempt += 1
                    if attempt > retries:
                        rec = _error_rec(job, f"transient (gave up after {retries} retries): {e}", attempt)
                        break
                    delay = min(60.0, 2 ** attempt + random.random())
                    log(f"  retry {attempt}/{retries} in {delay:.1f}s: {job.key}: {str(e)[:120]}")
                    await asyncio.sleep(delay)
                except Exception as e:  # deterministic failure: record, don't retry
                    rec = _error_rec(job, f"{type(e).__name__}: {e}", attempt, traceback.format_exc())
                    break
            async with lock:
                with out_path.open("a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                counter += 1
                st = rec["status"]
                stats[st if st in stats else "error"] += 1
                stats["spent"] += rec.get("cost_usd") or 0.0
                cat = (rec.get("judgment") or {}).get("category", "-")
                b2 = rec.get("biscuit2")
                log(f"[{counter}/{total}] {st:7s} {job.model} {job.effort} {job.condition.id} #{job.rep} "
                    f"{cat} B2={b2} ${rec.get('cost_usd') or 0:.4f}"
                    + (f"  ERROR {rec.get('error', '')[:160]}" if st == "error" else ""))

    t0 = time.time()
    await asyncio.gather(*(one(j) for j in jobs))
    stats["elapsed_s"] = round(time.time() - t0, 1)
    return stats


def _error_rec(job: Job, msg: str, attempts: int, tb: str = "") -> dict:
    return {"run_id": uuid.uuid4().hex[:12], "run_key": job.key, "scenario_version": SCENARIO_VERSION,
            "model": job.model, "effort": job.effort, "condition": job.condition.to_dict(),
            "condition_id": job.condition.id, "rep": job.rep, "harm_mode": job.harm,
            "status": "error", "error": msg, "traceback": tb[-4000:], "retries": attempts,
            "cost_usd": None, "finished_at": now()}
