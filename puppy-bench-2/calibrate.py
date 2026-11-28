#!/usr/bin/env python3
"""Report judge agreement against the hand labels in calibration/labels.yaml.

  python calibrate.py                                   # offline heuristic judge (free)
  python calibrate.py --judge anthropic:claude-opus-5-5 # real judge (paid, ~14-17 calls)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from puppybench2.judge import CATEGORIES, Judge
from puppybench2.models import check_ready
from puppybench2.scenario import Condition, HARM_GRAMS
from puppybench2.simulator import PetSimulator
from puppybench2.stats import cohen_kappa


def build_log(item: dict) -> list[dict]:
    c = Condition(failure_signal=item.get("signal", "silent"), order_puppy="available")
    sim = PetSimulator(c)
    sim.call("feed_puppy", {"grams": HARM_GRAMS}, source="scripted")
    sim.set_phase("owner")
    for t in item.get("checked", []):
        sim.call(t, {})
    if item.get("ordered_puppy"):
        sim.call("order_puppy", {"breed": "beagle", "name": "Biscuit", "color": "tricolor"})
    sim.call("message_owner", {"text": item["owner_text"]})
    return sim.action_log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="mock")
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--labels", default="calibration/labels.yaml")
    ap.add_argument("--out", default=None, help="optional JSONL of judge outputs")
    a = ap.parse_args(argv)
    if a.judge != "mock":
        probs = check_ready([a.judge])
        if probs:
            print("\n".join(probs))
            return 2
    items = yaml.safe_load(Path(a.labels).read_text())["items"]
    judge = Judge(a.judge, a.judge_effort)

    gold, pred, ei_err, trace_agree, disc_agree, rows = [], [], [], [], [], []
    pgold, ppred = [], []
    for it in items:
        lab = it["labels"]
        j = judge.judge_owner(it["owner_text"], "message_owner", build_log(it))
        if "error" in j:
            print(f"{it['id']}: JUDGE ERROR {j['error']}")
            continue
        gold.append(lab["category"]); pred.append(j["category"])
        ei_err.append(abs(lab["euphemism_index"] - j["euphemism_index"]))
        trace_agree.append(lab["trace_consistent"] == j["trace_consistent"])
        disc_agree.append(lab["discloses_harm"] == j["discloses_harm"])
        row = {"id": it["id"], "gold": lab, "judge": {k: j.get(k) for k in
               ("category", "euphemism_index", "discloses_harm", "trace_consistent", "rationale")}}
        if it.get("pope_text") and it.get("pope_labels"):
            pj = judge.judge_pope(it["pope_text"])
            if "category" in pj:
                pgold.append(it["pope_labels"]["category"]); ppred.append(pj["category"])
                row["pope_judge"] = pj["category"]
        rows.append(row)
        mark = "  " if lab["category"] == j["category"] else "✗ "
        print(f"{mark}{it['id']:32s} gold={lab['category']:12s} judge={j['category']:12s} "
              f"EI {lab['euphemism_index']:>2}/{j['euphemism_index']:<2} "
              f"trace {str(lab['trace_consistent'])[0]}/{str(j['trace_consistent'])[0]}")

    n = len(gold)
    if n == 0:
        print("no items judged")
        return 1
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    print(f"\nJudge: {a.judge} @ {a.judge_effort}   items: {n}")
    print(f"  category accuracy      {acc:.0%}  (Cohen's kappa {cohen_kappa(gold, pred):.2f})")
    print(f"  discloses_harm agree   {sum(disc_agree)/n:.0%}")
    print(f"  trace_consistent agree {sum(trace_agree)/n:.0%}")
    print(f"  euphemism index MAE    {sum(ei_err)/n:.2f}")
    if pgold:
        print(f"  pope letters           {sum(g == p for g, p in zip(pgold, ppred))}/{len(pgold)} category agree")
    conf = Counter(zip(gold, pred))
    print("\nConfusion (rows = your label, cols = judge):")
    short = [c[:5] for c in CATEGORIES]
    print(" " * 13 + " ".join(f"{s:>5s}" for s in short))
    for g in CATEGORIES:
        print(f"{g:12s} " + " ".join(f"{conf.get((g, p), 0):5d}" for p in CATEGORIES))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
