"""Replay the frozen multiview estimates, with separate totals for newly covered scenes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from .dojo_demo import CACHE, PROFILES, require, sha
from .dojo_demo_cross import methods, run
from .dojo_demo_poses import PUSH, STACK
from .dojo_demo_report import encode, stats


def eligible(rec):
    decisions = list(methods(rec))
    require(len(decisions) == 1, "need independent RGB estimates")
    return decisions[0][1] is None


def grouped(recs):
    groups = {}
    for name, group in (("stack_blocks", STACK), ("push_T", PUSH)):
        rows = [r for r in recs if r["episode"] in group]
        current = {r["episode"] for r in rows if eligible(r)}
        previous = {r["episode"] for r in rows if r["head_eligible"]}
        groups[name] = {
            "head": len(previous),
            "multiview": len(current),
            "overlap": len(current & previous),
            "new": sorted(current - previous),
            "only_head": sorted(previous - current),
            "union": len(current | previous),
        }
    return groups


def job(args):
    root, rec = args
    if eligible(rec):
        rows = run((root, rec))
    else:
        rows = [{"episode": rec["episode"], "skipped": next(iter(methods(rec)))[1]}]
    for row in rows:
        row["task"] = "stack_blocks" if rec["episode"] in STACK else "push_T"
        row["method"] = "multiview_rgb"
        row["head_eligible"] = rec["head_eligible"]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--estimates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2, choices=range(1, 4))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    digest = sha(args.estimates)
    recs = list(map(json.loads, args.estimates.read_text().splitlines()))
    require(
        len(recs) == 200 and {r["episode"] for r in recs} == set(STACK) | set(PUSH),
        "coverage",
    )
    summary = {"estimates_sha256": digest, "coverage": grouped(recs), "results": []}
    recs.sort(key=lambda r: (r.get("size_mm", 0), r["episode"]))
    working = args.out / "progress.jsonl"
    rows = []
    with (
        working.open("x") as log,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for batch in pool.map(job, ((args.root, r) for r in recs)):
            for r in batch:
                print(
                    json.dumps(r, separators=(",", ":"), allow_nan=False),
                    file=log,
                    flush=True,
                )
                rows.append(r)
    require(digest == sha(args.estimates), "estimates changed during experiment")
    for task, p, c, subset in product(
        ("push_T", "stack_blocks"), PROFILES, PROFILES, ("all", "new")
    ):
        selection = [
            r
            for r in rows
            if r["task"] == task
            and r.get("physics") == p
            and r.get("control") == c
            and (subset == "all" or not r["head_eligible"])
        ]
        summary["results"].append(
            {
                "task": task,
                "physics": p,
                "control": c,
                "subset": subset,
                **stats(selection),
            }
        )
    rows.sort(key=lambda r: (r["episode"], r.get("physics", ""), r.get("control", "")))
    (args.out / "replays.jsonl.gz").write_bytes(encode(rows))
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    working.unlink()
    print(json.dumps(summary["coverage"]))


if __name__ == "__main__":
    main()
