"""Aggregate paired household tests. Fail closed on missing trials or mismatched starts."""

import argparse
import json
from collections import Counter
from pathlib import Path


def collect(paths):
    latest = {}
    for p in paths:
        for r in map(json.loads, p.read_text().splitlines()):
            latest[r["task"], r["profile"]] = r
    return [latest[k] for k in sorted(latest)]


def summarize(rows, previous):
    def tasks(data):
        return {r["task"] for r in data if r["scored"]}

    summary = {}
    configs = set()
    for profile in ["baseline", "reference"]:
        group = [r for r in rows if r["profile"] == profile]
        initial = [r for r in previous if r["profile"] == profile]
        if len(group) != len(initial) or {r["task"] for r in group} != {
            r["task"] for r in initial
        }:
            raise ValueError("different universe")
        if not all(r["ok"] for r in group):
            raise ValueError("execution errors")
        if any(
            r["scored"] != (r["initial"] is not None and r["terminal"] is not None)
            for r in group
        ):
            raise ValueError("invalid success status")
        configs.update(
            (r["steps"], r["seed"], r["size"], r["extra_tools"]) for r in group
        )
        before = tasks(initial)
        after = tasks(group)
        summary[profile] = {
            "total": len(group),
            "scored": len(after),
            "previously_scored": len(before),
            "newly_scored": len(after - before),
            "no_longer_scored": sorted(before - after),
            "unscored": [r["task"] for r in group if not r["scored"]],
            "initial_success": [r["task"] for r in group if r["initial"]],
            "passive_success": [r["task"] for r in group if r["passive_success"]],
            "terminal_success": [r["task"] for r in group if r["terminal"]],
            "max_depth_mm": max(r["peak_mm"] for r in group),
            "mismatch": [r["task"] for r in group if r["mismatch"]],
            "over_5mm": [r["task"] for r in group if r["peak_mm"] > 5],
            "goal_gaps": dict(Counter(k for r in group for k in r["goal_gaps"])),
            "initial_gaps": dict(Counter(k for r in group for k in r["init_gaps"])),
            "checked_initial_facts": sum(
                r["initial_predicates_checked"] for r in group
            ),
        }
    if len(configs) != 1:
        raise ValueError("different configurations")
    if any(
        (a["task"], a["reset_sha256"], a["scored"])
        != (b["task"], b["reset_sha256"], b["scored"])
        for a, b in zip(rows[::2], rows[1::2], strict=True)
    ):
        raise ValueError("different initial states")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("logs", nargs="+", type=Path)
    a = p.parse_args()
    rows = collect(a.logs)
    summary = summarize(rows, collect([a.previous]))
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "bddl.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    )
    (a.out / "bddl-report.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
