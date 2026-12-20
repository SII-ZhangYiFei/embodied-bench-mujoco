"""Pair archived LIBERO transfer runs by task, demonstration and start state."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "docs/physics/libero-support"
LIMITS = {"point_normal_N": 500, "pair_resultant_N": 500, "depth_mm": 5}


def key(r):
    return (r["suite"], r["task"], r["episode"])


def read(paths):
    rows = {}
    for path in paths:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
            for r in map(json.loads, f):
                if key(r) in rows:
                    raise ValueError(f"Duplicate episode {key(r)}")
                rows[key(r)] = r
    return rows


def validate(rows):
    previous = read([ROOT / "firm.jsonl.gz"])
    starts = read([ROOT / "reachability.jsonl.gz"])
    if set(rows) != set(previous) or len(rows) != 668:
        raise ValueError("Expected the full 668-case cohort")
    for k, r in rows.items():
        s = starts[k]
        prev = previous[k]["baseline"]
        if (
            r["steps"] != s["transfer"]["n"]
            or r["action_sha256"] != s["transfer"]["action_sha256"]
            or r["accepted"] != s["accepted"]
        ):
            raise ValueError(f"Changed trace or strict reset label: {k}")
        for mode in ("baseline", "guarded"):
            x = r[mode]
            reject = x["rejected"]
            if x["start"] != prev["start"]:
                raise ValueError(f"Changed starting state: {k}")
            if reject and (mode == "baseline" or not reject["rejected"] or x["final"]):
                raise ValueError(f"Invalid rejection: {k}")
            n = reject["step"] - 1 if reject else r["steps"]
            if (
                x["samples"] != 25 * n
                or (x["final"] and not x["first"])
                or (reject and n >= r["steps"])
                or not 0 < n <= r["steps"]
                or (x["first"] is not None and not 0 < x["first"] <= n)
            ):
                raise ValueError(f"Incomplete replay: {k}")
            for attr, limit in LIMITS.items():
                peak = x["peaks"][attr]
                if not (
                    0 < peak["sample"] <= x["samples"]
                    and np.isclose(peak["step_end_s"], peak["sample"] * 0.002)
                    and 0 <= peak["value"] < float("inf")
                    and 0 <= x["above"][attr] <= x["samples"]
                    and bool(x["above"][attr]) == (peak["value"] > limit)
                ):
                    raise ValueError(f"Inconsistent {attr} peak: {k}")
        if any(r["baseline"][t] != prev[t] for t in ("first", "final")):
            raise ValueError(f"Changed baseline outcome: {k}")
        for old, new in (("mm", "depth_mm"), ("N", "point_normal_N")):
            if not np.isclose(
                prev[old], r["baseline"]["peaks"][new]["value"], atol=1e-7, rtol=1e-9
            ):
                raise ValueError(f"Changed baseline {old}: {k}")


def stats(items):
    scores = {}
    for mode in ("baseline", "guarded"):
        states = [i[mode] for i in items]
        scores[mode] = {
            "samples": sum(x["samples"] for x in states),
            "rejected": sum(bool(x["rejected"]) for x in states),
            "first": sum(bool(x["first"]) for x in states),
            "final": sum(x["final"] for x in states),
            "final_without_excursion": sum(
                x["final"] and not any(x["above"].values()) for x in states
            ),
            "incomplete_goal": sum(
                not x["final"] and not x["rejected"] for x in states
            ),
            "any_excursion": sum(any(x["above"].values()) for x in states),
        }
        for metric in LIMITS:
            peaks = [x["peaks"][metric]["value"] for x in states]
            scores[mode][metric] = {
                "episodes_above": sum(x["above"][metric] > 0 for x in states),
                "samples_above": sum(x["above"][metric] for x in states),
                "median": float(np.median(peaks)),
                "p95": float(np.percentile(peaks, 95)),
                "max": max(peaks),
            }
    return {
        "episodes": len(items),
        "separate_strict_reset_rejections": sum(not i["accepted"] for i in items),
        "both_rejected": sum(
            not i["accepted"] and bool(i["guarded"]["rejected"]) for i in items
        ),
        "gained": sum(
            i["guarded"]["final"] and not i["baseline"]["final"] for i in items
        ),
        "lost": sum(
            i["baseline"]["final"] and not i["guarded"]["final"] for i in items
        ),
        **scores,
    }


def summary(rows):
    validate(rows)
    items = list(rows.values())
    return {
        "all": stats(items),
        **{
            family: stats([i for i in items if i["suite"].startswith(family + "_")])
            for family in ("libero", "pro", "plus")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", nargs="+", type=Path, required=True)
    p.add_argument("--guarded", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    base = read(args.baseline)
    pair = read(args.guarded)
    if base.keys() != pair.keys():
        raise ValueError("Unpaired episodes")
    for k, r in pair.items():
        if any(r[a] != base[k][a] for a in ("accepted", "action_sha256", "steps")):
            raise ValueError(f"Mismatch {k}")
        r["baseline"] = base[k]["baseline"]
    report = summary(pair)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    raw = "".join(json.dumps(pair[k], allow_nan=False) + "\n" for k in sorted(pair))
    (args.out / "replay.jsonl.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
