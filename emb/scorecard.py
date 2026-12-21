"""Validate a complete, paired LIBERO short-suite panel before reporting scores."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .libero_split import source_id, split
from .observations import TRACKS

SUITES = ("libero_goal", "libero_object", "libero_spatial")
REFERENCE = Path(__file__).resolve().parents[1] / "docs/physics/protocol/smolvla.jsonl"


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def roster(panel):
    return {
        (s, i, e)
        for s in SUITES
        for i in range(10)
        for e in (range(3) if panel == "test" else [0])
        if panel == "diagnostic" or split(s, i) == "test"
    }


def check(row, protocol="libero-v1"):
    n = row["steps"]
    first = row["first_success_step"]
    success = row["ever_success"]
    if (
        row["protocol"] != protocol
        or row["budget"] != 280
        or type(row["policy_seed"]) is not int
        or row["policy_seed"] != 0
        or any(
            type(row[k]) is not int
            for k in (
                "episode",
                "task",
                "samples",
                "clipped_steps",
                "warnings",
                "settling_steps",
                "queries",
            )
        )
        or not 0 <= row["clipped_steps"] <= max(0, n - 10)
        or row["track"] not in TRACKS
        or not isinstance(row["policy"], str)
        or not row["policy"].strip()
        or type(row["hardware"]) is not bool
        or type(row["passive"]) is not bool
        or row["source"] != source_id(row["suite"], row["task"])
        or row["split"] != split(row["suite"], row["task"])
        or type(n) is not int
        or not 0 <= n <= 280
        or row["samples"] != 25 * n
        or row["settling_steps"] != min(n, 10)
        or success is not (first is not None)
        or (success and (type(first) is not int or first != n or n <= 10))
        or row["passive"] != (n <= 10)
        or (not success and n != 280 and not row["passive"])
        or not max(0, n - 10) <= row["queries"] * 10 <= max(0, n - 10) * 10
        or not all(
            re.fullmatch("[0-9a-f]{64}", row[k])
            for k in ("initial_sha256", "actions_sha256", "inputs_sha256")
        )
        or not all(
            np.isfinite(row[k]) and row[k] >= 0
            for k in ("peak_depth_mm", "pair_N", "warnings")
        )
    ):
        raise ValueError("Inconsistent policy trace")


def summarize(rows, panel, reference, *, protocol="libero-v1"):
    if protocol not in ("libero-v1", "libero-support-v2"):
        raise ValueError("Unknown protocol")
    if protocol == "libero-support-v2" and panel != "test":
        raise ValueError("Only the test panel has frozen v2 starts")
    required = roster(panel)
    index = {}
    for r in rows:
        key = r["suite"], r["task"], r["episode"]
        if key not in required:
            raise ValueError("Unexpected episode")
        check(r, protocol)
        key = (*key, r["hardware"])
        if key in index:
            raise ValueError("Duplicate episode")
        if r["initial_sha256"] != reference[key[:3]]:
            raise ValueError("Different initial state")
        index[key] = r
    if len(index) != 2 * len(required):
        raise ValueError("Incomplete panel")
    if len({(r["policy"], r["track"]) for r in rows}) != 1:
        raise ValueError("Mixed policies or tracks")
    groups = {}
    for hw, name in [(False, "baseline"), (True, "hardware")]:
        selected = [r for r in rows if r["hardware"] == hw]
        counts = {}
        passed = 0
        for r in selected:
            ok = bool(r["ever_success"] and not r["warnings"] and not r["passive"])
            counts.setdefault(r["source"], []).append(int(ok))
            passed += int(ok and r["peak_depth_mm"] <= 5 and r["pair_N"] <= 500)
        by_task = {key: float(np.mean(counts[key])) for key in sorted(counts)}
        v = list(by_task.values())
        boots = np.random.default_rng(0).choice(v, (10000, len(v))).mean(axis=1)
        groups[name] = {
            "episodes": len(selected),
            "ever": sum(map(sum, counts.values())),
            "screened_ever": passed,
            "passive": sum(r["passive"] for r in selected),
            "task_macro": float(np.mean(v)),
            "task_bootstrap_95": np.quantile(boots, [0.025, 0.975]).tolist(),
            "by_task": by_task,
        }
    return {
        "protocol": protocol,
        "panel": panel,
        "policy": rows[0]["policy"],
        "track": rows[0]["track"],
        "groups": groups,
    }


def references(rows):
    ref = {}
    for r in rows:
        k = (r["suite"], r["task"], r["episode"])
        if ref.setdefault(k, r["initial_sha256"]) != r["initial_sha256"]:
            raise ValueError("Reference changed")
    return ref


def frozen(support_v2):
    if not support_v2:
        return references(read(REFERENCE))
    records = read(REFERENCE.parent.parent / "revision/support-starts.jsonl")
    start = references(records)
    if len(start) != len(records) or set(start) != roster("test"):
        raise ValueError("Incomplete v2 reference")
    original = frozen(False)
    if any(
        x["original_sha256"] != original[x["suite"], x["task"], x["episode"]]
        for x in records
    ):
        raise ValueError("Unpaired v1 start")
    return start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--panel", choices=["test", "diagnostic"], default="test")
    p.add_argument("--support-v2", action="store_true")
    args = p.parse_args()
    rows = [row for f in args.runs for row in read(f)]
    print(
        json.dumps(
            summarize(
                rows,
                args.panel,
                frozen(args.support_v2),
                protocol="libero-support-v2" if args.support_v2 else "libero-v1",
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
