"""Verify complete paired results and build sorted, compressed audit records."""

import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from .dojo_demo import (
    CACHE,
    PROFILES,
    REV,
    TASKS,
    metadata,
    path,
    read,
    require,
    sha,
    vector,
)
from .dojo_demo_cross import methods


def encode(rows):
    payload = "".join(
        json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
        for r in rows
    )
    return gzip.compress(payload.encode(), mtime=0)


def records(paths):
    return [r for p in paths for r in map(json.loads, p.read_text().splitlines())]


def stats(rows):
    ok = [x for x in rows if not x.get("error") and x["source_frames"] == x["steps"]]
    out = {
        "attempted": len(rows),
        "complete": len(ok),
        "errors": len(rows) - len(ok),
        "warnings": sum(bool(r["warnings"]) for r in ok),
        "steps": sum(r["steps"] for r in ok),
        "over_horizon": sum(r["steps"] > r["horizon"] for r in ok),
        "success_final": sum(r["success_final"] for r in ok),
        "success_any": sum(r["success_any"] for r in ok),
        "first_after_horizon": sum(
            (r["first_success"] or 0) > r["horizon"] for r in ok
        ),
        "partial_only": sum(0 < r["score"] < 100 for r in ok),
        "not_home": sum(not r["home"] for r in ok),
        "support_failed": sum(r["support_failed"] for r in ok),
        "time_mismatch": sum(abs(r["elapsed_s"] - r["steps"] / 25) > 1e-5 for r in ok),
    }
    for field in ("arm_rmse_rad", "grip_rmse_frac", "max_depth_m"):
        for percentile in (50, 95):
            out[f"{field}_p{percentile}"] = (
                round(float(np.percentile([r[field] for r in ok], percentile)), 9)
                if ok
                else None
            )
    return out


def paired(rows, expected):
    keys = [(r["episode"], r["physics"]) for r in rows]
    require(len(keys) == len(set(keys)), "duplicate result")
    require(set(keys) == set(product(expected, PROFILES)), "missing or unexpected run")
    by_key = dict(zip(keys, rows, strict=True))
    for i in expected:
        a, b = [by_key[i, p] for p in PROFILES]
        require(a["task"] == b["task"], "task mismatch")
        if "error" in a or "error" in b:
            continue
        for field in (
            "layout_sha256",
            "layout",
            "source_sha256",
            "source_frames",
            "action_first",
            "action_last",
            "mujoco",
        ):
            require(a[field] == b[field], f"{field} mismatch in episode {i}")
        require(a["layout"] == 0, "not layout zero")
    return by_key


def source_manifest(root, out):
    names, _tasks, episodes = metadata(root)
    rows = []
    for i in sorted(episodes):
        task = names[i // 100]
        if task not in TASKS:
            continue
        obs, a = read(root, i)
        rows.append(
            {
                "episode": i,
                "task": task,
                "task_index": i // 100,
                "source_sha256": sha(path(root, i)),
                "source_frames": len(a),
                "initial_state": vector(obs[0]),
                "next_state_max_abs": float(abs(a[:-1] - obs[1:]).max()),
                "arm_min_rad": float(a.reshape(-1, 7)[:, :6].min()),
                "arm_max_rad": float(a.reshape(-1, 7)[:, :6].max()),
                "grip_min": float(a[:, [6, 13]].min()),
                "grip_max": float(a[:, [6, 13]].max()),
                "motion_rad": vector(
                    np.max(np.ptp(a.reshape(-1, 2, 7)[:, :, :6], axis=0), axis=1)
                ),
            }
        )
    (out / "sources.jsonl.gz").write_bytes(encode(rows))
    print(
        "Sources",
        len(rows),
        "frames",
        sum(r["source_frames"] for r in rows),
        "max shift",
        max(r["next_state_max_abs"] for r in rows),
    )


def primary(root, paths, out):
    names, _, episodes = metadata(root)
    expected = [i for i in sorted(episodes) if names[i // 100] in TASKS]
    rows = records(paths)
    pairs = paired(rows, expected)
    for i in expected:
        for p in PROFILES:
            r = pairs[i, p]
            require(r["task"] == names[i // 100], "unexpected task")
            if "error" in r:
                continue
            require(
                r["source_frames"] == episodes[i]["length"]
                and r["source_sha256"] == sha(path(root, i)),
                "source data mismatch",
            )
    rows.sort(key=lambda r: (r["episode"], r["physics"]))
    (out / "replays.jsonl.gz").write_bytes(encode(rows))
    by_task = []
    for task, p in product(sorted(set(names) & TASKS.keys()), PROFILES):
        by_task.append(
            {
                "task": task,
                "physics": p,
                **stats([r for r in rows if r["task"] == task and r["physics"] == p]),
            }
        )
    with (out / "tasks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=by_task[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(by_task)
    ok = [r for r in rows if r["physics"] == "baseline" and "error" not in r]
    summary = {
        "revision": REV,
        "layout": 0,
        "paired_sources": len(expected),
        "motion_gt_1mrad": dict(
            Counter(
                "both"
                if min(r["left_motion_rad"], r["right_motion_rad"]) > 0.001
                else "left"
                if r["left_motion_rad"] > 0.001
                else "right"
                if r["right_motion_rad"] > 0.001
                else "neither"
                for r in ok
            )
        ),
        "max_initial_abs": max(r["initial_state_max_abs"] for r in ok),
        "initial_abs_gt_1e_6": sum(r["initial_state_max_abs"] > 1e-6 for r in ok),
        "next_state_max_abs": max(r["next_state_max_abs"] for r in ok),
        "gripper_outside_0_1": sum(r["gripper_outside_0_1"] for r in ok),
        "terminal_pairs": dict(
            Counter(
                "_".join(str(int(pairs[i, p]["success_final"])) for p in PROFILES)
                for i in expected
                if all("error" not in pairs[i, p] for p in PROFILES)
            )
        ),
    }
    for p in PROFILES:
        summary[p] = stats([r for r in rows if r["physics"] == p])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def cross(paths, out):
    expected = set()
    for r in records([out / "estimates.jsonl", out / "rgb.jsonl"]):
        for method, skip in methods(r):
            if skip:
                expected.add((method, r["episode"], "", "", skip))
            else:
                for p, c in product(PROFILES, repeat=2):
                    expected.add((method, r["episode"], p, c, None))
    rows = records(paths)

    def key(r):
        return (
            r["method"],
            r["episode"],
            r.get("physics", ""),
            r.get("control", ""),
            r.get("skipped"),
        )

    require(
        len(rows) == len(expected) and set(map(key, rows)) == expected,
        "missing, duplicate or unexpected factorial result",
    )
    rows.sort(key=key)
    (out / "cross.jsonl.gz").write_bytes(encode(rows))
    result = []
    for method, p, c in product(
        sorted({r["method"] for r in rows}), PROFILES, PROFILES
    ):
        s = [
            r
            for r in rows
            if r["method"] == method and r.get("physics") == p and r.get("control") == c
        ]
        result.append({"method": method, "physics": p, "control": c, **stats(s)})
    with (out / "cross.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print("Cross", len(rows), "skips", sum("skipped" in r for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", action="store_true")
    ap.add_argument("--replays", type=Path, nargs="+")
    ap.add_argument("--cross", type=Path, nargs="+")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sources:
        source_manifest(args.root, args.out)
    if args.replays:
        primary(args.root, args.replays, args.out)
    if args.cross:
        cross(args.cross, args.out)


if __name__ == "__main__":
    main()
