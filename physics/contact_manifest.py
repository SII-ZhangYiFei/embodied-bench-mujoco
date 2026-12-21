"""Validate exact control regressions before building the public evidence index."""

import argparse
import json
from pathlib import Path

from .contact_protocol import SEEDS

PROFILES = {
    (False, False): "original",
    (True, False): "hardware",
    (True, True): "repair_hardware",
}


def read(path):
    return list(map(json.loads, Path(path).read_text().splitlines()))


def key(row):
    return (row["task"], row["seed"], row["hardware"], row["repaired"])


def above(values):
    return any(
        values.get(name, {}).get("value", 0) > threshold
        for name, threshold in (
            ("point_normal_N", 500),
            ("pair_resultant_N", 500),
            ("depth_mm", 5),
        )
    )


def clean(row):
    return row["entry"].get("depth_mm", 0) <= 5 and not any(
        above(p) for p in row["phase_peaks"].values()
    )


def summary(rows):
    return {
        "episodes": len(rows),
        "ever": sum(t["ever"] for t in rows),
        "final": sum(t["final"] for t in rows),
        "clean_final": sum(t["final"] and clean(t) for t in rows),
        "entry_over_5mm": sum(t["entry"].get("depth_mm", 0) > 5 for t in rows),
        "first_flagged": sum(above(t["phase_peaks"]["first_substep"]) for t in rows),
        "later_flagged": sum(above(t["phase_peaks"]["later_substeps"]) for t in rows),
        "pair_over_500N": sum(t.get("pair_resultant_N", 0) > 500 for t in rows),
        "point_over_500N": sum(t.get("point_normal_N", 0) > 500 for t in rows),
        "depth_over_5mm": sum(t.get("depth_mm", 0) > 5 for t in rows),
    }


def build(rows, legacy):
    tasks = sorted({t["task"] for t in legacy})
    if len(tasks) != 50 or len(legacy) != 2700 or len({key(r) for r in legacy}) != 2700:
        raise ValueError("Expected complete historical table")
    profiles = {**{v: [] for v in PROFILES.values()}, "random": [], "neutral": []}
    for t in rows:
        if t["steps"] != 500 or t["samples"] != 2500 or t["suite"] != "metaworld":
            raise ValueError("Invalid time budget")
        if (t["first"] is not None) != t["ever"] or (t["final"] and not t["ever"]):
            raise ValueError("Inconsistent success")
        profile = PROFILES[t["hardware"], t["repaired"]]
        if t["policy"] != "scripted":
            if profile != "original" or t["policy"] not in ("random", "neutral"):
                raise ValueError("Unknown negative control")
            profile = t["policy"]
        profiles[profile].append(t)
    index = {}
    for p, group in profiles.items():
        seeds = SEEDS if p in PROFILES.values() else range(18)
        idx = {(r["task"], r["seed"]): r for r in group}
        if set(idx) != {(t, s) for t in tasks for s in seeds} or len(group) != len(idx):
            raise ValueError("Incomplete or duplicated profile")
        index[p] = idx
    for item in legacy:
        row = index[PROFILES[item["hardware"], item["repaired"]]][
            item["task"], item["seed"]
        ]
        if not item.items() <= row.items():
            raise ValueError(f"Historical divergence {key(item)}")
    result = []
    for task in tasks:
        for seed in SEEDS:
            poses = {
                idx[task, seed]["initial"]
                for p, idx in index.items()
                if p != "repair_hardware" and (task, seed) in idx
            }
            if len(poses) != 1:
                raise ValueError(f"Unpaired starts {task} {seed}")
        record = {"task": task, "profiles": {}}
        for p, idx in index.items():
            if p in PROFILES.values():
                values = [idx[task, s] for s in SEEDS]
                record["profiles"][p] = {
                    "ever": [r["seed"] for r in values if r["ever"]],
                    "final": [r["seed"] for r in values if r["final"]],
                    "clean_final": [
                        r["seed"] for r in values if r["final"] and clean(r)
                    ],
                }
            else:
                record[p + "_ever"] = [s for s in range(18) if idx[task, s]["ever"]]
        result.append(record)
    return {
        "scripted_seeds": SEEDS,
        "negative_seeds": list(range(18)),
        "legacy_records_matched": len(legacy),
        "summary": {p: summary(group) for p, group in profiles.items()},
        "task_counts": {
            p: {
                k: sum(bool(t["profiles"][p][k]) for t in result)
                for k in ("ever", "final", "clean_final")
            }
            for p in PROFILES.values()
        },
        "tasks": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    args = parser.parse_args()
    result = build(read(args.rows), read("docs/physics/calibration/native-mw.jsonl"))
    print(json.dumps(result, indent=2, allow_nan=False))
