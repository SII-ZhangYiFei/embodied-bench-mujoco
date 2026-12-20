"""Validate full paired coverage and report the relation between loss and replay drift."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .factorial_report import load
from .libero_demo_report import paired

TOTALS = {"libero": 6500, "plus": 10030, "pro": 480}
INPUTS = (
    "source_path",
    "n",
    "action_sha256",
    "model_sha256",
    "state_sha256",
    "restored_sha256",
    "origin",
    "category",
    "target",
)


def groups(path):
    data = defaultdict(list)
    original = {}
    for a, b in paired(load(path)):
        for k in INPUTS:
            if not a[k] or a[k] != b[k]:
                raise ValueError((a["suite"], a["index"], k))
        for r in (a, b):
            if (
                r["steps"] != r["n"]
                or r["solver_warning"] is not None
                or r["final_success"] is None
            ):
                raise ValueError(("incomplete", r["suite"], r["index"], r["episode"]))
            if r["final_success"] and not r["ever_success"]:
                raise ValueError("inconsistent terminal result")
        family = a["suite"].split("_")[0]
        if family == "libero":
            key = a["source_path"], a["episode"]
            if key in original or a["origin"] != "recorded_xml":
                raise ValueError(("duplicate or transferred source", key))
            original[key] = a
        elif a["episode"] != 0:
            raise ValueError("expected demo_0 transfer")
        for axis, name in (
            ("total", "all"),
            ("category", a["category"]),
            ("origin", a["origin"]),
            ("suite", a["suite"]),
        ):
            data[family, axis, name].append((a, b))

    for family, count in TOTALS.items():
        if len(data[family, "total", "all"]) != count:
            raise ValueError(("incomplete family", family))
    if len({p for p, _ in original}) != 130 or {j for _, j in original} != set(
        range(50)
    ):
        raise ValueError("need 130 recordings x 50 episodes")
    for family in ("pro", "plus"):
        for r, _ in data[family, "total", "all"]:
            source = original[r["source_path"], 0]
            for k in ("action_sha256", "state_sha256", "model_sha256", "n"):
                if r[k] != source[k]:
                    raise ValueError(("wrong transfer", k, r["suite"], r["index"]))
    return data


def results(key, pairs):
    family, axis, name = key
    result = {
        "family": family,
        "axis": axis,
        "group": name,
        "pairs": len(pairs),
        "source_episodes": len({(a["source_path"], a["episode"]) for a, b in pairs}),
        "steps_per_profile": sum(a["steps"] for a, b in pairs),
    }
    for index, label in enumerate(("b", "r")):
        rows = [pair[index] for pair in pairs]
        for k in ("initial_success", "ever_success", "final_success", "early_timeout"):
            result[label + "_" + k] = sum(bool(r[k]) for r in rows)
        result[label + "_never"] = sum(not r["ever_success"] for r in rows)
        result[label + "_lost_after_success"] = sum(
            r["ever_success"] and not r["final_success"] for r in rows
        )
        result[label + "_peak_over_5mm"] = sum(r["peak_control_mm"] > 5 for r in rows)
        result[label + "_arm_error_max_median_rad"] = round(
            float(np.median([r["arm_error_max_rad"] for r in rows])), 6
        )
    for x, y, label in [
        (1, 1, "both"),
        (1, 0, "lost"),
        (0, 1, "gained"),
        (0, 0, "neither"),
    ]:
        result[label] = sum(
            a["final_success"] == x and b["final_success"] == y for a, b in pairs
        )
    result["lost_after_r_success"] = sum(
        a["final_success"] and b["ever_success"] and not b["final_success"]
        for a, b in pairs
    )
    result["delta_pp"] = round(
        100 * (result["gained"] - result["lost"]) / len(pairs), 3
    )
    return result


def write(folder):
    data = groups(folder / "episodes.jsonl.gz")
    with (folder / "outcomes.csv").open("w", newline="") as f:
        writer = None
        for k, v in sorted(data.items()):
            row = results(k, v)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            if k[1] == "total":
                print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    write(p.parse_args().folder)
