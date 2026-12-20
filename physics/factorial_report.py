"""Check pairing, summarize 2x2x2 outcome reversals, save compact per-task metrics."""

import argparse
import collections
import gzip
import json
from pathlib import Path

CELLS = ("bb", "mb", "fb", "rb", "br", "mr", "fr", "rr")
AXES = {
    "mass": [("bb", "mb"), ("fb", "rb"), ("br", "mr"), ("fr", "rr")],
    "friction": [("bb", "fb"), ("mb", "rb"), ("br", "fr"), ("mr", "rr")],
    "control": [("bb", "br"), ("mb", "mr"), ("fb", "fr"), ("rb", "rr")],
}


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        yield from map(json.loads, f)


def key(r):
    return (r["suite"], r["index"], r["episode"])


def join(full, split, primary):
    index = {key(row): row for row in split}
    tasks = {
        (key(r), r["profile"]): r for r in primary if r["origin"] == "recorded_xml"
    }
    seen = set()
    for r in full:
        k = key(r)
        if k in seen:
            raise ValueError("duplicate task episode")
        seen.add(k)
        t = index.pop(k)
        if t["action_sha256"] != r["action_sha256"] or r["source"] != t["source"]:
            raise ValueError(f"inputs differ {k}")
        row = {**r, **t}
        for c in CELLS:
            v = row[c]
            if v["initial_success"] or v["n"] != v["steps"] or v["n"] != row["bb"]["n"]:
                raise ValueError(f"incomplete {k}")
        for name, cell in (("baseline", "bb"), ("reference", "rr")):
            z = tasks[k, name]
            if z["action_sha256"] != r["action_sha256"] or any(
                z[a] != r[cell][a] for a in ["n", "first_success", "final_success"]
            ):
                raise ValueError(f"nonreproducible {k}")
        yield row
    if index:
        raise ValueError("unpaired experiment")


def symptom(r):
    if r["final_success"]:
        return "success"
    if r["first_success"] is not None:
        return "lost_after_success"
    objs = r["objects"].values()
    if not objs:
        return "no_recorded_lift"
    missed = [x for x in objs if x["replay_lift_mm"] < 0.25 * x["source_lift_mm"]]
    if any(not x["both_fingers"] for x in missed):
        return "little_lift_no_bilateral_sample"
    if missed:
        return "little_lift_after_bilateral_sample"
    return "lift_but_no_goal"


def matrix(rows, a, b):
    x = collections.Counter(
        (r[a]["final_success"], r[b]["final_success"]) for r in rows
    )
    return {
        "both": x[True, True],
        "lost": x[True, False],
        "gained": x[False, True],
        "neither": x[False, False],
    }


def summary(rows):
    profiles = {
        k: {
            "ever": sum(r[k]["first_success"] is not None for r in rows),
            "terminal": sum(r[k]["final_success"] for r in rows),
            "symptoms": dict(collections.Counter(symptom(r[k]) for r in rows)),
        }
        for k in CELLS
    }
    effects = {}
    for factor, pairs in AXES.items():
        contrasts = {f"{a}-{b}": matrix(rows, a, b) for a, b in pairs}
        effects[factor] = {
            "contrasts": contrasts,
            "mean_pp": round(
                100
                * sum(c["gained"] - c["lost"] for c in contrasts.values())
                / (len(rows) * len(pairs)),
                3,
            ),
        }
    loss = [
        r for r in rows if r["bb"]["final_success"] and not r["rr"]["final_success"]
    ]
    return {
        "tasks": len(rows),
        "pairs": matrix(rows, "bb", "rr"),
        "cells": profiles,
        "effects": effects,
        "methods": dict(
            collections.Counter(
                "".join(str(int(r[k]["final_success"])) for k in ("br", "rb"))
                for r in loss
            )
        ),
        "lost_symptoms": dict(collections.Counter(symptom(r["rr"]) for r in loss)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("combined", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("episodes", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = sorted(
        join(load(args.combined), load(args.split), load(args.episodes)), key=key
    )
    if len(rows) != 130 or any(r["episode"] != 0 for r in rows):
        raise ValueError("expect one demo_0 from each of 130 tasks")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cells.jsonl.gz").write_bytes(
        gzip.compress(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode(),
            mtime=0,
        )
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary(rows), indent=2) + "\n"
    )
