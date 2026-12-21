"""Verify the full support experiment and compare common resets."""

import json
from argparse import ArgumentParser
from pathlib import Path

from emb import mw_panel as mw
from emb.scorecard import read
from physics.mw_scale import jobs

RANDOM = ("original", "fixture", "tabletop")
OTHER = ("old", "wood", "support", "probe")
FIELDS = ("task", "seed", "policy", "track", "split", "profile")
FINGERPRINTS = ("initial_sha256", "rollout_sha256")
MEASURES = ("first", "ever", "final", "action_sha256", "depth_mm", "pair_N", "point_N")


def ordered(data, names):
    """Reject duplicate, incomplete or re-ordered panels, including failed episodes."""
    expected = [j for name in names for j in jobs(name)]
    if [tuple(r[k] for k in FIELDS) for r in data] != expected:
        raise ValueError("Unexpected episode roster")
    return data


def key(row):
    return row["task"], row["seed"]


def verify(random20, other):
    old = [
        r for r in read(mw.REVISION / "mw-fixture.jsonl") if r["profile"] == "fixture"
    ]
    fixture = {
        key(r): r for r in [*old, *random20, *other] if r["profile"] == "fixture"
    }
    if len(fixture) != 1872 + 1000 + 200:
        raise ValueError("Unpaired fixture records")
    memo = set()
    for r in fixture.values():
        fingerprint = (r["task"], r["initial_sha256"])
        if fingerprint in memo:
            raise ValueError("Repeated layout for one task")
        memo.add(fingerprint)
    for r in [*random20, *other]:
        ref = fixture[key(r)]
        if r["profile"] == "original":
            ref = {**ref, "rollout_sha256": ref["initial_sha256"]}
        if not all(r[k] == ref[k] for k in FINGERPRINTS):
            raise ValueError("Changed initial state")
        if (
            r["profile"] == "tabletop"
            and r["task"] != "pick-place-v3"
            and not all(r[k] == ref[k] for k in MEASURES)
        ):
            raise ValueError("Unrelated task changed")
        if not (
            r["steps"] == 500
            and r["samples"] == 2500
            and r["warnings"] == 0
            and all(0 <= r[k] < float("inf") for k in ("depth_mm", "pair_N", "point_N"))
            and r["ever"] == (r["first"] is not None)
            and (not r["final"] or r["ever"])
        ):
            raise ValueError("Incomplete or invalid audit")
        if "peaks" in r:
            peaks = r["peaks"]
            if (
                r["point_N"] != peaks.get("point_normal_N", {}).get("value", 0)
                or r["pair_N"] != peaks.get("pair_resultant_N", {}).get("value", 0)
                or r["depth_mm"]
                != max(
                    r["entry"].get("depth_mm", 0),
                    peaks.get("depth_mm", {}).get("value", 0),
                )
            ):
                raise ValueError("Contact summaries disagree")
    return fixture


def summary(rows):
    force = [max(x["point_N"], x["pair_N"]) for x in rows]
    depth = [x["depth_mm"] for x in rows]
    return {
        "n": len(rows),
        "ever": sum(x["ever"] for x in rows),
        "final": sum(x["final"] for x in rows),
        "screened_ever": sum(
            x["ever"] and f <= 500 and d <= 5
            for x, f, d in zip(rows, force, depth, strict=True)
        ),
        "over_5mm": sum(d > 5 for d in depth),
        "over_500N": sum(f > 500 for f in force),
        "force_N": max(force),
        "depth_mm": max(depth),
    }


def report(random20, other):
    ordered(random20, RANDOM)
    ordered(other, OTHER)
    fixture = verify(random20, other)
    old = [r for r in other if r["profile"] == "tabletop" and r["split"] != "probe"]
    rs = {
        "old": {
            "fixture": summary([fixture[key(x)] for x in old]),
            "tabletop": summary(old),
        },
        "random20": {
            name: summary([x for x in random20 if x["profile"] == name])
            for name in RANDOM
        },
    }
    for task in ("pick-place-v3", "coffee-button-v3"):
        for stage in ("old", "random20", "probe"):
            group = [
                r
                for r in [*random20, *other]
                if r["task"] == task
                and r["profile"] not in ("fixture", "original")
                and (r["profile"] != "tabletop" or task == "pick-place-v3")
                and (r["split"] if r["split"] in ("random20", "probe") else "old")
                == stage
            ]
            group.extend(fixture[k] for k in sorted({key(x) for x in group}))
            rs.setdefault(task, {})[stage] = {
                name: summary([x for x in group if x["profile"] == name])
                for name in sorted({x["profile"] for x in group})
            }
    return rs


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--inputs",
        type=Path,
        help="Verify and merge a fresh run into the same directory",
    )
    args = p.parse_args()
    if args.inputs:
        batches = [
            [r for group in names for r in read(args.inputs / (group + ".jsonl"))]
            for names in (RANDOM, OTHER)
        ]
        result = report(*batches)
        for name, rows in zip(("mw-random20", "mw-replay"), batches, strict=True):
            with (args.inputs / (name + ".jsonl")).open("x") as f:
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=f)
    else:
        result = report(
            read(mw.SCALE / "mw-random20.jsonl"), read(mw.SCALE / "mw-replay.jsonl")
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
