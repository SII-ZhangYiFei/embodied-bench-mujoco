"""Rebuild the LP50 release table or aggregate it without a simulator or weights."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from physics.scale_panel import MODELS, PROFILES, VERSION, Job, sizes
from physics.scale_report import cohort, digest, load, score, validate_resets

DOCS = Path(__file__).resolve().parents[1] / "docs/physics/scale"
FIELDS = (
    "status",
    "steps",
    "entry_mm",
    "peak_depth_mm",
    "pair_N",
    "point_N",
    "literal_initial_failed",
)
KEY = ("model", "suite", "task", "profile")


def identity(r):
    return tuple(r[k] for k in KEY)


def trace_hash(records):
    buf = json.dumps(
        records, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(buf).hexdigest()


def merge(r, p):
    if identity(r) != identity(p) or any(
        r.get(k) != p.get(k)
        for k in ("episode", "initial_sha256", "actions_sha256", "status")
    ):
        raise ValueError("Unpaired dynamics check")
    if "steps" in r:
        v = p["point_N"]
        if (
            not 0 <= p["over_500N_samples"] <= r["samples"]
            or bool(p["over_500N_samples"]) != (v > 500)
            or (v and not 1 <= p["sample"] <= r["samples"])
        ):
            raise ValueError("Invalid point trace")
    elif p["point_N"] is not None:
        raise ValueError("Unexpected point at reset")
    values = {**r, "point_N": p["point_N"]}
    return [values.get(k) for k in FIELDS]


def build(root, points):
    expected = cohort("all")
    rows = load(root, expected, verify=True)
    score(rows, expected)
    validate_resets(rows, DOCS / "reset-v3.jsonl")
    index = {}
    with points.open() as stream:
        for line in stream:
            point = json.loads(line)
            key = identity(point), point["episode"]
            if key in index:
                raise ValueError("Repeated contact record")
            index[key] = point
    if len(index) != len(rows):
        raise ValueError("Incomplete contact records")
    groups = defaultdict(list)
    for r in rows:
        groups[identity(r)].append(r)
    for key, records in sorted(groups.items()):
        if any(r["width"] != 8 for r in records) or [
            r["episode"] for r in records
        ] != list(range(50)):
            raise ValueError("Unexpected campaign width or order")
        paired = [index[key, i] for i in range(50)]
        poses = {r["initial_sha256"] for r in records if r["status"] != "rejected"}
        yield {
            **dict(zip(KEY, key, strict=True)),
            "trace_sha256": trace_hash(records),
            "points_sha256": trace_hash(paired),
            "distinct_accepted_poses": len(poses),
            "episodes": [merge(r, p) for r, p in zip(records, paired, strict=True)],
        }


def metrics(job, values):
    status, n, entry, depth, pair, point, literal = values
    c = Counter(attempts=1)
    if status not in (
        "rejected",
        "passive_reset",
        "passive_settle",
        "success",
        "timeout",
    ):
        raise ValueError("Unknown outcome")
    c[status] = 1
    if status in ("rejected", "passive_reset"):
        if any(x is not None for x in values[1:]) or (
            status == "rejected" and job.profile == "original"
        ):
            raise ValueError("Invalid reset")
        return c
    if (
        type(n) is not int
        or not 0 < n <= job.budget
        or (n <= 10) != (status == "passive_settle")
        or (status == "timeout" and n != job.budget)
        or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0
            for x in (entry, depth, pair, point)
        )
        or entry > depth
        or (job.profile == "original" and literal is not None)
        or (job.profile == "reference" and (type(literal) is not int or literal < 0))
    ):
        raise ValueError("Invalid episode")
    c["steps"] = n
    c["queries"] = (max(0, n - 10) + 4) // 5
    c["rollouts"] = int(status in ("success", "timeout"))
    c["entry_over_5mm"] = int(entry > 5)
    c["over_5mm"] = int(depth > 5)
    c["over_500N"] = int(pair > 500)
    c["point_over_500N"] = int(point > 500)
    c["any_main_flag"] = int(depth > 5 or pair > 500)
    ok = status == "success" and depth <= 5 and pair <= 500
    c["screened"] = int(ok)
    c["screened_point"] = int(ok and point <= 500)
    if job.profile == "reference":
        c["literal_failures"] = int(literal > 0)
        c["screened_literal"] = int(ok and not literal)
    return c


def summarize(records, by="family"):
    expected = {
        (m, s, t, p)
        for m in MODELS
        for s, n in sizes().items()
        for t in range(n)
        for p in PROFILES
    }
    totals = defaultdict(Counter)
    refs = {
        (r["suite"], r["task"]): r
        for r in map(json.loads, (DOCS / "reset-v3.jsonl").read_text().splitlines())
    }
    for row in records:
        key = identity(row)
        m, s, t, p = key
        if (
            key not in expected
            or type(t) is not int
            or len(row["episodes"]) != 50
            or not digest(row["trace_sha256"])
            or not digest(row["points_sha256"])
        ):
            raise ValueError("Unexpected group or episode count")
        expected.remove(key)
        group = {
            "family": s.split("_")[0],
            "suite": s,
            "task": f"{s}/{t}",
            "total": "all",
            "panel": (
                "pro"
                if s.startswith("pro_")
                else "libero_90"
                if s == "libero_90"
                else "libero_40"
            ),
        }[by]
        counter = totals[m, group, p]
        for k in (
            "rollouts",
            "success",
            "rejected",
            "passive_reset",
            "passive_settle",
            "steps",
            "queries",
            "timeout",
            "screened",
            "screened_point",
            "over_5mm",
            "over_500N",
            "point_over_500N",
            "entry_over_5mm",
            "any_main_flag",
        ):
            counter.setdefault(k, 0)
        if p == "reference":
            counter.setdefault("literal_failures", 0)
            counter.setdefault("screened_literal", 0)
        ref = refs[s, t]
        rejects = 0
        for i, values in enumerate(row["episodes"]):
            c = metrics(Job(s, t, i, p), values)
            if p == "reference" and (
                bool(c["rejected"]) != (str(i) in ref["rejected"])
                or (
                    c["steps"]
                    and bool(c["literal_failures"])
                    != (i in ref["literal_failed_episodes"])
                )
            ):
                raise ValueError("Unexpected v3 preflight outcome")
            rejects += c["rejected"]
            counter.update(c)
        distinct = row["distinct_accepted_poses"]
        if (
            type(distinct) is not int
            or not int(rejects < 50) <= distinct <= 50 - rejects
            or (p == "reference" and distinct != ref["unique_accepted"])
        ):
            raise ValueError("Unexpected accepted pose count")
        counter["distinct_accepted_poses"] += distinct
    if expected:
        raise ValueError(f"Missing {len(expected)} task groups")
    return {
        "protocol": VERSION,
        "columns": FIELDS,
        "groups": [
            {"model": m, by: g, "profile": p, **dict(sorted(v.items()))}
            for (m, g, p), v in sorted(totals.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "table", type=Path, help="Compact JSONL to read, or new path with --build"
    )
    parser.add_argument("--build", type=Path, metavar="DB_DIR")
    parser.add_argument("--points", type=Path, help="Complete scale_points output")
    parser.add_argument(
        "--by", choices=("family", "suite", "panel", "task", "total"), default="family"
    )
    args = parser.parse_args()
    if bool(args.build) != bool(args.points):
        parser.error("Provide both --build and --points, or neither")
    if args.build:
        rows = list(build(args.build, args.points))
    else:
        rows = list(map(json.loads, args.table.read_text().splitlines()))
    result = summarize(rows, args.by)
    if args.build:
        with args.table.open("x") as out:
            for row in rows:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
