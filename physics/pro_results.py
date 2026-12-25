"""Validate and compare Pro v4, LP50 original, and LP50 reference on the same IDs."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from physics.pro_profile import VERSION
from physics.pro_replay import connect, read, signature
from physics.scale_panel import MODELS, Job, sizes
from physics.scale_panel import VERSION as LP50
from physics.scale_report import check, decode, digest
from physics.scale_results import DOCS, FIELDS, metrics, trace_hash

HERE = DOCS.parent / "pro"
EXTRA = (
    "mode",
    "approach",
    "loaded",
    "near_steps",
    "limited_samples",
    "motion",
    "trigger_step",
    "end_step",
    "reason",
    "travel_mm",
    "error_mm",
    "peak_push_N",
    "goal_during_motion",
)
MOVES = {"not_triggered", "active", "blocked", "incomplete", "completed"}


def legacy():
    return {
        (v["model"], v["suite"], v["task"], v["profile"]): v
        for v in map(json.loads, (DOCS / "all.jsonl").read_text().splitlines())
        if v["suite"].startswith("pro_")
    }


def repairs():
    rows = list(map(json.loads, (HERE / "reset.jsonl").read_text().splitlines()))
    entries = {(r["suite"], r["task"], r["episode"]): r for r in rows}
    if len(entries) != 489 or len(rows) != 489:
        raise ValueError("Incomplete reset table")
    return entries


def group_rows(db, s, t, p):
    return db.execute(
        "SELECT episode,record,data FROM results WHERE suite=? AND task=? AND profile=? ORDER BY episode",
        (s, t, p),
    ).fetchall()


def pack(row):
    f = row["pro_force"]
    a = row["pro_arm"]
    motion = row["pro_motion"] or {}
    return [
        *[row[k] for k in FIELDS],
        row["reset_v4"]["mode"],
        f["approach"],
        f["loaded"],
        a["near_steps"],
        a["limited_samples"],
        motion.get("status"),
        *[motion.get(k) for k in EXTRA[6:]],
    ]


def build(root, reference, checks):
    """Require a complete paired campaign and the independent replay index."""
    before = legacy()
    repaired = repairs()
    with closing(
        sqlite3.connect(checks.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        verified = {
            (m, s, t, i): (sig, render)
            for m, s, t, i, sig, render in db.execute(
                "SELECT model,suite,task,episode,digest,render FROM checks"
            )
        }
    if len(verified) != 48000:
        raise ValueError("Missing replay checks")
    initial = {}
    for m in MODELS:
        with closing(connect(root, m)) as v4, closing(connect(reference, m)) as ref:
            read(v4, m)
            if v4.execute("SELECT COUNT(*) FROM results").fetchone() != (24000,):
                raise ValueError("Unexpected number of episodes")
            if dict(ref.execute("SELECT k,v FROM config")) != {
                "model": m,
                "version": LP50,
                "width": "8",
            }:
                raise ValueError("Wrong reference database")
            for s, n in sorted(sizes().items()):
                if not s.startswith("pro_"):
                    continue
                for t in range(n):
                    old = [
                        {**json.loads(raw), "model": m, "width": 8}
                        for _, raw, _ in group_rows(ref, s, t, "reference")
                    ]
                    if (
                        len(old) != 50
                        or trace_hash(old)
                        != before[m, s, t, "reference"]["trace_sha256"]
                    ):
                        raise ValueError("Unpaired reference group")
                    rows = []
                    for i, raw, blob in group_rows(v4, s, t, VERSION):
                        if i != len(rows) or verified.pop((m, s, t, i)) != (
                            signature(raw),
                            int(i == 0 or (s == "pro_goal_03" and t == 0)),
                        ):
                            raise ValueError("Order or replay mismatch")
                        row = json.loads(raw)
                        if (
                            row["protocol"] != VERSION
                            or row["profile"] != VERSION
                            or check({**row, "protocol": LP50, "profile": "reference"})
                            != Job(s, t, i, "reference")
                        ):
                            raise ValueError("Unexpected Pro v4 job")
                        decode(row, blob)
                        key = s, t, i
                        previous = old[i]
                        if previous["episode"] != i or (
                            previous["status"] == "rejected"
                        ) != (key in repaired):
                            raise ValueError("Unexpected set of rejected starts")
                        prior = previous["initial_sha256"]
                        if key in repaired:
                            reset = repaired[key]
                            if prior != reset["v3_sha256"] or any(
                                row["reset_v4"][k] != reset[k]
                                for k in (
                                    "mode",
                                    "shift_mm",
                                    "source_passive",
                                    "applied_xy_mm",
                                    "v3_sha256",
                                    "settling",
                                )
                            ):
                                raise ValueError("Changed projection")
                            prior = reset["initial_sha256"]
                        elif row["prompt_sha256"] != previous["prompt_sha256"]:
                            raise ValueError("Unexpected language change")
                        if row["initial_sha256"] != prior or initial.setdefault(
                            key, (prior, row["prompt_sha256"])
                        ) != (prior, row["prompt_sha256"]):
                            raise ValueError(f"Different pose or prompt: {key}")
                        rows.append(row)
                    if len({r["initial_sha256"] for r in rows}) != 50:
                        raise ValueError("Expected 50 unique poses")
                    yield {
                        "model": m,
                        "suite": s,
                        "task": t,
                        "profile": VERSION,
                        "trace_sha256": trace_hash(rows),
                        "episodes": [pack(r) for r in rows],
                    }
    if verified:
        raise ValueError("Unexpected replay record")


def count(job, v, baseline, fixed):
    # The first seven fields share the LP50 schema and thresholds.
    s, t, i, _ = job.key
    c = metrics(Job(s, t, i, "reference"), v[:7])
    (
        mode,
        approach,
        loaded,
        near,
        limited,
        status,
        trigger,
        end,
        reason,
        travel,
        error,
        push,
        during,
    ) = v[7:]
    if not c["steps"] or (baseline[0] == "rejected") != (fixed is not None):
        raise ValueError("Inconsistent reset")
    if fixed is not None:
        if (
            mode != fixed["mode"]
            or v[6] != len(fixed["literal_initial_failed"])
            or v[2] != fixed["entry_mm"]
        ):
            raise ValueError("Unexpected repaired pose")
        c["repaired"] = 1
        c["repaired_success"] = c["success"]
        c["repaired_screened"] = c["screened"]
        c["source_passive"] = int(fixed["source_passive"])
    elif mode != "unchanged" or v[6] != baseline[6] or v[2] != baseline[2]:
        raise ValueError("Unchanged start differs from reference")
    if (
        not all(type(x) is int and 0 <= x <= v[1] for x in (approach, loaded, near))
        or type(limited) is not int
        or not 0 <= limited <= near * 25
    ):
        raise ValueError("Invalid controller counts")
    c["arm_intervened"] = int(limited > 0)
    c["force_intervened"] = int(approach + loaded > 0)
    if s.endswith("_03"):
        if (
            status not in MOVES
            or type(during) is not bool
            or (during and v[0] not in ("passive_settle", "success"))
        ):
            raise ValueError("Invalid disturbance flag")
        if (
            not all(
                type(x) in (int, float) and math.isfinite(x) and x >= 0
                for x in (travel, push)
            )
            or push > 2
            or (error is not None and (not math.isfinite(error) or error < 0))
        ):
            raise ValueError("Invalid push measurements")
        if status == "not_triggered":
            if (
                trigger is not None
                or end is not None
                or travel
                or push
                or during
                or error is not None
            ):
                raise ValueError("Unexpected pre-trigger motion")
        elif type(trigger) is not int or not 1 <= trigger <= v[1]:
            raise ValueError("Expected trigger")
        elif status == "active":
            if end is not None:
                raise ValueError("Unexpected stop")
        elif type(end) is not int or not trigger <= end <= v[1]:
            raise ValueError("Expected termination")
        if (status in ("blocked", "incomplete")) != bool(reason):
            raise ValueError("Invalid stop reason")
        if status == "completed" and (error is None or error > 5.0):
            raise ValueError("Outside endpoint tolerance")
        if reason == "fixed_fixture" and (push or travel):
            raise ValueError("Forced a fixed fixture")
        c[status] = 1
        c[status + "_success"] = c["success"]
        c["goal_during_motion"] = int(during)
        if reason:
            c["reason_" + reason] = 1
    elif any(x is not None for x in v[12:]):
        raise ValueError("Motion outside _03")
    kept = mode == "unchanged" and (
        status is None or (status == "completed" and not during)
    )
    c["retained_screened"] = int(kept and c["screened"])
    c["retained_point"] = int(kept and c["screened_point"])
    c["retained_literal_point"] = int(kept and c["screened_point"] and v[6] == 0)
    return c


def summarize(rows, by="total"):
    old = legacy()
    repaired = repairs()
    totals = defaultdict(Counter)
    expected = {
        (m, s, t)
        for m in MODELS
        for s, n in sizes().items()
        if s.startswith("pro_")
        for t in range(n)
    }
    for r in rows:
        m, s, t = r["model"], r["suite"], r["task"]
        if (
            type(t) is not int
            or (m, s, t) not in expected
            or len(r["episodes"]) != 50
            or not digest(r["trace_sha256"])
            or r["profile"] != VERSION
        ):
            raise ValueError("Duplicate or invalid Pro task")
        expected.remove((m, s, t))
        original = old[m, s, t, "original"]["episodes"]
        reference = old[m, s, t, "reference"]["episodes"]
        for i, v in enumerate(r["episodes"]):
            group = {
                "total": "all",
                "model": m,
                "suite": s,
                "task": f"{s}/{t}",
                "variation": s.split("_", 2)[2],
                "change": "motion"
                if s.endswith("_03")
                else "layout"
                if (s, t, i) in repaired
                else "controller",
                "reset": "repaired" if (s, t, i) in repaired else "unchanged",
            }[by]
            for p, z in (
                ("original", original[i]),
                ("reference", reference[i]),
                (VERSION, v),
            ):
                j = Job(s, t, i, p)
                c = (
                    count(j, z, reference[i], repaired.get((s, t, i)))
                    if p == VERSION
                    else metrics(j, z)
                )
                a = totals[m if by != "total" else "both", group, p]
                c["pair_10k"] = int((z[4] or 0) > 10000)
                c["pair_100k"] = int((z[4] or 0) > 100000)
                if p == VERSION:
                    prior = reference[i]
                    for field, idx, threshold in [
                        ("depth", 3, 5),
                        ("pair", 4, 500),
                        ("point", 5, 500),
                    ]:
                        was = (prior[idx] or 0) > threshold
                        now = z[idx] > threshold
                        c[field + "_removed"] = int(was and not now)
                        c[field + "_added"] = int(not was and now)
                    c["lost"] = int(prior[0] == "success" and z[0] != "success")
                    c["gained"] = int(prior[0] != "success" and z[0] == "success")
                for k in (
                    "success",
                    "rollouts",
                    "timeout",
                    "rejected",
                    "passive_reset",
                    "passive_settle",
                    "screened",
                    "screened_point",
                    "over_5mm",
                    "entry_over_5mm",
                    "over_500N",
                    "point_over_500N",
                ):
                    a.setdefault(k, 0)
                if p == "reference":
                    a.setdefault("screened_literal", 0)
                a.update(c)
                for key, x in zip(
                    ("max_depth_mm", "max_pair_N", "max_point_N"), z[3:6], strict=True
                ):
                    a[key] = max(a[key], x or 0)
    if expected:
        raise ValueError("Missing Pro tasks")
    return {
        "protocol": VERSION,
        "by": by,
        "columns": FIELDS + EXTRA,
        "groups": [
            {"model": m, "group": g, "profile": p, **dict(sorted(c.items()))}
            for (m, g, p), c in sorted(totals.items())
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument(
        "--by",
        choices=("total", "model", "suite", "task", "variation", "reset", "change"),
        default="total",
    )
    p.add_argument("--build", type=Path, nargs=3, metavar=("V4", "LP50", "CHECKS"))
    args = p.parse_args()
    rows = (
        list(build(*args.build))
        if args.build
        else list(map(json.loads, args.table.read_text().splitlines()))
    )
    summary = summarize(rows, args.by)
    if args.build:
        with args.table.open("x") as out:
            for r in rows:
                print(json.dumps(r, separators=(",", ":"), allow_nan=False), file=out)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
