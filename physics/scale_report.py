"""Validate completed LP50 slots, report missing work, and reproduce selected traces."""

import argparse
import hashlib
import json
import math
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from physics.scale_panel import (
    MODELS,
    PROFILES,
    VERSION,
    Job,
    pilot,
    schedule,
    sizes,
    trial,
)


def cohort(name):
    if name == "launch":
        return {
            j
            for f in ("libero", "pro")
            for j in schedule(f)
            if j.task == pilot(j.suite)
            and (j.episode == 0 or j.suite in ("libero_goal", "pro_goal_lan"))
        }
    if name == "coverage":
        return {j for f in ("libero", "pro") for j in schedule(f) if j.episode == 0}
    if name == "first":
        return {
            j
            for f in ("libero", "pro")
            for j in schedule(f)
            if j.episode == 0 and j.task == pilot(j.suite)
        }
    if name == "all":
        return {j for f in ("libero", "pro") for j in schedule(f)}
    raise ValueError(name)


def digest(x):
    return (
        isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)
    )


def check(row):
    job = Job(*(row[k] for k in ("suite", "task", "episode", "profile")))
    if (
        row["protocol"] != VERSION
        or row["seed"] != 0
        or job.suite not in sizes()
        or type(job.task) is not int
        or not 0 <= job.task < sizes()[job.suite]
        or type(job.episode) is not int
        or not 0 <= job.episode < 50
        or job.profile not in PROFILES
        or row["budget"] != job.budget
        or not digest(row["initial_sha256"])
        or row["generated"] is not job.suite.endswith("_env")
    ):
        raise ValueError("Invalid episode identity")
    status = row["status"]
    if status in ("passive_reset", "rejected"):
        if "steps" in row or (
            status == "rejected"
            and (job.profile == "original" or not row.get("reason"))
        ):
            raise ValueError("Invalid reset outcome")
        return job
    if job.profile == "reference" and (
        type(row.get("literal_initial_failed")) is not int
        or row["literal_initial_failed"] < 0
    ):
        raise ValueError("Missing literal initial checks")
    n = row["steps"]
    if (
        status not in ("passive_settle", "success", "timeout")
        or type(n) is not int
        or not 1 <= n <= job.budget
        or (n <= 10) != (status == "passive_settle")
        or (status == "timeout" and n != job.budget)
        or not all(
            digest(row[k]) for k in ("inputs_sha256", "actions_sha256", "prompt_sha256")
        )
        or row["samples"] != n * 25
        or row["queries"] != (max(0, n - 10) + 4) // 5
        or not 0 <= row["clipped"] <= max(0, n - 10)
        or not 0 <= row["guarded"] <= n
        or (job.profile == "original" and row["guarded"])
        or not all(
            math.isfinite(row[k]) and row[k] >= 0
            for k in ("peak_depth_mm", "pair_N", "entry_mm")
        )
        or row["entry_mm"] > row["peak_depth_mm"]
    ):
        raise ValueError("Invalid episode trace")
    return job


def decode(row, blob):
    raw = zlib.decompress(blob)
    if "steps" not in row:
        if raw:
            raise ValueError("Unexpected data at reset")
        return None
    a = np.frombuffer(raw, dtype="<f8").reshape(-1, 7)
    if (
        len(a) != row["steps"]
        or hashlib.sha256(raw).hexdigest() != row["actions_sha256"]
        or not np.all(np.abs(a) <= 1)
        or not np.all(a[:10] == np.asarray([0, 0, 0, 0, 0, 0, -1]))
    ):
        raise ValueError("Unexpected action trace")
    return a


def replay(row, blob):
    job = check(row)
    a = decode(row, blob)

    def predict(q, _packet):
        chunk = a[10 + q * 5 : 15 + q * 5]
        if len(chunk) == 0:
            raise ValueError("Missing action")
        return np.pad(chunk, ((0, 5 - len(chunk)), (0, 0)))

    again, _ = trial(job, predict)
    # Applied actions cannot reconstruct clipping before the simulator.
    for k in again.keys() | row.keys():
        if k != "clipped" and again.get(k) != row.get(k):
            raise ValueError(f"{job}: mismatch in {k}")


def load(root, expected, *, verify=False, rollout=None):
    rows = []
    for model in MODELS:
        if rollout and model != rollout[0]:
            continue
        f = root / (model + ".sqlite")
        if not f.exists():
            continue
        with sqlite3.connect(f.resolve().as_uri() + "?mode=ro", uri=True) as db:
            cfg = dict(db.execute("SELECT k,v FROM config"))
            if cfg.get("model") != model or cfg.get("version") != VERSION:
                raise ValueError("Database does not match model")
            field = "data" if verify or rollout else "NULL"
            where = (
                " WHERE suite=? AND task=? AND episode=? AND profile=?"
                if rollout
                else ""
            )
            for s, t, i, p, record, blob in db.execute(
                "SELECT suite,task,episode,profile,record,"
                + field
                + " FROM results"
                + where
                + " ORDER BY suite,task,episode,profile",
                rollout[1].key if rollout else (),
            ):
                j = Job(s, t, i, p)
                if j not in expected:
                    continue
                row = json.loads(record)
                if check(row) != j:
                    raise ValueError("Record key mismatch")
                if verify:
                    decode(row, blob)
                if rollout == (model, j):
                    replay(row, blob)
                    print("Verified", model, j)
                rows.append({**row, "model": model, "width": int(cfg["width"])})
    if rollout and not any((r["model"], check(r)) == rollout for r in rows):
        raise ValueError("No such record")
    return rows


def score(rows, expected, require_complete=True, *, by_task=False):
    seen = set()
    states = {}
    widths = set()
    prompts = {}

    def group(j):
        return (j.suite, j.task) if by_task else j.suite.split("_")[0]

    groups = sorted({group(j) for j in expected}) if by_task else ("libero", "pro")
    starts = {}
    counts = {
        (model, f, p): Counter() for model in MODELS for f in groups for p in PROFILES
    }
    for j in expected:
        for model in MODELS:
            counts[model, group(j), j.profile]["planned"] += 1
    for r in rows:
        j = check(r)
        key = (r["model"], j)
        if j not in expected or r["model"] not in MODELS or key in seen:
            raise ValueError("Duplicate or unexpected result")
        seen.add(key)
        if type(r["width"]) is not int or not 1 <= r["width"] <= 128:
            raise ValueError("Invalid batch width")
        widths.add(r["width"])
        if len(widths) > 1:
            raise ValueError("Mixed batch widths")
        if r["status"] != "rejected":
            prompt = r["prompt_sha256"]
            if (
                not digest(prompt)
                or prompts.setdefault((j.suite, j.task), prompt) != prompt
            ):
                raise ValueError(f"Changed task instruction {j}")
        identity = (
            r["initial_sha256"],
            r.get("prompt_sha256"),
            r["status"] if r["status"] not in ("timeout", "success") else "active",
            r.get("reason"),
            r.get("literal_initial_failed"),
        )
        if states.setdefault(j, identity) != identity:
            raise ValueError(f"Unpaired model inputs {j}")
        index = r["model"], group(j), j.profile
        if by_task and r["status"] != "rejected":
            starts.setdefault(index, set()).add(r["initial_sha256"])
        c = counts[index]
        c["attempted"] += 1
        c[r["status"]] += 1
        c["rollouts"] += int(r["status"] in ("timeout", "success"))
        deep = r.get("peak_depth_mm", 0) > 5
        force = r.get("pair_N", 0) > 500
        c["over_5mm"] += int(deep)
        c["over_500N"] += int(force)
        screened = r["status"] == "success" and not deep and not force
        c["screened"] += int(screened)
        if j.profile == "reference" and "steps" in r:
            c["literal_failure_episodes"] += int(bool(r["literal_initial_failed"]))
            c["screened_literal"] += int(screened and r["literal_initial_failed"] == 0)
    missing = len(expected) * len(MODELS) - len(seen)
    if require_complete and missing:
        raise ValueError(f"{missing} missing slots")
    return {
        "protocol": VERSION,
        "complete": missing == 0,
        "planned": len(expected) * len(MODELS),
        "attempted": len(seen),
        "missing": missing,
        "groups": [
            {
                "model": m,
                **(
                    {
                        "suite": f[0],
                        "task": f[1],
                        "distinct_accepted_poses": len(starts.get((m, f, p), ())),
                    }
                    if by_task
                    else {"family": f}
                ),
                "profile": p,
                **(
                    {
                        "literal_failure_episodes": c["literal_failure_episodes"],
                        "screened_literal": c["screened_literal"],
                    }
                    if p == "reference"
                    else {}
                ),
                **{
                    k: c[k]
                    for k in (
                        "planned",
                        "attempted",
                        "rollouts",
                        "rejected",
                        "passive_reset",
                        "passive_settle",
                        "success",
                        "timeout",
                        "over_5mm",
                        "over_500N",
                        "screened",
                    )
                },
            }
            for (m, f, p), c in counts.items()
        ],
    }


def validate_resets(rows, path):
    """Cross-check the independent scan wherever it provides a reference."""
    raw = list(map(json.loads, path.read_text().splitlines()))
    index = {(r["suite"], r["task"]): r for r in raw}
    if len(raw) != len(index) or set(index) != {
        (s, t) for s, n in sizes().items() for t in range(n)
    }:
        raise ValueError("Incomplete reset inventory")
    for r in rows:
        j = check(r)
        if j.profile != "reference":
            continue
        ref = index[j.suite, j.task]
        rejected = str(j.episode) in ref["rejected"]
        if (
            rejected != (r["status"] == "rejected")
            or (j.episode == 0 and ref["episode_zero_sha256"] != r["initial_sha256"])
            or (
                "steps" in r
                and bool(r["literal_initial_failed"])
                != (j.episode in ref["literal_failed_episodes"])
            )
        ):
            raise ValueError(f"Unmatched preflight {j}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--cohort", choices=("all", "first", "launch", "coverage"), default="all"
    )
    p.add_argument(
        "--check-resets",
        action="store_true",
        help="Compare the reference episodes with the separate v3 scan",
    )
    p.add_argument("--by-task", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--export", type=Path)
    p.add_argument(
        "--replay", nargs=5, metavar=("MODEL", "SUITE", "TASK", "EPISODE", "PROFILE")
    )
    args = p.parse_args()
    expected = cohort(args.cohort)
    if args.source.is_file():
        if args.verify or args.replay:
            p.error("Trace validation needs the original campaign directory")
        rows = [json.loads(line) for line in args.source.read_text().splitlines()]
    elif args.source.is_dir():
        replay_key = None
        if args.replay:
            m, s, t, e, c = args.replay
            replay_key = m, Job(s, int(t), int(e), c)
        rows = load(args.source, expected, verify=args.verify, rollout=replay_key)
        if replay_key:
            return
    else:
        p.error("No campaign directory or report file")
    summary = score(rows, expected, not args.partial, by_task=args.by_task)
    if args.check_resets:
        validate_resets(
            rows,
            Path(__file__).resolve().parents[1] / "docs/physics/scale/reset-v3.jsonl",
        )
    if args.export:
        if args.partial:
            p.error("Only complete cohorts can be exported")
        with args.export.open("x") as fp:
            for r in rows:
                print(json.dumps(r, allow_nan=False, sort_keys=True), file=fp)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
