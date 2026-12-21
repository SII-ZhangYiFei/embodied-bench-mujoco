"""Check point-normal peaks independently of the LP50 body-pair metric."""

import argparse
import json
import sqlite3
from multiprocessing import get_context
from pathlib import Path

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_shell import configure
from physics.libero_demo import pose_hash, release_models
from physics.panda_retract import WristAudit
from physics.scale_report import check, cohort, decode, load, score


def contact_trace(item):
    root, row = item
    j = check(row)
    ident = {
        k: row[k]
        for k in ("model", "suite", "task", "episode", "profile", "initial_sha256")
    }
    if "steps" not in row:
        return {**ident, "status": row["status"], "point_N": None}
    dbfile = root / (row["model"] + ".sqlite")
    with sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (blob,) = db.execute(
            "SELECT data FROM results WHERE suite=? AND task=? AND episode=? AND profile=?",
            j.key,
        ).fetchone()
    actions = decode(row, blob)
    hw = j.profile == "reference"
    with Libero(j.suite, j.task, benchmark=True, reset_v3=hw, hardware_control=hw) as e:
        e.reset(j.episode)
        if pose_hash(e) != row["initial_sha256"] or e.env.check_success():
            raise ValueError("Different start")
        if hw:
            configure(e.model)
            wrist = WristAudit(e)
            wrist.install(e.env.robots[0].controller)
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for a in actions:
                _, _, done, trunc, _ = e.step(a)
                if done or trunc:
                    break
        pair = audit.peaks.get("pair_resultant_N", {}).get("value", 0.0)
        if (
            e.steps != row["steps"]
            or done != (row["status"] in ("success", "passive_settle"))
            or trunc
            or audit.samples != row["samples"]
            or audit.peak_depth_mm() != row["peak_depth_mm"]
            or pair != row["pair_N"]
            or e.data.warning.number.any()
        ):
            raise ValueError(f"Replay mismatch {ident}")
        point = audit.peaks.get("point_normal_N", {})
        answer = {
            **ident,
            "actions_sha256": row["actions_sha256"],
            "status": row["status"],
            "point_N": point.get("value", 0.0),
            "point_pair": point.get("pair"),
            "sample": point.get("sample"),
            "over_500N_samples": audit.exceed["point_normal_N"],
        }
    del e, audit
    if hw:
        del wrist
    release_models()
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--cohort", choices=("first", "coverage", "launch", "all"), default="launch"
    )
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    jobs = cohort(args.cohort)
    rows = load(args.source, jobs)
    score(rows, jobs)
    for family in ("libero", "pro"):
        items = [(args.source, r) for r in rows if r["suite"].startswith(family + "_")]
        with get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
            for result in pool.imap(contact_trace, items):
                print(json.dumps(result, allow_nan=False), flush=True)
