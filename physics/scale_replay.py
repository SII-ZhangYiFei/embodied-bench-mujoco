"""Replay every simulator command in a complete LP50 cohort. No model inference."""

import argparse
import hashlib
import json
import sqlite3
import sys
from multiprocessing import get_context
from pathlib import Path

from physics.scale_report import check, cohort, load, replay, score


def verify(item):
    from physics.libero_demo import release_models

    root, record = item
    row = record.copy()
    model = row.pop("model")
    row.pop("width")
    job = check(row)
    dbfile = root / (model + ".sqlite")
    with sqlite3.connect(dbfile.resolve().as_uri() + "?mode=ro", uri=True) as db:
        raw, blob = db.execute(
            "SELECT record,data FROM results WHERE suite=? AND task=? AND episode=? AND profile=?",
            job.key,
        ).fetchone()
    if row != json.loads(raw):
        raise ValueError("Campaign changed during playback")
    replay(row, blob)
    release_models()
    return model, job.key


def run(root, name, workers):
    expected = cohort(name)
    rows = load(root, expected)
    score(rows, expected)
    digest = hashlib.sha256()
    for r in rows:
        digest.update((json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode())
    checked = set()
    for f in ("libero", "pro"):
        items = sorted(
            ((root, r) for r in rows if r["suite"].startswith(f + "_")),
            key=lambda x: -x[1].get("steps", 0),
        )
        # Upstream packages are mutually exclusive in an interpreter.
        with get_context("spawn").Pool(workers, maxtasksperchild=16) as pool:
            for index in pool.imap_unordered(verify, items):
                if index in checked:
                    raise ValueError("Duplicate replay")
                checked.add(index)
                if len(checked) % 10 == 0:
                    print(
                        "Replayed",
                        len(checked),
                        "/",
                        len(rows),
                        file=sys.stderr,
                        flush=True,
                    )
    if len(checked) != len(rows):
        raise ValueError("Incomplete replay")
    return {
        "cohort": name,
        "jsonl_sha256": digest.hexdigest(),
        "verified": len(checked),
        "with_actions": sum("steps" in r for r in rows),
        "steps": sum(r.get("steps", 0) for r in rows),
        "queries": sum(r.get("queries", 0) for r in rows),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--cohort", choices=("first", "coverage", "launch", "all"), default="launch"
    )
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    print(json.dumps(run(args.source, args.cohort, args.workers), indent=2))
