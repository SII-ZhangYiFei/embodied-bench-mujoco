"""Verify each Pro v4 trajectory using its saved commands and a fresh environment."""

import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing, nullcontext
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from physics.pro_profile import VERSION
from physics.scale_panel import MODELS, schedule, trial
from physics.scale_report import decode


def connect(root, model):
    f = (root / (model + ".sqlite")).resolve()
    return sqlite3.connect(f.as_uri() + "?mode=ro", uri=True, timeout=60)


def read(db, model):
    if dict(db.execute("SELECT k,v FROM config")) != {
        "model": model,
        "width": "8",
        "version": VERSION,
    }:
        raise ValueError("Expected a Pro v4 database for this model")


def signature(record):
    return hashlib.sha256(record.encode()).hexdigest()


def verify(item):
    from physics.libero_demo import release_models

    root, model, job, render = item
    with closing(connect(root, model)) as db:
        raw, blob = db.execute(
            "SELECT record,data FROM results WHERE suite=? AND task=? AND episode=? AND profile=?",
            job.key,
        ).fetchone()
    row = json.loads(raw)
    actions = decode(row, blob)

    def predict(query, _):
        if actions is None:
            raise ValueError("Unexpected policy request")
        chunk = actions[10 + 5 * query : 15 + 5 * query]
        if not len(chunk):
            raise ValueError("Missing policy response")
        return np.pad(chunk, ((0, 5 - len(chunk)), (0, 0)))

    # Dynamics-only calls use the exact saved actions, with no new observation.
    context = (
        nullcontext()
        if render
        else patch("emb.observations.packet", new=lambda *args, **kwargs: {})
    )
    with context:
        result, _ = trial(job, predict)
    skip = {"clipped"} if render else {"clipped", "inputs_sha256"}
    for field in (result.keys() | row.keys()) - skip:
        if field not in result or field not in row or row[field] != result[field]:
            raise ValueError(f"{model} {job} replay mismatch: {field}")
    release_models()
    return model, job.suite, job.task, job.episode, signature(raw), int(render)


def pending(root, out):
    old = {
        (m, s, t, i): (h, flag)
        for m, s, t, i, h, flag in out.execute("SELECT * FROM checks")
    }
    jobs = {j.key: j for j in schedule("pro", (VERSION,))}
    queue = []
    for model in MODELS:
        with closing(connect(root, model)) as db:
            read(db, model)
            for s, t, i, p, raw in db.execute(
                "SELECT suite,task,episode,profile,record FROM results"
            ):
                j = jobs[s, t, i, p]
                render = i == 0 or (s == "pro_goal_03" and t == 0)
                previous = old.pop((model, s, t, i), None)
                if previous is None:
                    queue.append((root, model, j, render))
                elif previous != (signature(raw), int(render)):
                    raise ValueError(f"Source record changed: {model} {j}")
    if old:
        raise ValueError("Replay rows missing in source")
    return queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.checks)) as out:
        out.execute(
            "CREATE TABLE IF NOT EXISTS checks (model TEXT,suite TEXT,task INTEGER,episode INTEGER,digest TEXT,render INTEGER,PRIMARY KEY(model,suite,task,episode))"
        )
        while True:
            jobs = pending(args.root, out)
            n, views = out.execute("SELECT COUNT(*),SUM(render) FROM checks").fetchone()
            print(
                time.ctime(),
                "verified",
                n,
                "with RGB",
                views,
                "queued",
                len(jobs),
                flush=True,
            )
            if n == 48000:
                break
            if not args.follow and n + len(jobs) != 48000:
                raise ValueError("Incomplete source, use --follow during inference")
            if len(jobs) < args.workers * 6 and n + len(jobs) < 48000:
                time.sleep(120)
                continue
            with get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
                for result in pool.imap_unordered(verify, jobs):
                    with out:
                        out.execute("INSERT INTO checks VALUES (?,?,?,?,?,?)", result)


if __name__ == "__main__":
    main()
