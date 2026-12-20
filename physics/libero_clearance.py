"""Repeat ten neutral actions at every previously unresolved support case."""

import argparse
import gzip
import json
import multiprocessing as mp

import mujoco as mj
import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero

from .libero_support import SOURCE


def jobs(family):
    mapping = {}
    if family == "plus":
        with gzip.open(SOURCE / "initial-plus.jsonl.gz", "rt") as f:
            for row in map(json.loads, f):
                mapping[row["suite"], row["representative"], row["pose"]] = min(
                    row["task_indices"]
                )
    tasks = []
    with gzip.open(SOURCE.parent / "libero-support/support.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            suite, index, pose = r["suite"], r["model"], r["pose"]
            if not suite.startswith(family + "_"):
                continue
            cases = {int(k): v[1] for k, v in r["checks"].items() if v[-1]}
            if cases:
                tasks.append(
                    (
                        suite,
                        mapping.get((suite, index, pose), index),
                        index,
                        pose,
                        r["profile"],
                        cases,
                    )
                )
    return sorted(tasks, key=lambda x: -len(x[-1]))


def trial(job):
    (suite, index, model, pose, profile, cases), correct = job
    out = []
    with Libero(suite, index, physics=profile) as e:
        e.freeze_fixtures = True
        e.repair_support = True
        e.repair_clearance = correct
        m, d = e.model, e.data
        ids = m.jnt_qposadr[m.jnt_type == mj.mjtJoint.mjJNT_FREE, None] + np.arange(3)
        for ep, expected in sorted(cases.items()):
            e.reset(ep)
            start = d.qpos[ids].copy()
            depth = deepest(e).get("depth_mm", 0.0)
            peak = drift = 0.0
            success = warning = False
            for _ in range(10):
                _, _, done, _, _ = e.step(e.neutral)
                success |= bool(done)
                peak = max(peak, deepest(e).get("depth_mm", 0.0))
                drift = max(
                    drift,
                    float(np.linalg.norm(d.qpos[ids] - start, axis=1).max(initial=0))
                    * 1000,
                )
                warning |= bool(d.warning.number.any() or not np.isfinite(d.qacc).all())
            result = {
                "suite": suite,
                "task": index,
                "model": model,
                "pose": pose,
                "profile": profile,
                "episode": ep,
                "historical_mm": expected,
                "reset_mm": round(depth, 6),
                "peak_mm": round(peak, 6),
                "drift_mm": round(drift, 6),
                "success": success,
                "warning": warning,
            }
            if correct:
                result["corrections"] = e.clearance
            out.append(result)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["plus", "pro", "libero"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--correct", action="store_true")
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool:
        for rows in pool.imap_unordered(
            trial, [(j, a.correct) for j in jobs(a.family)]
        ):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), flush=True)
