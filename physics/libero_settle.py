"""Independently reload selected release tasks and check the first ten control steps."""

import argparse
import gzip
import json
import multiprocessing as mp

import mujoco as mj
import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero

from .libero_support import PROFILES, SOURCE


def select(family):
    with gzip.open(SOURCE.parent / "libero-support/support.jsonl.gz", "rt") as log:
        rows = {
            (r["suite"], r["model"], r["pose"]): r["checks"]
            for r in map(json.loads, log)
            if r["profile"] == "baseline" and r["suite"].startswith(family + "_")
        }
    trials = {}
    with (
        gzip.open(SOURCE / "initial-plus.jsonl.gz", "rt")
        if family == "plus"
        else open(SOURCE / f"initial-{family}.jsonl")
    ) as f:
        for row in map(json.loads, f):
            if not row.get("over_5mm"):
                continue
            suite = row["suite"]
            checks = rows[
                suite, row.get("representative", row.get("task")), row.get("pose", 0)
            ]
            index = min(row["task_indices"]) if family == "plus" else row["task"]
            for ep in row["over_5mm"]:
                c = checks[str(ep)]
                key = suite, c[-1]
                trial = (index, ep, c)
                if key not in trials or trial[:2] < trials[key][:2]:
                    trials[key] = trial
    return [(s, *trials[s, b]) for s, b in sorted(trials)]


def trial(job):
    suite, index, ep, expected = job
    result = {"suite": suite, "task": index, "episode": ep, "residual": expected[-1]}
    for profile in PROFILES:
        runs = []
        for repair in (False, True):
            with Libero(suite, index, physics=profile) as e:
                e.repair_support = repair
                e.reset(ep)
                m, d = e.model, e.data
                qidx = m.jnt_qposadr[
                    m.jnt_type == mj.mjtJoint.mjJNT_FREE, None
                ] + np.arange(3)
                initial = d.qpos[qidx].copy()
                depth = deepest(e).get("depth_mm", 0.0)
                np.testing.assert_allclose(
                    depth, expected[int(repair)], rtol=0, atol=1e-5
                )
                if repair:
                    lifts = {n: round(1000 * v, 6) for n, v in e.shifts.items()}
                    if lifts != expected[4]:
                        raise ValueError((suite, index, ep, lifts, expected[4]))
                max_depth = drift = 0.0
                first_success = None
                for step in range(1, 11):
                    _, _, success, _, _ = e.step(e.neutral)
                    if success and first_success is None:
                        first_success = step
                    terminal = deepest(e).get("depth_mm", 0.0)
                    max_depth = max(max_depth, terminal)
                    drift = max(
                        drift,
                        float(
                            np.linalg.norm(d.qpos[qidx] - initial, axis=1).max(
                                initial=0
                            )
                        )
                        * 1000,
                    )
                    if d.warning.number.any() or not np.all(np.isfinite(d.qacc)):
                        raise ValueError((suite, index, ep, step))
                runs.append(
                    {
                        "repair": repair,
                        "reset_mm": round(depth, 5),
                        "max_control_depth_mm": round(max_depth, 5),
                        "terminal_mm": round(terminal, 5),
                        "max_translation_mm": round(drift, 5),
                        "first_success": first_success,
                    }
                )
        result[profile] = runs
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for row in pool.imap(trial, select(a.family)):
            print(json.dumps(row), flush=True)
