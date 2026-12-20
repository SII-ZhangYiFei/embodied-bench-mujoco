"""Screen generated PRO environment seeds separately from published layout IDs."""

import argparse
import json
import multiprocessing as mp

import mujoco as mj
import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero
from emb.variants import catalogue

from .libero_support import PROFILES


def evaluate(e, ep):
    e.reset(ep)
    m, d = e.model, e.data
    # Include fixed placements, since not all objects have a free joint.
    layout = np.r_[d.qpos, d.qvel, m.body_pos.ravel(), m.body_quat.ravel()]
    qidx = m.jnt_qposadr[m.jnt_type == mj.mjtJoint.mjJNT_FREE, None] + np.arange(3)
    initial = d.qpos[qidx].copy()
    depth = deepest(e)
    peak = depth.get("depth_mm", 0)
    bodies = depth.get("bodies", [])
    first = 0 if e.env.check_success() else None
    drift = 0.0
    solver_ok = True
    for step in range(1, 11):
        _, _, success, _, _ = e.step(e.neutral)
        if success and first is None:
            first = step
        c = deepest(e)
        if c.get("depth_mm", 0) > peak:
            peak = c["depth_mm"]
            bodies = c["bodies"]
        drift = max(
            drift,
            float(np.linalg.norm(d.qpos[qidx] - initial, axis=1).max(initial=0)) * 1000,
        )
        if d.warning.number.any() or not np.isfinite(d.qacc).all():
            solver_ok = False
            break
    return layout, {
        "reset_mm": round(depth.get("depth_mm", 0.0), 5),
        "peak_mm": round(peak, 5),
        "bodies": bodies,
        "max_translation_mm": round(drift, 5),
        "first_success": first,
        "solver_ok": solver_ok,
        "eligible": bool(peak <= 5 and solver_ok and first is None),
    }


def audit(job):
    suite, task, repair = job
    layouts = []
    rows = []
    for profile in PROFILES:
        with Libero(suite, task, seed=0, physics=profile) as e:
            e.repair_support = repair
            if e.states is not None:
                raise ValueError(suite)
            for ep in range(50):
                layout, record = evaluate(e, ep)
                if profile == "baseline":
                    layouts.append(layout)
                    rows.append({"suite": suite, "task": task, "episode": ep})
                else:
                    np.testing.assert_allclose(layout, layouts[ep], rtol=0, atol=1e-9)
                rows[ep][profile] = record
            # Detect sampler state leaking across resets.
            for ep in (49, 0):
                e.reset(ep)
                m, d = e.model, e.data
                np.testing.assert_allclose(
                    np.r_[d.qpos, d.qvel, m.body_pos.ravel(), m.body_quat.ravel()],
                    layouts[ep],
                    rtol=0,
                    atol=1e-9,
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repair-support", action="store_true")
    a = p.parse_args()
    jobs = [
        (s, i, a.repair_support)
        for s, tasks in catalogue("pro").items()
        if s.endswith("_env")
        for i in range(len(tasks))
    ]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=5) as pool:
        for rows in pool.imap(audit, jobs):
            for r in rows:
                print(json.dumps(r), flush=True)
