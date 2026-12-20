"""Probe each repaired goal entity with independent closed-loop gripper approaches."""

import argparse
import json
import multiprocessing as mp

import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero
from emb.libero_clearance import failed_predicates

from .libero_clearance import jobs


def drawer_front(e, name):
    m, d = e.model, e.data
    if "_cabinet_" not in name or not name.endswith("_region"):
        return None
    body = m.site(name).bodyid[0]
    joint = m.body_jntadr[body]
    if joint < 0:
        return None
    axis = d.xaxis[joint] * np.sign(m.jnt_range[joint].sum())
    ids = np.flatnonzero(
        (m.geom_bodyid == body) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    )
    if not ids.size:
        return None
    handle = ids[np.argmax(d.geom_xpos[ids] @ axis)]
    return d.geom_xpos[handle] + 0.072 * axis + np.array([0, 0, 0.035])


def approach(e, name, *, retry=False):
    target = e.env.env.object_states_dict[name].get_geom_state()["pos"].copy()
    origin = target.copy()
    target[2] += 0.10
    front = drawer_front(e, name) if retry else None
    if front is not None:
        target = front
    tcp = e.data.site("gripper0_grip_site").xpos
    peak = 0.0
    warning = False
    hits = 0
    error = np.linalg.norm(tcp - target)
    # Clear the starting object, translate, and descend with the gripper open.
    lift = max(float(tcp[2]), target[2] + 0.04)
    if retry:
        lift = max(tcp[2] + 0.06, target[2] + 0.12)
    for point, n in zip(
        (np.r_[tcp[:2], lift], np.r_[target[:2], lift], target),
        (38, 85, 65) if retry else (30, 30, 30),
        strict=True,
    ):
        for _ in range(n):
            delta = point - tcp
            distance = np.linalg.norm(delta)
            if distance <= 0.015 and (point is not target or hits >= 3):
                break
            a = e.neutral.copy()
            a[:3] = delta / max(0.07, distance / 0.60)
            if retry:
                z = e.data.site("gripper0_grip_site").xmat.reshape(3, 3)[:, 2]
                a[3:6] = np.clip(np.cross(z, [0.0, 0.0, -1.0]), -0.2, 0.2)
            e.step(a)
            peak = max(peak, deepest(e).get("depth_mm", 0.0))
            if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
                warning = True
                break
            error = np.linalg.norm(tcp - target)
            hits = hits + 1 if error <= 0.015 else 0
        if warning:
            break
    moved = np.linalg.norm(
        e.env.env.object_states_dict[name].get_geom_state()["pos"] - origin
    )
    return {
        "target": name,
        **(
            {"kind": "drawer_front" if front is not None else "vertical"}
            if retry
            else {}
        ),
        "steps": e.steps,
        "error_mm": round(float(error) * 1000, 3),
        "moved_mm": round(float(moved) * 1000, 3),
        "peak_mm": round(peak, 4),
        "warning": warning,
        "hit": bool(not warning and hits >= 3),
        "clean": bool(not warning and hits >= 3 and peak <= 5 and moved <= 0.010),
    }


def trial(job):
    suite, index, eps, profile = job
    out = []
    with Libero(suite, index, physics=profile, freeze_fixtures=True) as e:
        base = e.env.env
        goals = base.parsed_problem["goal_state"]
        names = list(dict.fromkeys(n for g in goals for n in g[1:]))
        for ep in eps:
            e.repair_clearance = False
            e.reset(ep)
            old = failed_predicates(base, "initial_state")
            old_goal = failed_predicates(base, "goal_state")
            e.repair_clearance = True
            e.reset(ep)
            new = failed_predicates(base, "initial_state")
            current = failed_predicates(base, "goal_state")
            row = {
                "suite": suite,
                "task": index,
                "episode": ep,
                "profile": profile,
                "arm": bool(e.clearance.get("arm_rad")),
                "initial_before": old,
                "initial_after": new,
                "goal_before": old_goal,
                "goal_after": current,
                "goals": goals,
                "rejected": bool(e.clearance.get("rejected")),
                "approaches": [],
            }
            for i, n in enumerate(names):
                if i:
                    e.reset(ep)
                row["approaches"].append(approach(e, n))
            out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--profile", choices=["baseline", "reference"], default="baseline")
    a = p.parse_args()
    batch = [
        (s, t, sorted(cases)[i : i + 10], p)
        for s, t, _, _, p, cases in jobs(a.family)
        if p == a.profile
        for i in range(0, len(cases), 10)
    ]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=12) as pool:
        for rows in pool.imap_unordered(trial, batch):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), flush=True)
