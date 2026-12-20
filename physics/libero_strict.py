"""Exercise strict acceptance and closed-loop approach to goal entities."""

import argparse
import json
import multiprocessing as mp

import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected

from .libero_clearance import jobs
from .libero_reach import drawer_front


def waypoint(e, name):
    origin = e.env.env.object_states_dict[name].get_geom_state()["pos"].copy()
    front = drawer_front(e, name)
    if front is not None:
        return front + np.array([0, 0, 0.065]), "drawer"
    if "microwave" in name:
        # Approach from the robot side of the microwave enclosure.
        centre = e.data.body("microwave_1_main").xpos.copy()
        delta = e.data.body("robot0_base").xpos[:2] - centre[:2]
        centre[:2] += delta / np.linalg.norm(delta) * 0.24
        centre[2] += 0.18
        return centre, "enclosure"
    point = origin.copy()
    point[2] += 0.10
    base = e.env.env
    if name in base.obj_body_id:
        body = base.obj_body_id[name]
        m = e.model
        ids = np.flatnonzero(
            (m.body_rootid[m.geom_bodyid] == body)
            & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        if ids.size:
            z = e.data.geom_xmat[ids, 6:]
            bounds = m.geom_aabb[ids]
            top = e.data.geom_xpos[ids, 2] + (
                z * bounds[:, :3] + np.abs(z) * bounds[:, 3:]
            ).sum(axis=1)
            point[2] = max(point[2], top.max() + 0.055)
    return point, "overhead"


def approach(e, name):
    entity = e.env.env.object_states_dict[name]
    origin = entity.get_geom_state()["pos"].copy()
    target, kind = waypoint(e, name)
    tcp = e.data.site("gripper0_grip_site")
    peak = 0.0
    hits = 0
    warning = False
    height = max(tcp.xpos[2] + 0.035, target[2] + 0.065)
    for point, steps in (
        (np.r_[tcp.xpos[:2], height], 25),
        (np.r_[target[:2], height], 75),
        (target, 55),
    ):
        for _ in range(steps):
            delta = point - tcp.xpos
            distance = np.linalg.norm(delta)
            if distance <= 0.015 and (point is not target or hits >= 3):
                break
            a = e.neutral.copy()
            a[:3] = delta / max(0.065, distance / 0.65)
            a[3:6] = np.clip(
                np.cross(tcp.xmat.reshape(3, 3)[:, 2], [0.0, 0.0, -1.0]), -0.2, 0.2
            )
            e.step(a)
            peak = max(peak, deepest(e).get("depth_mm", 0.0))
            if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
                warning = True
                break
            error = np.linalg.norm(tcp.xpos - target)
            hits = hits + 1 if error <= 0.015 else 0
        if warning:
            break
    moved = np.linalg.norm(entity.get_geom_state()["pos"] - origin)
    return {
        "target": name,
        "kind": kind,
        "offset_mm": np.round(1000 * (target - origin), 3).tolist(),
        "steps": e.steps,
        "error_mm": round(float(np.linalg.norm(tcp.xpos - target)) * 1000, 3),
        "moved_mm": round(float(moved) * 1000, 3),
        "peak_mm": round(peak, 4),
        "warning": warning,
        "hit": bool(not warning and hits >= 3),
        "clean": bool(not warning and hits >= 3 and peak <= 5 and moved <= 0.010),
    }


def trial(job):
    s, t, eps, profile = job
    out = []
    with Libero(s, t, physics=profile, strict_clearance=True) as e:
        goals = e.env.env.parsed_problem["goal_state"]
        names = list(dict.fromkeys(n for g in goals for n in g[1:]))
        for ep in eps:
            row = {
                "suite": s,
                "task": t,
                "episode": ep,
                "profile": profile,
                "goals": goals,
            }
            try:
                e.reset(ep)
                row["accepted"] = True
            except ClearanceRejected:
                row["accepted"] = False
            row["audit"] = e.clearance["strict"]
            row["arm"] = bool(e.clearance.get("arm_rad"))
            row["approaches"] = []
            if row["accepted"]:
                for i, name in enumerate(names):
                    if i:
                        e.reset(ep)
                    row["approaches"].append(approach(e, name))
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
