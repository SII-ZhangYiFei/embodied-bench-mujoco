"""Vertical-only counterfactual for the 489 refused Pro starts. No policy score."""

import argparse
import hashlib
import json
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_clearance import failed_predicates
from emb.libero_regions import missing, regions
from emb.libero_seat import vertical_support
from physics.libero_demo import pose_hash, release_models

PANEL = Path(__file__).resolve().parents[1] / "docs/physics/scale/reset-v3.jsonl"
LIMIT = 0.15
PITCH = 0.002


def rejected():
    for r in map(json.loads, PANEL.read_text().splitlines()):
        if r["suite"].startswith("pro_") and r["rejected"]:
            yield r["suite"], r["task"], sorted(map(int, r["rejected"]))


def free_z(m):
    return {
        int(m.jnt_bodyid[j]): int(m.jnt_qposadr[j]) + 2
        for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    }


def order_for(m, d, free):
    return sorted(free, key=lambda b: (d.qpos[free[b]], "bowl" in m.body(b).name, b))


def place(m, d, free, order=None):
    """Process lower objects first, seating a plate before an offset bowl.

    Filter out contacts with unplaced free bodies during the search only.
    No geometry, joint properties, or collision masks change. Recheck the
    entire assembly after placement. An unsuccessful search is rolled back.
    """
    roots = m.body_rootid[m.geom_bodyid]
    pending = set(free)
    before = d.qpos.copy()
    # Explicitly keep plates below bowls when their released heights are equal.
    order = order or order_for(m, d, free)

    def hit(body, z):
        d.qpos[free[body]] = z
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            if c.efc_address < 0 or c.dist >= 0:
                continue
            a, b = roots[c.geom]
            if (a == body and b not in pending) or (b == body and a not in pending):
                return True
        return False

    for body in order:
        start = before[free[body]]
        # Bracket first contact about the supplied height, including starts
        # inside another geometry. Never travel through a detected support.
        blocked = hit(body, start)
        for j in range(1, round(LIMIT / PITCH) + 1):
            z = start + (1 if blocked else -1) * PITCH * j
            if hit(body, z) != blocked:
                break
        else:
            d.qpos[:] = before
            mj.mj_forward(m, d)
            return m.body(body).name
        lo, hi = (z - PITCH, z) if blocked else (z, z + PITCH)
        while hi - lo > 1e-8:
            mid = (lo + hi) / 2
            if hit(body, mid):
                lo = mid
            else:
                hi = mid
        d.qpos[free[body]] = lo
        pending.remove(body)
    mj.mj_forward(m, d)
    return None


def supported(m, d, free, loaded=False):
    """Require a chain of active, upward contacts to welded geometry."""
    fixed = {0}
    robot = m.body("robot0_base").id
    graph = {b: set() for b in free}
    force = np.empty(6)
    for j, c in enumerate(d.contact):
        if c.efc_address < 0 or c.dist >= 0:
            continue
        if loaded:
            mj.mj_contactForce(m, d, j, force)
            if not np.isfinite(force).all() or force[0] <= 0:
                continue
        a, b = m.geom_bodyid[c.geom]
        for target, other, second in ((a, b, False), (b, a, True)):
            root = m.body_rootid[target]
            parent = m.body_rootid[other]
            if (
                root in free
                and root != parent
                and parent != robot
                and vertical_support(c, second)
            ):
                graph[root].add(0 if m.body_weldid[other] == 0 else parent)
    for _ in free:
        fixed.update(x for x, y in graph.items() if y & fixed)
    return sorted(m.body(b).name for b in set(free) - fixed)


def goals(e):
    return failed_predicates(e.env.env, "goal_state"), bool(e.env.check_success())


def neutral(e, free, reference):
    m, d = e.model, e.data
    audit = ContactAudit(m, d)
    q = d.qpos.copy()
    dz = angle = 0.0
    changed = False
    with audit.observe():
        for _ in range(10):
            _, _, done, trunc, info = e.step(e.neutral)
            changed |= goals(e) != reference or bool(info["success"])
            for z in free.values():
                delta = d.qpos[z - 2 : z + 1] - q[z - 2 : z + 1]
                dz = max(dz, float(np.linalg.norm(delta)) * 1000)
                dot = abs(q[z + 1 : z + 5] @ d.qpos[z + 1 : z + 5])
                angle = max(angle, float(np.degrees(2 * np.arccos(min(dot, 1.0)))))
            if done or trunc:
                break
    mj.mj_forward(m, d)
    return {
        "samples": audit.samples,
        "goal_changed": changed or goals(e) != reference,
        "unsupported": supported(m, d, free, loaded=True),
        "displacement_mm": dz,
        "angle_deg": angle,
        "peak_mm": audit.peak_depth_mm(),
        "pair_N": audit.peaks.get("pair_resultant_N", {}).get("value", 0.0),
        "point_N": audit.peaks.get("point_normal_N", {}).get("value", 0.0),
        "warnings": int(d.warning.number.sum()),
    }


def stable(stats):
    return (
        stats["samples"] == 250
        and not stats["goal_changed"]
        and not stats["unsupported"]
        and not stats["warnings"]
        and stats["displacement_mm"] <= 5
        and stats["angle_deg"] <= 5
        and stats["peak_mm"] <= 5
        and max(stats["pair_N"], stats["point_N"]) <= 500
    )


def literal_xy(e):
    """Measure necessary XY bounds separately from upstream truth values."""
    base = e.env.env
    gaps = {}
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] not in ("on", "in"):
            continue
        op, obj, name = atom
        center = e.data.xpos[base.obj_body_id[obj]]
        if name in base.object_sites_dict:
            site = e.data.site(name)
            size = base.object_sites_dict[name].size
            mat = site.xmat.reshape(3, 3)
            diff = center - site.xpos
            if op == "in":
                size = np.abs(mat @ size)
            else:
                # Only use a planar certificate for untilted sites.
                if np.any(mat[:2, 2]):
                    continue
                diff = mat @ diff
            gap = np.max(np.abs(diff[:2]) - size[:2])
        elif op == "on" and name in base.obj_body_id:
            other = e.data.xpos[base.obj_body_id[name]]
            gap = np.linalg.norm(center[:2] - other[:2]) - 0.03
        else:
            continue
        if gap >= 0:
            gaps[":".join(atom)] = 1000 * float(gap)
    return gaps


def alternatives(m, d, free):
    """Reorder the initially colliding free objects without moving other slots."""
    order = order_for(m, d, free)
    roots = m.body_rootid[m.geom_bodyid]
    conflict = set()
    for contact in d.contact:
        a, b = roots[contact.geom]
        if (
            contact.efc_address >= 0
            and contact.dist < 0
            and a != b
            and a in free
            and b in free
        ):
            conflict.update((a, b))
    if len(conflict) > 3:
        raise ValueError("Unplanned component larger than three objects")
    for perm in permutations(sorted(conflict)):
        it = iter(perm)
        alt = [next(it) if b in conflict else b for b in order]
        if alt != order:
            yield alt


def attempt(e, ep, order=None):
    e.reset(ep)
    m, d = e.model, e.data
    free = free_z(m)
    q = d.qpos.copy()
    velocity = d.qvel.copy()
    time = d.time
    fixture = m.body_pos.copy(), m.body_quat.copy()
    boxes = regions(e)
    reference = goals(e)
    initial = missing(e, boxes)
    out = {
        "episode": ep,
        "source": pose_hash(e),
        "outside_xy": [x for x in initial if x in boxes],
        "initial_missing": initial,
        "initial_success": reference[1],
    }
    gaps = literal_xy(e)
    if set(gaps) - set(failed_predicates(e.env.env, "initial_state")):
        raise RuntimeError("A derived XY bound contradicts the original predicate")
    out["literal_xy_mm"] = gaps
    out["support_xy_mm"] = {k: v for k, v in gaps.items() if k not in boxes}
    if not initial and order is None:
        out["orders"] = list(alternatives(m, d, free))
    out["order"] = [m.body(b).name for b in (order or order_for(m, d, free))]
    failure = place(m, d, free, order)
    if failure:
        out["no_bracket"] = failure
        return out
    e.env.set_init_state(e.env.get_sim_state().copy())
    other = np.ones(m.nq, dtype=bool)
    other[list(free.values())] = False
    if not (
        np.array_equal(q[other], d.qpos[other])
        and np.array_equal(velocity, d.qvel)
        and time == d.time
        and np.array_equal(m.body_pos, fixture[0])
        and np.array_equal(m.body_quat, fixture[1])
    ):
        raise RuntimeError("Changed the supplied layout outside free-body Z")
    after = missing(e, boxes)
    if out["outside_xy"] != [x for x in after if x in boxes]:
        raise RuntimeError("Workspace membership changed")
    changed = goals(e) != reference
    unsupported = supported(m, d, free)
    depth = max([0.0] + [-1000 * c.dist for c in d.contact if c.efc_address >= 0])
    out.update(
        candidate=pose_hash(e),
        movement_mm={
            m.body(b).name: float(1000 * (d.qpos[z] - q[z])) for b, z in free.items()
        },
        goal_changed=changed,
        unsupported=unsupported,
        depth_mm=depth,
        missing=after,
        literal=failed_predicates(e.env.env, "initial_state"),
    )
    if (
        reference[1]
        or changed
        or unsupported
        or depth > 0.0001
        or d.warning.number.any()
        or not np.isfinite(d.qacc).all()
    ):
        return out
    # Diagnostics only. A workspace violation or a broken atom is a refusal
    # even when the scene is safe enough to observe for ten control steps.
    out["neutral"] = neutral(e, free, reference)
    out["final_missing"] = missing(e, boxes)
    out["final_literal"] = failed_predicates(e.env.env, "initial_state")
    return out


def audit(job):
    suite, index, episodes = job
    with Libero(suite, index, benchmark=True) as e:
        rows = []
        for ep in episodes:
            first = attempt(e, ep)
            alt = [attempt(e, ep, order) for order in first.pop("orders", [])]
            if any(x["source"] != first["source"] for x in alt):
                raise RuntimeError("Candidate orders used different starting states")
            first["alternatives"] = alt
            rows.append(first)
    del e
    release_models()
    return {"suite": suite, "task": index, "rows": rows}


def verdict(x):
    if "no_bracket" in x:
        return "no_bracket"
    if x["initial_success"] or x["goal_changed"]:
        return "goal"
    if x["unsupported"]:
        return "unsupported"
    if "neutral" not in x:
        return "unsafe"
    if not stable(x["neutral"]):
        return "unstable"
    if x["outside_xy"] or x["missing"] or x["final_missing"]:
        return "placement"
    if x["literal"] or x["final_literal"]:
        return "literal"
    return "passed"


def summary(group):
    rows = group["rows"]
    out = {key: group[key] for key in ("suite", "task")}
    out["sha256"] = hashlib.sha256(
        json.dumps(rows, allow_nan=False, sort_keys=True).encode()
    ).hexdigest()
    out["episodes"] = [r["episode"] for r in rows]
    for key in ("outside_xy", "support_xy_mm", "literal_xy_mm", "neutral"):
        out[key.removesuffix("_mm")] = [r["episode"] for r in rows if r.get(key)]
    out["above_5mm"] = [
        r["episode"] for r in rows if r.get("neutral", {}).get("peak_mm", 0) > 5
    ]
    gaps = [g for x in rows for g in x["support_xy_mm"].values()]
    if gaps:
        out["support_xy_range_mm"] = [min(gaps), max(gaps)]
    out["verdict"] = {}
    out["details"] = []
    for r in rows:
        out["verdict"].setdefault(verdict(r), []).append(r["episode"])
        if not r["initial_missing"] or verdict(r) == "passed":
            out["details"].append(r)
    out["samples"] = sum(r["neutral"]["samples"] for r in rows if "neutral" in r)
    out["warnings"] = sum(r["neutral"]["warnings"] for r in rows if "neutral" in r)
    out["neutral_goal_changed"] = [
        r["episode"] for r in rows if r.get("neutral", {}).get("goal_changed")
    ]
    out["initial_success"] = [r["episode"] for r in rows if r["initial_success"]]
    out["max_abs_z_mm"] = max(
        (abs(z) for x in rows for z in x.get("movement_mm", {}).values()), default=None
    )
    for key in ("displacement_mm", "angle_deg", "peak_mm", "pair_N", "point_N"):
        out[key] = max(
            (x["neutral"][key] for x in rows if "neutral" in x), default=None
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument(
        "--details",
        action="store_true",
        help="Include every trial rather than task summaries",
    )
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for group in pool.imap(audit, rejected()):
            print(
                json.dumps(group if args.details else summary(group), allow_nan=False),
                flush=True,
            )
