"""Opt-in projected Pro layouts. Original vectors and all v3 checks stay intact."""

import mujoco as mj
import numpy as np

from emb.libero_clearance import ClearanceRejected
from emb.libero_regions import missing, regions
from emb.libero_seat import vertical_support
from physics.libero_demo import pose_hash
from physics.libero_reset_recovery import free_z, goals, neutral, stable


def offsets(delta, attached):
    """Retain yaw and prefer the prescribed displacement norm on open surfaces."""
    if delta is None:
        return
    if not attached:
        for a in (15, 30, 45, 60, 75, 90):
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            for t in (-s, s):
                yield np.array([[c, -t], [t, c]]) @ delta
    else:
        for scale in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            yield delta * scale
        for fraction in (0.125, 0.0625, 0.03125, 0.015625):
            for sign in (-1, 1):
                yield sign * np.array([-delta[1], delta[0]]) * fraction


def projected(e, state, i, free, fraction):
    """Fit a released vector to its own rectangles and carry its supported children."""
    base = e.env.env
    values = state[i].copy()
    moves = {}
    boxes = regions(e)
    for key, (body, bb) in boxes.items():
        if body not in free or len(bb) != 1:
            continue
        offset = free[body] - 1
        center = values[offset : offset + 2]
        if key.split(":")[1] in e.cfg.get("initial_pose", {}).get("target", []):
            bb = bb - np.asarray(e.cfg["initial_pose"]["delta_xy"], float)
        lo, hi = bb[0]
        pad = np.minimum((hi - lo) / 2, 0.0001)
        near = np.clip(center, lo + pad, hi - pad)
        moves[body] = near + fraction * ((lo + hi) / 2 - near) - center
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] != "on" or ":".join(atom) in boxes:
            continue
        parent = base.obj_body_id.get(atom[2])
        child = base.obj_body_id.get(atom[1])
        if parent in moves and child in free:
            moves[child] = moves[parent]
    for body, v in moves.items():
        start = free[body] - 1
        values[start : start + 2] += v
    return values


def mm(delta):
    return None if delta is None else (1000 * delta).tolist()


def drawer_support(e, name):
    """An open drawer on a horizontal slider can transmit a vertical load."""
    m, d, base = e.model, e.data, e.env.env
    b = m.body(name).id
    for atom in base.parsed_problem["initial_state"]:
        if (
            atom[0] != "in"
            or base.obj_body_id[atom[1]] != b
            or not base._eval_predicate(atom)
        ):
            continue
        parent = base.obj_body_id[base.object_states_dict[atom[2]].parent_name]
        for i, c in enumerate(d.contact):
            if c.efc_address < 0 or c.dist >= 0:
                continue
            first, second = m.geom_bodyid[c.geom]
            if b not in (first, second):
                continue
            other = first if b == second else second
            if m.body_rootid[other] != parent or not vertical_support(c, b == second):
                continue
            welded = m.body_weldid[other]
            j = m.body_jntadr[welded]
            if (
                m.body_jntnum[welded] != 1
                or m.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE
                or abs(d.xaxis[j, 2]) > 1e-8
                or m.body_weldid[m.body_parentid[welded]] != 0
            ):
                continue
            force = np.zeros(6)
            mj.mj_contactForce(m, d, i, force)
            if force[0] > 0:
                return True
    return False


def settling(e, free):
    stats = neutral(e, free, goals(e))
    drawers = [name for name in stats["unsupported"] if drawer_support(e, name)]
    stats["drawer_support"] = drawers
    stats["unsupported"] = [
        name for name in stats["unsupported"] if name not in drawers
    ]
    stats["missing"] = missing(e, regions(e))
    return stats


def separate(e, episode):
    """A stove swapped into the cream-cheese site can prop up the plate rim."""
    boxes = {k.split(":")[1]: v for k, v in regions(e).items()}
    stove, s = boxes["flat_stove_1"]
    plate, p = boxes["plate_1"]
    m = e.model
    if (
        m.body_weldid[stove] != 0
        or m.body_parentid[stove] != 0
        or len(s) != 1
        or len(p) != 1
    ):
        return False
    y = free_z(m)[plate]
    e.states[episode, y] = p[0, 0, 1] + 0.0001
    ref = e._first_fixtures
    e._first_fixtures = ref[0].copy(), ref[1]
    e._first_fixtures[0][stove, 1] = s[0, 1, 1] - 0.0001
    return True


def reset(e, episode=0):
    """Try v3 verbatim first. Only repair failed Pro layouts, never resample."""
    if not e.reset_v3 or not e.benchmark:
        raise ValueError("Requires benchmark=True, reset_v3=True")
    config = e.cfg
    pose = config.get("initial_pose")
    delta = np.asarray(pose["delta_xy"], float) if pose else None
    report = {
        "mode": "unchanged",
        "requested_xy_mm": mm(delta),
        "applied_xy_mm": mm(delta),
        "shift_mm": {},
        "attempts": 1,
        "source_passive": False,
    }
    try:
        obs = e.reset(episode)
    except ClearanceRejected as exc:
        report["mode"] = "rejected"
        report["v3_reason"] = str(exc)
        e.clearance["reset_v4"] = report
        if e.family != "pro" or e.states is None or set(config) - {"initial_pose"}:
            raise
    else:
        e.clearance["reset_v4"] = report
        return obs
    report["v3_sha256"] = pose_hash(e)
    report["v3_literal_failed"] = e.clearance["strict"]["literal_initial_failed"]
    states = e.states
    m, d = e.model, e.data
    free = free_z(m)
    origin = {b: states[episode, z - 1 : z + 2].copy() for b, z in free.items()}
    attached = False
    if pose:
        target = pose["target"][0]
        b = e.env.env.obj_body_id[target]
        if b not in free:
            raise ClearanceRejected("Fixed target")
        origin[b][:2] += delta
        attached = b not in {body for body, bb in regions(e).values()}
    previous = e.clearance["strict"]["goal_failed_before"]
    report["source_passive"] = not previous
    if not previous and not pose:
        raise ClearanceRejected("No initial perturbation to repair a passive source")
    report["source_goal_failed"] = previous
    fixtures = e._first_fixtures
    swap = any(
        k.startswith("on:flat_stove_1:main_table_cream_cheese_region")
        for k in regions(e)
    )
    candidates = [] if attached else [(delta, f) for f in (0, 0.4, 0.8)]
    if swap:
        candidates += [(delta, None)]
    for proposed in offsets(delta, attached):
        candidates.extend((proposed, f) for f in ((0,) if attached else (0, 0.4)))
    try:
        e.states = states.copy()
        for applied, fraction in candidates:
            if pose:
                e.cfg = {
                    **config,
                    "initial_pose": {**pose, "delta_xy": list(map(str, applied))},
                }
            e.states[episode] = projected(e, states, episode, free, fraction or 0)
            if fraction is None and not separate(e, episode):
                continue
            report["attempts"] += 1
            try:
                obs = e.reset(episode)
            except ClearanceRejected:
                continue
            if previous and e.clearance["strict"]["goal_failed_after"] != previous:
                e._clearance_ready = False
                continue
            digest = pose_hash(e)
            stats = settling(e, free)
            if not stable(stats) or stats["missing"]:
                e._clearance_ready = False
                continue
            obs = e.reset(episode)
            if pose_hash(e) != digest:
                e._clearance_ready = False
                raise RuntimeError("Reset did not reproduce the checked start")
            report["settling"] = stats
            report.update(
                mode="offset"
                if pose and not np.array_equal(applied, delta)
                else "region",
                applied_xy_mm=mm(applied),
                shift_mm={
                    m.body(b).name: mm(d.qpos[z - 2 : z + 1] - origin[b])
                    for b, z in free.items()
                },
            )
            if pose:
                target_shift = report["shift_mm"][
                    m.body(e.env.env.obj_body_id[target]).name
                ]
                report["realized_xy_mm"] = (1000 * delta + target_shift[:2]).tolist()
                report["yaw_rad"] = float(pose["yaw"][0])
            if fraction is None:
                b = m.body("flat_stove_1_main").id
                report["shift_mm"][m.body(b).name] = mm(m.body_pos[b] - fixtures[0][b])
            e.clearance["reset_v4"] = report
            return obs
    finally:
        e.states = states
        e.cfg = config
        e._first_fixtures = fixtures
        if report["mode"] == "rejected":
            e._clearance_ready = False
    e._clearance_ready = False
    e.clearance["reset_v4"] = report
    raise ClearanceRejected(f"Episode {episode}: no valid projected placement")


def scan(row):
    """Rebuild the full v3 digest and independently check the admitted v4 poses."""
    from emb.libero import Libero
    from physics.libero_demo import release_models
    from physics.libero_reset_v3 import summarize

    suite, task = row["suite"], row["task"]
    repaired = []
    before = {}
    starts = set()
    with Libero(suite, task, benchmark=True, reset_v3=True, hardware_control=True) as e:
        for i in range(50):
            reset(e, i)
            r = e.clearance["reset_v4"]
            literal = e.clearance["strict"]["literal_initial_failed"]
            pose = pose_hash(e)
            if e.steps or not e._clearance_ready or e.env.check_success():
                raise RuntimeError(f"Invalid reset {suite}/{task}/{i}")
            starts.add(pose)
            if r["mode"] == "unchanged":
                before[i] = [pose, "", literal]
                continue
            before[i] = [r["v3_sha256"], r["v3_reason"], r["v3_literal_failed"]]
            repaired.append(
                {
                    "suite": suite,
                    "task": task,
                    "episode": i,
                    "initial_sha256": pose,
                    "entry_mm": e.clearance["strict"]["depth_mm"],
                    "literal_initial_failed": literal,
                    "goal_failed_after": e.clearance["strict"]["goal_failed_after"],
                    **{
                        k: v
                        for k, v in r.items()
                        if k not in ("v3_literal_failed", "v3_reason")
                    },
                }
            )
    del e
    release_models()
    if summarize(suite, task, before) != row or len(starts) != 50:
        raise RuntimeError(f"Unexpected v3 records or repeated v4 pose {suite}/{task}")
    return {
        "suite": suite,
        "task": task,
        "v3_records_sha256": row["records_sha256"],
        "unchanged": 50 - len(repaired),
        "repaired": repaired,
    }


def main():
    import argparse
    import json
    from multiprocessing import get_context

    from physics.libero_reset_recovery import PANEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--affected", action="store_true", help="Only tasks with a prior refusal"
    )
    parser.add_argument(
        "--rows", action="store_true", help="Print only the repaired episodes"
    )
    args = parser.parse_args()
    jobs = [
        r
        for r in map(json.loads, PANEL.read_text().splitlines())
        if r["suite"].startswith("pro_") and (not args.affected or r["rejected"])
    ]
    with get_context("spawn").Pool(args.workers, maxtasksperchild=12) as workers:
        for group in workers.imap(scan, jobs):
            for row in group["repaired"] if args.rows else [group]:
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True
                )


if __name__ == "__main__":
    main()
