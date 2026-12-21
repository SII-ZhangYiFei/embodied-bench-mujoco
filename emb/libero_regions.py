"""Optional checks against workspace sampling rectangles in the released BDDL."""

import mujoco as mj
import numpy as np


def regions(e):
    base = e.env.env
    result = {}
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] != "on":
            continue
        _, obj, name = atom
        region = base.parsed_problem["regions"].get(name)
        if not region or not region["ranges"]:
            continue
        if (
            region["target"] in base.objects_dict
            or region["target"] in base.fixtures_dict
        ):
            continue
        # Initializers sample a workspace rectangle, then apply PRO pose deltas.
        offset = np.array(base.workspace_offset[:2], dtype=float)
        pose = e.cfg.get("initial_pose", {})
        if obj in pose.get("target", []):
            offset += np.asarray(pose["delta_xy"], float)
        bounds = np.asarray(region["ranges"], float).reshape(-1, 2, 2) + offset
        result[":".join(atom)] = (int(base.obj_body_id[obj]), bounds)
    return result


def inside(point, bounds):
    return bool(
        np.any(
            np.all(
                (point >= bounds[:, 0] - 1e-9) & (point <= bounds[:, 1] + 1e-9), axis=1
            )
        )
    )


def missing(e, boxes):
    base = e.env.env
    absent = []
    for atom in base.parsed_problem["initial_state"]:
        key = ":".join(atom)
        if key in boxes:
            body, bounds = boxes[key]
            passed = inside(e.data.xpos[body, :2], bounds)
        else:
            passed = base._eval_predicate(atom)
        if not passed:
            absent.append(key)
    return absent


def adjust(e, boxes, obs):
    """Bound horizontal corrections to 15 mm and preserve hard contact clearance."""
    m, d = e.model, e.data
    free = {}
    for b, bounds in boxes.values():
        j = m.body_jntadr[b]
        if j < 0 or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE or len(bounds) != 1:
            continue
        free[b] = (m.jnt_qposadr[j], bounds[0])
    if not any(not inside(d.xpos[b, :2], bb[None]) for b, (_, bb) in free.items()):
        return obs, {}
    start = d.qpos.copy()
    state = e.env.get_sim_state().copy()
    roots = m.body_rootid[m.geom_bodyid]
    for _ in range(36):
        for i, bb in free.values():
            d.qpos[i : i + 2] = np.clip(d.qpos[i : i + 2], bb[0] + 1e-6, bb[1] - 1e-6)
        mj.mj_fwdPosition(m, d)
        collisions = [c for c in d.contact if c.efc_address >= 0 and c.dist < -1e-7]
        if not collisions:
            break
        c = min(collisions, key=lambda x: x.dist)
        a, b = map(int, roots[c.geom])
        direction = c.frame[:2].copy()
        if (
            a == b
            or (a not in free and b not in free)
            or np.linalg.norm(direction) < 0.55
        ):
            break
        shift = (
            direction
            * (-c.dist + 0.0001)
            / ((direction @ direction) * ((a in free) + (b in free)))
        )
        for body, sign in ((a, -1), (b, 1)):
            if body in free:
                i = free[body][0]
                d.qpos[i : i + 2] += sign * shift
    if collisions and getattr(e, "support_v2", False):
        from .libero_seat import recover_pair

        if recover_pair(e, free, start):
            collisions = []
            e.clearance["pair_search"] = True
    changes = {
        b: d.qpos[i : i + 2] - start[i : i + 2]
        for b, (i, _) in free.items()
        if np.any(d.qpos[i : i + 2] != start[i : i + 2])
    }
    good = not collisions and all(np.linalg.norm(v) <= 0.015 for v in changes.values())
    if good:
        # Verify a horizontal support is still present under each displaced body.
        for b in changes:
            i = free[b][0]
            z = d.qpos[i + 2]
            d.qpos[i + 2] = z - 0.0021
            mj.mj_fwdPosition(m, d)
            supported = any(
                c.efc_address >= 0
                and c.dist < 0
                and (
                    (roots[c.geom2] == b and c.frame[2] > 0.98)
                    or (roots[c.geom1] == b and c.frame[2] < -0.98)
                )
                for c in d.contact
            )
            d.qpos[i + 2] = z
            if not supported:
                good = False
                break
    if not good:
        return e.env.set_init_state(state), {}
    state[1 : 1 + m.nq] = d.qpos
    return e.env.set_init_state(state), {
        m.body(b).name: np.round(v * 1000, 6).tolist() for b, v in changes.items()
    }
