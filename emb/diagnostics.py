"""Report active contact depth and force without changing the trajectory."""

import mujoco as mj
import numpy as np


def deepest(e):
    m, d = e.model, e.data
    if not d.ncon:
        return {}
    ids = np.flatnonzero((d.contact.efc_address >= 0) & (d.contact.dist < 0))
    if not len(ids):
        return {}
    i = int(ids[np.argmin(d.contact.dist[ids])])
    c = d.contact[i]
    result = {
        "step": e.steps,
        "bodies": [
            m.body(m.geom_bodyid[g]).name
            if g >= 0
            else mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, int(i))
            for g, i in zip(c.geom, c.flex, strict=True)
        ],
        "depth_mm": float(-1000 * c.dist),
    }
    repaired_reset = e.steps == 0 and getattr(e, "physics", None) in (
        "contact_repair",
        "force_control",
    )
    if not repaired_reset and not getattr(e, "stale_contact_forces", False):
        f = np.zeros(6)
        mj.mj_contactForce(m, d, i, f)
        result["normal_N"] = float(f[0])
    result["sliding"] = float(c.friction[0])
    return result


def resolve_support(e, tolerance=0.005):
    """Project deeply embedded free objects out of horizontal supports.

    Hold xy, orientation, robot, fixtures and velocities fixed. Roll back if a
    correction creates or increases a non-support overlap beyond tolerance.
    Returns a new observation and a log of applied vertical shifts (metres).
    """
    m, d = e.model, e.data
    free = {
        int(b): int(m.jnt_qposadr[j])
        for j, b in enumerate(m.jnt_bodyid)
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
    }
    supports = {
        "floor",
        "table",
        "living_room_table",
        "coffee_table",
        "kitchen_table",
        "study_table",
    }
    state = e.env.get_sim_state().copy()

    def collisions():
        shifts = {}
        other = {}
        for c in d.contact:
            if c.efc_address < 0 or c.dist >= 0:
                continue
            a, b = m.geom_bodyid[c.geom]
            n = c.frame[2]
            if n < 0:
                a, b, n = b, a, -n
            root = int(m.body_rootid[b])
            if (
                n > 0.995
                and root in free
                and m.body(a).name.removesuffix("_col") in supports
            ):
                shifts[root] = max(shifts.get(root, 0), float(-c.dist / n))
            else:
                pair = tuple(sorted(map(int, c.geom)))
                other[pair] = max(other.get(pair, 0), float(-c.dist))
        return shifts, other

    shifts, before = collisions()
    kept = {}
    for b, depth in shifts.items():
        if not tolerance < depth < 0.1:
            continue
        addr = 3 + free[b]
        state[addr] += depth
        e.env.set_init_state(state)
        _, after = collisions()
        if any(v > max(tolerance, before.get(k, 0) + 1e-6) for k, v in after.items()):
            state[addr] -= depth
            e.env.set_init_state(state)
        else:
            kept[m.body(b).name] = depth
            before = after
    return e.env.set_init_state(state), kept
