"""Refine a coarse 2 mm vertical sweep for contact-dependent BDDL support atoms."""

import itertools

import mujoco as mj
import numpy as np


def seat(env, boxes, obs):
    """Approach the first active, upward contact with a support, retaining XY and orientation."""
    base = env.env.env
    m, d = env.model, env.data
    roots = m.body_rootid[m.geom_bodyid]
    pending = []
    for atom in base.parsed_problem["initial_state"]:
        if atom[0] != "on" or ":".join(atom) in boxes or base._eval_predicate(atom):
            continue
        b = base.obj_body_id.get(atom[1])
        if b is None:
            continue
        joint = m.body_jntadr[b]
        if joint < 0 or m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            continue
        pending.append((d.xpos[b, 2], int(b), int(m.jnt_qposadr[joint]) + 2, atom))
    changed = {}
    for _, b, z, atom in sorted(pending):
        if base._eval_predicate(atom):
            continue
        old = d.qpos[z]

        def hit(drop, b=b, z=z, old=old):
            d.qpos[z] = old - drop
            mj.mj_fwdPosition(m, d)
            return [
                c
                for c in d.contact
                if c.efc_address >= 0 and c.dist < 0 and b in roots[c.geom]
            ]

        lo, hi = 0.0, 0.0021
        try:
            if hit(0) or not hit(hi):
                continue
            while hi - lo > 1e-8:
                mid = (lo + hi) / 2
                if hit(mid):
                    hi = mid
                else:
                    lo = mid
            touching = hit(hi)
            # A curved rim can be a support even when locally inclined.
            # Require the up direction to lie inside the conservative circular
            # friction cone; the unmodified upstream atom must also pass.
            if not any(vertical_support(c, roots[c.geom2] == b) for c in touching):
                continue
            if not base._eval_predicate(atom):
                continue
            changed[m.body(b).name] = float(-hi * 1000)
            old -= hi
        finally:
            d.qpos[z] = old
            mj.mj_fwdPosition(m, d)
    if changed:
        obs = env.env.set_init_state(env.env.get_sim_state().copy())
    return obs, changed


def configure_floor(env):
    """Use a progressive pad / floor impedance and clip unachievable downward OSC requests."""
    m, d = env.model, env.data
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    planes = (
        active
        & (m.geom_type == mj.mjtGeom.mjGEOM_PLANE)
        & (m.body_weldid[m.geom_bodyid] == 0)
        & (d.geom_xmat[:, 8] > 1 - 1e-8)
        # Room floors far below a tabletop are not manipulation surfaces.
        & (np.abs(d.geom_xpos[:, 2] - env.env.env.workspace_offset[2]) <= 0.05)
    )
    log = env.clearance["support_v2"]
    log["floor_planes"] = int(planes.sum())
    if not np.isclose(m.opt.timestep, 0.002):
        raise ValueError("Expected 2 ms simulation step")
    if not planes.any():
        # Horizontal tabletop collision boxes at the sampled workspace height.
        z = d.geom_xpos[:, 2] + m.geom_size[:, 2]
        tables = (
            active
            & (m.geom_type == mj.mjtGeom.mjGEOM_BOX)
            & (m.body_weldid[m.geom_bodyid] == 0)
            & (d.geom_xmat[:, 8] > 1 - 1e-8)
            & (np.abs(z - env.env.env.workspace_offset[2]) < 0.001)
            & (np.min(m.geom_size[:, :2], axis=1) >= 0.2)
            & (m.geom_solref[:, 0] > 0.008)
        )
        m.geom_solref[tables, 0] = 0.008
        log["table_supports"] = int(tables.sum())
        return
    robot = env.env.robots[0]
    arm = active & (m.body_rootid[m.geom_bodyid] == m.body("robot0_base").id)
    for mask, width in ((planes, 0.0016), (arm, 0.0037)):
        m.geom_solref[mask, 0] = 0.004
        m.geom_solimp[mask, :] = [0.05, 0.99, width, 0.5, 2.0]
    # The gripper site is above the end of the pads. Clamp the world-z
    # target, never the actual hand state or the policy action array.
    min_z = float(d.geom_xpos[planes, 2].max() + 0.010)
    log.update(min_goal_z_m=min_z, limited_goals=0)
    ctrl = robot.controller
    if ctrl.interpolator_pos is not None:
        raise ValueError("Expected direct OSC position goals")
    upstream = getattr(ctrl, "_support_set_goal", ctrl.set_goal)
    ctrl._support_set_goal = upstream

    def set_goal(*args, **kwargs):
        result = upstream(*args, **kwargs)
        if ctrl.goal_pos[2] < min_z:
            ctrl.goal_pos[2] = min_z
            log["limited_goals"] += 1
        return result

    ctrl.set_goal = set_goal


def vertical_support(contact, second):
    up = float(contact.frame[2]) * (1 if second else -1)
    mu = min(contact.friction[:2]) if contact.dim >= 3 else 0.0
    return up > 0 and np.linalg.norm(contact.frame[:2]) <= up * mu


def recover_pair(env, free, start):
    """Search the conflicting pair's valid rectangles when normal descent jams."""
    m, d = env.model, env.data
    d.qpos[:] = start
    for addr, bounds in free.values():
        xy = d.qpos[addr : addr + 2]
        xy[:] = np.clip(xy, bounds[0] + 1e-6, bounds[1] - 1e-6)
        if np.linalg.norm(xy - start[addr : addr + 2]) > 0.015:
            return False
    mj.mj_fwdPosition(m, d)
    roots = m.body_rootid[m.geom_bodyid]
    touching = [c for c in d.contact if c.efc_address >= 0 and c.dist < -1e-7]
    if not touching:
        return True
    a, b = map(int, roots[min(touching, key=lambda c: c.dist).geom])
    if a == b or a not in free or b not in free:
        return False

    def candidates(body):
        i, box = free[body]
        grid = np.linspace(box[0] + 1e-6, box[1] - 1e-6, 9)
        return [
            (float(np.linalg.norm(x - start[i : i + 2])), x)
            for x in itertools.product(*grid.T)
            if np.linalg.norm(x - start[i : i + 2]) <= 0.015
        ]

    pairs = itertools.product(candidates(a), candidates(b))
    left, right = free[a][0], free[b][0]
    for (_, x), (_, y) in sorted(pairs, key=lambda pair: pair[0][0] + pair[1][0]):
        d.qpos[left : left + 2] = x
        d.qpos[right : right + 2] = y
        mj.mj_fwdPosition(m, d)
        if not any(c.efc_address >= 0 and c.dist < -1e-7 for c in d.contact):
            return True
    return False
