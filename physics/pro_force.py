"""Opt-in Pro protection on top of the LP50 hardware and wrist controls."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from emb.control import FER_SPEED


@dataclass
class Guard:
    """Count 50 ms commands affected, not individual substeps or contacts."""

    approach: int = 0
    loaded: int = 0

    def summary(self):
        return {"approach": self.approach, "loaded": self.loaded}


def allowance(gap, closing):
    """Maximum inward target for a measured approach within ~55 ms."""
    if not np.isfinite(gap) or not np.isfinite(closing):
        raise ValueError("Expected a finite gap and closing speed")
    if closing <= 0.075 or gap > 0.055 * closing:
        return None
    return 0.008 + 0.3 * max(0.0, gap - 0.05 * closing)


def install(e):
    """Install once, after a reference reset and wrist damping. Preserve FER limits."""
    from scipy.spatial.transform import Rotation

    m, d, c = e.model, e.data, e.env.robots[0].controller
    if not np.isclose(m.opt.timestep, 0.002):
        raise ValueError("Expected 2 ms LP50 dynamics")
    if c.interpolator_pos is not None or c.interpolator_ori is not None:
        raise ValueError("Expected direct OSC targets")
    roots = m.body_rootid[m.geom_bodyid]
    free = np.isin(roots, m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE])
    robot = roots == m.body("robot0_base").id
    fixture = ~free & ~robot
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    hand = (
        robot
        & active
        & np.array(
            [
                m.body(b).name.startswith(("gripper0_", "robot0_link7", "robot0_link6"))
                for b in m.geom_bodyid
            ]
        )
    )
    if not hand.any():
        raise ValueError("Missing hand collisions")
    bodies = np.unique(m.geom_bodyid[hand])
    # Only broaden the non-integrated collision query, never the live contacts.
    probe = mj.MjData(m)
    jhand, jfixture = np.empty((2, 3, m.nv))
    upstream = c.set_goal
    run = c.run_controller
    guard = Guard()
    brake = False
    loaded = False

    def goal(*args, **kwargs):
        nonlocal brake, loaded
        brake = loaded = False
        result = upstream(*args, **kwargs)
        for name in (
            "xpos",
            "xipos",
            "ximat",
            "subtree_com",
            "xmat",
            "xquat",
            "geom_xpos",
            "geom_xmat",
        ):
            getattr(probe, name)[:] = getattr(d, name)
        gap, margin = m.geom_gap[hand].copy(), m.body_margin[bodies].copy()
        try:
            m.geom_gap[hand] = 0.04
            m.body_margin[bodies] = 0.04
            mj.mj_collision(m, probe)
        finally:
            m.geom_gap[hand] = gap
            m.body_margin[bodies] = margin
        turn = Rotation.from_matrix(c.goal_ori @ c.ee_ori_mat.T).as_rotvec()
        delta = c.goal_pos - c.ee_pos
        approach = False
        # robosuite calls sim.forward() before _pre_action. The current
        # force rows correspond to d.contact, not the separate probe.
        forces = {}
        force = np.empty(6)
        for i, con in enumerate(d.contact):
            if con.efc_address < 0:
                continue
            a, b = con.geom
            if hand[a] and fixture[b]:
                key = (a, b)
            elif hand[b] and fixture[a]:
                key = (b, a)
            else:
                continue
            mj.mj_contactForce(m, d, i, force)
            forces[key] = forces.get(key, 0.0) + force[0]
        for contact in probe.contact:
            a, b = contact.geom
            if hand[a] and fixture[b]:
                g, f = a, b
                normal = contact.frame[:3]
            elif fixture[a] and hand[b]:
                g, f = b, a
                normal = -contact.frame[:3]
            else:
                continue
            mj.mj_jac(m, d, jhand, None, contact.pos, m.geom_bodyid[g])
            mj.mj_jac(m, d, jfixture, None, contact.pos, m.geom_bodyid[f])
            closing = normal @ (jhand - jfixture) @ d.qvel
            press = forces.get((g, f), 0.0) > 135
            allowed = 0.005 if press else allowance(contact.dist, closing)
            if allowed is None:
                continue
            inward = normal @ (delta + np.cross(turn, contact.pos - c.ee_pos))
            if inward > allowed:
                delta -= normal * (inward - allowed)
                if press:
                    loaded = True
                else:
                    approach = True
        if approach or loaded:
            c.goal_pos = c.ee_pos + delta
            guard.approach += int(approach)
            guard.loaded += int(loaded)
        return result

    def control():
        nonlocal brake, loaded
        request = run()
        if not brake and (
            np.max(np.abs(request[:4])) > 110.0
            or c.ee_pos_vel @ c.ee_pos_vel > 0.39**2
            or np.any(np.abs(c.joint_vel) > 0.75 * FER_SPEED)
        ):
            brake = True
            if not loaded:
                loaded = True
                guard.loaded += 1
        if brake:
            # Ideal unconstrained acceleration is -12 qdot. The outer FER
            # wrapper still enforces effort, speed and torque slew limits.
            return c.torque_compensation - 12.0 * (c.mass_matrix @ c.joint_vel)
        return request

    c.set_goal = goal
    c.run_controller = control
    return guard
