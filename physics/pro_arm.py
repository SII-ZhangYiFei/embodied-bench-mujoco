"""Velocity damper for non-grasping proximal links, upstream of FER actuation."""

import mujoco as mj
import numpy as np


def envelope(gap):
    """Proximity threshold in m/s. Negative values permit an earlier braking response."""
    return max(-0.04, 9.0 * (gap - 0.005))


def install(env):
    m, d = env.model, env.data
    ctrl = env.env.robots[0].controller
    proximal = [m.body(f"robot0_link{i}").id for i in range(4, 6)]
    avoid = (m.body_rootid[m.geom_bodyid] != m.body("robot0_base").id) | (
        m.geom_bodyid == m.body("robot0_link1").id
    )
    arm = np.isin(m.geom_bodyid, proximal) & (
        (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    )
    dofs = m.jnt_dofadr[[m.joint(f"robot0_joint{i}").id for i in range(1, 8)]]
    if len(set(dofs)) != 7 or not arm.any():
        raise ValueError("Expected seven Panda revolute joints and collision meshes")
    temp = mj.MjData(m)
    jac, other = np.empty((2, 3, m.nv))
    report = {"limited_samples": 0, "near_steps": 0}
    goal, run = ctrl.set_goal, ctrl.run_controller
    constraints = []

    def update(*args, **kwargs):
        out = goal(*args, **kwargs)
        constraints.clear()
        for field in (
            "xpos",
            "xipos",
            "ximat",
            "subtree_com",
            "xmat",
            "xquat",
            "geom_xpos",
            "geom_xmat",
        ):
            getattr(temp, field)[:] = getattr(d, field)
        gap, margin = m.geom_gap[arm].copy(), m.body_margin[proximal].copy()
        try:
            m.geom_gap[arm] = 0.065
            m.body_margin[proximal] = 0.065
            mj.mj_collision(m, temp)
        finally:
            m.geom_gap[arm] = gap
            m.body_margin[proximal] = margin
        closest = {}
        for con in temp.contact:
            a, b = con.geom
            if arm[a] and avoid[b]:
                g, sign = a, 1
            elif arm[b] and avoid[a]:
                g, sign = b, -1
            else:
                continue
            if con.dist > 0.065:
                continue
            key = tuple(m.geom_bodyid[con.geom])
            if key not in closest or closest[key][0].dist > con.dist:
                closest[key] = con, g, sign
        for con, g, sign in closest.values():
            mj.mj_jac(m, d, jac, None, con.pos, m.geom_bodyid[g])
            b = con.geom[1 if sign == 1 else 0]
            mj.mj_jac(m, d, other, None, con.pos, m.geom_bodyid[b])
            # Project only velocities due to the robot. A moving object by itself
            # should not brake the arm, and base yaw cancels in a self approach.
            j = (sign * con.frame[:3]) @ (jac[:, dofs] - other[:, dofs])
            if j @ j < 0.0025:
                continue
            row = np.linalg.solve(ctrl.mass_matrix, j)
            if row @ j > 1e-6:
                constraints.append((j, row, envelope(con.dist)))
        report["near_steps"] += int(bool(constraints))
        return out

    def control():
        command = run()
        if constraints:
            speed = ctrl.joint_vel
            bias = ctrl.torque_compensation
            for j, row, v in constraints:
                q = j @ speed
                if q > max(0.02, v) or (row @ (command - bias) > 0.4 and q > v - 0.04):
                    report["limited_samples"] += 1
                    return bias - 15.0 * (ctrl.mass_matrix @ speed)
        return command

    ctrl.set_goal = update
    ctrl.run_controller = control
    return report
