"""Opt-in compliant contacts for LIBERO trajectory transfers."""

import mujoco as mj
import numpy as np


class ContactGuard:
    def __init__(self, model, *, light_grasp=False):
        self.light_grasp = light_grasp
        self.require_close = True
        self.close_command = False
        self.ref = model.geom_solref.copy()
        self.imp = model.geom_solimp.copy()
        self.probe = mj.MjData(model)

    def restore(self, m):
        m.geom_solref[:] = self.ref
        m.geom_solimp[:] = self.imp

    def apply(self, env, *, _audit_omit=None):
        # Offline component ablation only. Ordinary environments always
        # install all three protections together.
        if _audit_omit not in (None, "approach", "pressure", "joint"):
            raise ValueError("Unknown contact protection")
        m, d = env.model, env.data
        if (
            not np.isclose(m.opt.timestep, 0.002)
            or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        ):
            raise ValueError("Expected a 2 ms elliptic LIBERO model")
        mask = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (
            m.geom_solref[:, 0] > 0
        )
        # The pinned Panda model places the seven arm coordinates first.
        if m.nv < 7 or not np.all(
            m.body_rootid[m.dof_bodyid[:7]] == m.body("robot0_base").id
        ):
            raise ValueError("Expected the seven Panda arm DOFs first")
        arm = m.body_rootid[m.geom_bodyid] == m.body("robot0_base").id
        # Respect separately selected compliant packets and sponges.
        for change in env.compliance:
            mask[m.body_rootid[m.geom_bodyid] == m.body(change["body"]).id] = False
        m.geom_solref[mask, 0] = 0.004
        m.geom_solimp[mask, :] = [0.06, 0.99, 0.0016, 0.5, 2.0]
        m.geom_solimp[mask & arm, :] = [0.01, 0.99, 0.0037, 0.5, 3.0]
        report = env.contact_report = {
            "changed": int(mask.sum()),
            "brakes": 0,
            "max_load_N": 0.0,
            "approaches": 0,
            "unloads": 0,
            "joint_brakes": 0,
        }
        if self.light_grasp:
            self.close_command = False
            # The palm, fixtures, table and overhead contacts retain the
            # normal guard. Only fingers approaching free objects within 30 degrees of horizontal
            # have extra authority before the hand starts to carry a load.
            finger = np.array(
                [
                    model_body.name.startswith("gripper0_")
                    and "finger" in model_body.name
                    for model_body in (m.body(i) for i in range(m.nbody))
                ]
            )
            report["light_grasp_relaxations"] = 0
        controller = env.env.robots[0].controller
        run = controller.run_controller
        probe = self.probe
        J = np.zeros((3, m.nv))
        gap = m.geom_gap.copy()
        bmargin = m.body_margin.copy()
        broot = np.unique(m.geom_bodyid[mask & arm])
        active = mask & arm
        movable = np.isin(
            m.body_rootid[m.geom_bodyid],
            m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE],
        )
        y = np.zeros((1, m.nv))
        x = np.zeros_like(y)
        last = 0.0

        def brake():
            # robosuite has just called mj_forward. The normal force on each
            # elliptic contact is the first row at its EFC address.
            nonlocal last
            request = run()
            adr = d.contact.efc_address
            adr = adr[(adr >= 0) & arm[d.contact.geom].any(axis=1)]
            load = float(d.efc_force[adr].sum())
            # Extrapolate only a rising load over a short simulation window.
            forecast = load + 6 * max(load - last, 0.0)
            last = load
            report["max_load_N"] = max(report["max_load_N"], load)
            if _audit_omit == "pressure":
                # Retain the measured peak but disable all load feedback,
                # including its tightening of the proximity speed limits.
                load = forecast = 0.0
            if load > 55.0:
                report["brakes"] += 1
                bias = controller.torque_compensation
                request = bias + (request - bias) * (55 / load)
            # Use separate collision data, including the inertial frames for
            # the bounding volume hierarchy. Never let the 25 mm proximity
            # probes appear as physical contacts or enter success predicates.
            probe.xpos[:] = d.xpos
            probe.xipos[:] = d.xipos
            probe.ximat[:] = d.ximat
            probe.subtree_com[:] = d.subtree_com
            probe.xmat[:] = d.xmat
            probe.xquat[:] = d.xquat
            probe.geom_xpos[:] = d.geom_xpos
            probe.geom_xmat[:] = d.geom_xmat
            try:
                m.geom_gap[active] = 0.025
                m.body_margin[broot] = 0.025
                mj.mj_collision(m, probe)
            finally:
                m.geom_gap[:] = gap
                m.body_margin[:] = bmargin
            delta = 0.0
            correction = None
            for idx in np.flatnonzero(arm[probe.contact.geom].sum(axis=1) == 1):
                c = probe.contact[idx]
                side = int(arm[c.geom[1]])
                b = m.geom_bodyid[c.geom[side]]
                mj.mj_jac(m, d, J, None, c.pos, b)
                normal = c.frame[:3] * (2 * side - 1)
                descent = normal @ J[:, :7]
                limit = (
                    (0.155 + 14 * max(0.0, c.dist))
                    if movable[c.geom[1 - side]]
                    else (0.023 + 8 * max(0.0, c.dist))
                )
                if load > 40 or forecast > 65:
                    limit = min(limit, 0.015)
                elif load > 3 and forecast > 15 and normal[2] > 0.8:
                    limit = min(limit, 0.055)
                closing = -descent @ d.qvel[:7]
                if (
                    self.light_grasp
                    and (self.close_command or not self.require_close)
                    and closing > limit
                    and load < 3
                    and forecast < 15
                    and finger[b]
                    and movable[c.geom[1 - side]]
                    and abs(normal[2]) < 0.5
                ):
                    limit = 0.30 + 20 * max(0.0, c.dist)
                    report["light_grasp_relaxations"] += 1
                over = closing - limit
                if over > delta:
                    correction = descent
                    delta = over
            if correction is not None and _audit_omit != "approach":
                report["approaches"] += 1
                # Limit the dominant closing component using the reflected
                # inertia 1 / (J_n M^-1 J_n^T) at the current arm posture.
                y[0, :7] = correction
                mj.mj_solveM(m, d, x, y)
                residual = request - controller.torque_compensation
                force = (delta / 0.002 - x[0, :7] @ residual) / max(
                    x[0, :7] @ correction, 1e-6
                )
                request = request + correction * min(max(force, 0.0), 300.0)
            if forecast > 65 and load > 6:
                # Reflect approaching normal forces through J^T only.
                report["unloads"] += 1
                unload = np.zeros(7)
                for c in d.contact:
                    if c.efc_address < 0 or not arm[c.geom].any():
                        continue
                    side = int(arm[c.geom[1]])
                    b = m.geom_bodyid[c.geom[side]]
                    mj.mj_jac(m, d, J, None, c.pos, b)
                    normal = c.frame[:3] * (2 * side - 1)
                    unload += d.efc_force[c.efc_address] * (normal @ J[:, :7])
                request = request + unload * (min(300.0, (forecast - 65) * 6) / load)
            # A joint hitting the hard stop can drive fingers into the table
            # even when the commanded Cartesian velocity was nearly tangent.
            q = d.qpos[:7]
            active_limits = m.jnt_limited[:7] != 0
            qmin, qmax = m.jnt_range[:7].T
            if _audit_omit != "joint" and np.any(
                active_limits & ((q < qmin + 0.3) | (q > qmax - 0.3))
            ):
                bias = controller.torque_compensation
                low = 12 * np.maximum(0.0, q - qmin - 0.015)
                high = 12 * np.maximum(0.0, qmax - q - 0.015)
                damping = 65.0
                lower = bias - damping * (d.qvel[:7] + low)
                upper = bias + damping * (high - d.qvel[:7])
                limited = np.where(
                    active_limits, np.clip(request, lower, upper), request
                )
                report["joint_brakes"] += int(not np.array_equal(limited, request))
                request = limited
            controller.torques = request
            return request

        controller.run_controller = brake
