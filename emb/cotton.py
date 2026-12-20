"""Equivalent front/back jersey panel for the two RoboDojo folding tasks."""

import mujoco as mj
import numpy as np

from .control import X5_P, X5_RATE

GSM = 180
LAYERS = 2
THICKNESS = 0.0012
BENDING = 1.1e-5
POISSON = 0.25
RADIUS = 0.0015
SELF_MU, TABLE_MU, PAD_MU, HOUSING_MU = 0.70, 0.45, 1.00, 0.35


def masses(p, t, layers=LAYERS):
    """Lump one third of each triangle’s mass at each vertex (kg)."""
    a, b, c = p[t].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return (
        np.bincount(t.ravel(), np.repeat(area / 3, 3), minlength=len(p))
        * layers
        * GSM
        / 1000
    )


def configure(m, d, pattern, layers=LAYERS, *, nodal_weights=None):
    """Override compiled vertex masses and prioritize the rigid side of mixed contacts."""
    p, t, _, _ = pattern
    ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
    weights = masses(p, t, layers) if nodal_weights is None else nodal_weights
    m.body_inertia[ids] *= (weights / m.body_mass[ids])[:, None]
    m.body_mass[ids] = weights
    mj.mj_setConst(m, d)
    for i in range(m.ngeom):
        body = m.body(m.geom_bodyid[i]).name
        if m.geom(i).name == "table":
            m.geom_friction[i, 0] = TABLE_MU
            m.geom_priority[i] = 1
        elif body.startswith(("left_", "right_")):
            pad = body.endswith(("_link7", "_link8")) and m.geom_priority[i] == 1
            m.geom_friction[i, 0] = PAD_MU if pad else HOUSING_MU
            m.geom_priority[i] = 2 if pad else 1
    for i in (6, 7, 14, 15):
        m.actuator_forcerange[i] = [-8, 8]


class Touch:
    """Slow normal approach and yield to excess pad load via the joint targets."""

    def __init__(self, m):
        self.height = m.geom("table").pos[2] + m.geom("table").size[2]
        self.arms = [
            (
                i,
                m.body(side + "_link6").id,
                m.body(side + "_link7").id,
                m.body(side + "_link8").id,
            )
            for i, side in ((0, "left"), (8, "right"))
        ]
        self.jac = np.zeros((3, m.nv))
        self.wrench = np.zeros(6)

    def command(self, m, d, target):
        cmd = target.copy()
        for i, body, finger_a, finger_b in self.arms:
            tip = d.xpos[body] + 0.15727 * d.xmat[body].reshape(3, 3)[:, 0]
            h = tip[2] - self.height
            if h > 0.045:
                continue
            mj.mj_jac(m, d, self.jac, None, tip, body)
            sl = slice(i, i + 6)
            j = self.jac[2, sl]
            vz = j @ d.qvel[sl]
            # Velocity damping while approaching the support plane.
            braking = min(25.0, max(0.0, -vz - 0.025) * 90) * min(
                1.0, (0.045 - h) / 0.028
            )
            load = 0.0
            if h < 0.016:
                c = d.contact
                g = c.geom.max(axis=1)
                b = m.geom_bodyid[g]
                for k in np.flatnonzero(
                    (g >= 0)
                    & ((b == finger_a) | (b == finger_b))
                    & (c.flex >= 0).any(1)
                    & (c.efc_address >= 0)
                ):
                    mj.mj_contactForce(m, d, k, self.wrench)
                    load += self.wrench[0] * abs(c.frame[k, 2])
            relief = min(12.0, 0.6 * max(0.0, load - 3))
            cmd[sl] += j * (braking + relief) / X5_P
        step = X5_RATE * 0.001
        return np.clip(
            d.ctrl[:16] + np.clip(cmd - d.ctrl[:16], -step, step),
            *m.actuator_ctrlrange[:16].T,
        )
