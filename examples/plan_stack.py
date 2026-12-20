"""Right-arm IK and cosine joint interpolation for layout zero only."""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from emb.dojo import RoboDojo

e = RoboDojo("stack_blocks")
e.reset()
m = e.model
d = mujoco.MjData(m)


def ik(p, q):
    def cost(v):
        d.qpos[8:14] = v
        mujoco.mj_kinematics(m, d)
        b = d.body("right_link6")
        return np.r_[
            b.xpos - p, b.xmat * 0.16 - np.array([0, -1, 0, 0, 0, 1, -1, 0, 0]) * 0.16
        ]

    r = least_squares(cost, q, gtol=1e-8)
    if r.cost > 1e-6:
        raise ValueError("unreachable waypoint")
    return r.x


pts = [e.pose("block_" + str(i))[:3].copy() for i in range(3)]
q = [0, 1, 0.6, 0, 1.3, 0]
a = e.neutral.copy()
actions = []


def move(p, g, n):
    goal = a.copy()
    if p is not None:
        goal[7:13] = ik(p, q if not a[8] else a[7:13])
    else:
        goal[7:13] = 0
    goal[-1] = g
    start = a.copy()
    for f in np.linspace(0, 1, n):
        a[:] = start + (goal - start) * (0.5 - 0.5 * np.cos(np.pi * f))
        actions.append(a.copy())
        e.step(a)


for i in [1, 2]:
    p = pts[i]
    dst = pts[0] + [0, 0, i * 0.035 + 0.003]
    move(p + [0, 0, 0.25], 0.75, 60 if i == 1 else 26)
    move(p + [0, 0, 0.149], 0.75, 26)
    move(p + [0, 0, 0.149], 0.20, 13)
    move(p + [0, 0, 0.27], 0.20, 32)
    move(dst + [0, 0, 0.20], 0.20, 36)
    move(dst + [0, 0, 0.149], 0.20, 18)
    move(dst + [0, 0, 0.149], 0.95, 12)
    move(dst + [0, 0, 0.22], 0.95, 18)
move(None, 1.0, 65)
assert e.evaluate()
e.close()
np.save("examples/stack_blocks.npy", actions)
