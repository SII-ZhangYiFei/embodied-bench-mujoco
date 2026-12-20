"""Closed-loop Cartesian waypoints for the first cream cheese layout."""

import numpy as np

from emb.libero import Libero

e = Libero("libero_goal", 6)
o = e.reset()
for _ in range(10):
    o = e.step(e.neutral)[0]
p = o["cream_cheese_1_pos"].copy()
b = o["akita_black_bowl_1_pos"].copy()
actions = [e.neutral] * 10
for target, g, n in [
    (p + [0, 0, 0.10], -1, 46),
    (p + [0, 0, -0.001], -1, 33),
    (p + [0, 0, -0.001], 1, 12),
    (p + [0, 0, 0.14], 1, 38),
    (b + [0, 0, 0.14], 1, 40),
    (b + [0, 0, 0.075], 1, 13),
    (b + [0, 0, 0.075], -1, 15),
]:
    for i in range(n):
        a = np.r_[np.clip((target - o["robot0_eef_pos"]) * 22, -0.36, 0.36), 0, 0, 0, g]
        actions.append(a)
        o, r, done, _, _ = e.step(a)
        if done:
            break
    if done:
        break
assert done
e.close()
np.save("examples/libero_goal_6.npy", actions)
