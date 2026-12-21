"""Versioned task decisions. Legacy geometry remains available in the info dict."""

import mujoco as mj
import numpy as np

BLOCKS = ("stack_blocks", "stack_blocks_by_language", "stack_blocks_random")
PUSH = ("push_T", "push_T_random")
FOLD = ("fold_clothes", "fold_clothes_random")
TASKS = BLOCKS + PUSH + FOLD
HOLD_FRAMES = 25  # 1 s at 25 Hz


def support(e):
    """Require a stationary load path from the table through every object.

    Evaluate forces on each upper body in world coordinates. Reject external
    support, including the robot and floor, as well as nonadjacent contacts.
    """
    m, d = e.model, e.data
    names = ["t"] if e.task in PUSH else [f"block_{i}" for i in range(3)]
    names.sort(key=lambda n: d.body(n).xpos[2])
    ids = [m.body(name).id for name in names]
    table = m.geom("table").id
    forces = np.zeros(len(ids))
    weight = np.cumsum(m.body_mass[ids][::-1])[::-1] * -m.opt.gravity[2]
    if min(weight) <= 0:
        raise ValueError("Expected positive object weights")
    for name in names:
        v = d.joint(name).qvel
        if np.linalg.norm(v[:3]) > 0.02 or np.linalg.norm(v[3:]) > 0.5:
            return False, "moving"
    index = {bid: i for i, bid in enumerate(ids)}
    wrench = np.zeros(6)
    for j, c in enumerate(d.contact):
        if c.efc_address < 0:
            continue
        i1, i2 = [
            (-1 if g == table else index.get(int(m.geom_bodyid[g]))) for g in c.geom
        ]
        if (i1 is None or i1 < 0) and (i2 is None or i2 < 0):
            continue
        if i1 is None or i2 is None or abs(i1 - i2) != 1:
            return False, "external_contact"
        mj.mj_contactForce(m, d, j, wrench)
        z = c.frame.reshape(3, 3)[:, 2]
        forces[max(i1, i2)] += float(wrench[:3] @ z) * (1 if i2 > i1 else -1)
    if not np.all(forces >= 0.5 * weight):
        return False, "unsupported"
    return True, "supported"


class StableGoal:
    def __init__(self):
        self.count = 0

    def step(self, e, legacy):
        supported, reason = support(e) if legacy else (False, "pose")
        self.count = self.count + 1 if supported else 0
        passed = self.count >= HOLD_FRAMES
        return {
            "judge": "supported-v1",
            "legacy_success": legacy,
            "support": reason,
            "stable_frames": self.count,
            "success": passed,
            "score": 100 if passed else 0,
        }


class FoldGoal:
    """An instance of the same pinned stateful judge used by trace playback."""

    def __init__(self, e):
        from physics.fold_judge import Adapter

        self.adapter = Adapter(e)
        self.finished = False

    def step(self, e, legacy):
        if self.finished:
            raise RuntimeError("Reset after a terminal fold decision")
        state, stop = self.adapter.advance(e.steps)
        self.finished = stop != "trace_end"
        return {
            "judge": "mapped-fold-v1",
            "legacy_success": legacy,
            "success": bool(state["reward"] > 1 - 1e-3),
            "score": float(state["score"]),
            "veto": state["veto"],
            "stop": stop,
        }
