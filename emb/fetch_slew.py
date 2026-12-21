"""Optional Fetch control-cycle slew limiter, independently of the legacy profile."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np


@contextmanager
def install(env, *, limit=True):
    """Use after reset for a single episode, wrapping only this Fetch instance.

    Legacy target deltas are relative to measured position. Bound changes of
    consecutive accepted absolute targets too, before Gym integrates the step.
    Preserve effort settings, dwell times, rotations and all measured states.
    Rates refer to commands at the 40 ms control clock, not solver substeps.
    """
    if not env.task.startswith("Fetch") or not env.changes or env.steps:
        raise ValueError("Expected a freshly reset hardware Fetch environment")
    config = env.changes[0]
    base = env.base
    d = env.data
    dt = base.dt
    if d.mocap_pos.shape != (1, 3) or d.ctrl.size not in (0, 2):
        raise ValueError("Unexpected Fetch transmission")
    # Gym resets mocap to the origin, then sets it to the welded wrist in
    # mocap_set_action. The origin is not a previously accepted command.
    m = env.model
    if (
        m.neq != 1
        or m.body_mocapid[m.eq_obj1id[0]] != 0
        or m.body_mocapid[m.eq_obj2id[0]] != -1
    ):
        raise ValueError("Unexpected Fetch weld")
    start = d.xpos[m.eq_obj2id].copy()
    upstream = base._set_action
    stats = {"limited": limit, "peak_arm_m_s": 0.0, "peak_finger_m_s": 0.0, "calls": 0}

    def accept(action):
        prev = d.mocap_pos.copy() if stats["calls"] else start
        q = d.ctrl.copy()
        upstream(action)
        delta = d.mocap_pos - prev
        length = np.linalg.norm(delta)
        bound = config["speed_m_s"] * dt
        if limit and length > bound:
            d.mocap_pos[:] = prev + delta * (bound / length)
        if limit and q.size:
            amount = config["finger_speed_m_s"] * dt
            d.ctrl[:] = np.clip(d.ctrl, q - amount, q + amount)
        stats["peak_arm_m_s"] = max(
            stats["peak_arm_m_s"], float(np.linalg.norm(d.mocap_pos - prev)) / dt
        )
        stats["peak_finger_m_s"] = max(
            stats["peak_finger_m_s"],
            float(np.max(np.abs(d.ctrl - q), initial=0.0)) / dt,
        )
        stats["calls"] += 1

    with patch.object(base, "_set_action", accept):
        yield stats
    if not stats["calls"] or stats["calls"] != env.steps:
        raise RuntimeError("Incomplete Fetch command audit")
