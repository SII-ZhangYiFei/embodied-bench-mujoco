"""Optional endpoint diagnostic after rejecting an unsafe scripted displacement."""

import copy

import numpy as np

from .libero_clearance import ClearanceRejected
from .pro import check_destination, vec


def candidates(delta, rotate):
    length = float(np.linalg.norm(delta))
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Invalid displacement")
    if rotate:
        for angle in range(1, 21):
            for signed in (angle, -angle):
                a = np.deg2rad(signed)
                c, s = np.cos(a), np.sin(a)
                yield np.array([[c, -s], [s, c]]) @ delta, signed
    else:
        for mm in range(1, 1 + min(60, int(length * 1000 / 3))):
            yield delta * (1 - mm / (1000 * length)), mm


def alternative(e, rotate):
    """Try a shorter move or the same distance at a different angle.

    Search free objects only, after the exact displacement has failed the
    endpoint check. The live model and the cached upstream configuration must
    not be edited. No reward, goal or task index is consulted.
    """
    block = e.runtime_move_check
    cfg = e.cfg["runtime_move"]
    name = cfg["object"][0]
    if (
        e.moved
        or not block
        or not block["rejected"]
        or block["step"] != e.steps + 1
        or block["object"] != name
        or not e.guard_runtime_move
    ):
        raise ValueError("Expected an uncommitted guarded move")
    if name + "_main" in e.fixed:
        return None
    delta = vec(cfg, "delta_xy")
    try:
        for scaled, change in candidates(delta, rotate):
            try:
                check_destination(e, name, scaled)
            except ClearanceRejected:
                continue
            if e.runtime_move_check["depth_mm"] <= 0.5:
                proposal = copy.deepcopy(e.cfg)
                proposal["runtime_move"]["delta_xy"] = scaled.tolist()
                return proposal, change
        return None
    finally:
        e.runtime_move_check = block


def landing(e):
    """Keep the prescribed XY shift. Probe for a supported seat up to 20 mm higher."""
    import mujoco as mj

    from .libero_seat import vertical_support
    from .pro import address

    block = e.runtime_move_check
    cfg = e.cfg["runtime_move"]
    name = cfg["object"][0]
    if (
        e.moved
        or not block
        or not block["rejected"]
        or block["step"] != e.steps + 1
        or block["object"] != name
        or not e.guard_runtime_move
    ):
        raise ValueError("Expected an uncommitted guarded move")
    target = name + "_main"
    if target in e.fixed:
        return None
    m = e.model
    trial = copy.copy(e.data)
    i, _ = address(m, target)
    trial.qpos[i : i + 2] += vec(cfg, "delta_xy")
    roots = m.body_rootid[m.geom_bodyid]
    body = m.body(target).id
    robot = m.body("robot0_base").id
    for n in range(1, 201):
        trial.qpos[i + 2] = e.data.qpos[i + 2] + n * 0.0001
        mj.mj_fwdPosition(m, trial)
        hits = [
            c
            for c in trial.contact
            if c.efc_address >= 0
            and min(c.geom) >= 0
            and c.dist < 0
            and body in roots[c.geom]
        ]
        if not hits or any(-c.dist > 0.00015 or robot in roots[c.geom] for c in hits):
            continue
        if not any(vertical_support(c, roots[c.geom2] == body) for c in hits):
            continue
        peak = min(hits, key=lambda c: c.dist)
        info = {
            "step": e.steps + 1,
            "object": name,
            "depth_mm": -float(peak.dist) * 1000,
            "bodies": [m.body(b).name for b in m.geom_bodyid[peak.geom]],
            "rejected": False,
        }
        mj.mj_forward(m, trial)
        if trial.warning.number.any() or not np.isfinite(trial.qacc).all():
            return None
        return np.r_[e.data.time, trial.qpos, e.data.qvel], n / 10, info
    return None


def retry(e, action, mode):
    """Retry a previously blocked script action under a separate, unscored protocol.

    Return None when there is no acceptable endpoint. For a successful retry
    return the ordinary step tuple and a separate diagnostic of the change.
    """
    if mode not in ("lift", "shorten", "rotate"):
        raise ValueError("Unknown displacement experiment")
    move = e.runtime_move_check
    candidate = landing(e) if mode == "lift" else alternative(e, mode == "rotate")
    if candidate is None:
        return None
    prior = e.cfg
    try:
        if mode == "lift":
            state, change, e.runtime_move_check = candidate
            e.env.set_init_state(state)
            e.moved = True
        else:
            e.cfg, change = candidate
        result = e.step(action)
    finally:
        e.cfg = prior
    if not e.moved or e.runtime_move_check["depth_mm"] > 0.5:
        raise ValueError("Unexpected projected endpoint")
    measure = {"lift": "lift_mm", "rotate": "rotated_deg", "shorten": "shortened_mm"}[
        mode
    ]
    return result, {
        "original_move": move,
        measure: change,
        "move": e.runtime_move_check,
    }
