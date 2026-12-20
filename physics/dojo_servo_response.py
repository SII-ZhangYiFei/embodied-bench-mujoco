"""Free-space X5A step responses, one joint at a time, on stack_blocks layout 0."""

import json

import numpy as np

from emb.dojo import RoboDojo

AMPLITUDE_RAD = 0.1


def response(env, axis):
    env.reset()
    m, d = env.model, env.data
    arm = m.body("left_base").id
    root = m.body_rootid[m.geom_bodyid]
    q, vel, effort = [], [], []

    def sample():
        if np.any(root[d.contact.geom] == arm):
            raise RuntimeError("Contact with the measured arm")
        q.append(d.qpos[axis])
        vel.append(d.qvel[axis])
        effort.append(d.actuator_force[axis])

    env.observer = sample
    action = env.neutral.copy()
    action[axis] = AMPLITUDE_RAD
    for _ in range(30):
        env.step(action)
    y = np.array(q) / AMPLITUDE_RAD
    if np.any(d.warning.number) or not np.isfinite(y).all():
        raise RuntimeError("Unstable step response")
    step = 1000 * m.opt.timestep
    reaches = np.flatnonzero(y >= 0.9)
    outside = np.flatnonzero(abs(y - 1) > 0.02)
    return {
        "joint": axis + 1,
        "rise_to_90_ms": float((reaches[0] + 1) * step) if len(reaches) else None,
        "settled_2pct_ms": float((outside[-1] + 2) * step)
        if len(outside) and outside[-1] < len(y) - 1
        else None,
        "overshoot_pct": float(max(0.0, y.max() - 1) * 100),
        "peak_abs_rate_rad_s": float(np.abs(vel).max()),
        "peak_abs_effort_Nm": float(np.abs(effort).max()),
        "terminal_error_rad": float(AMPLITUDE_RAD - q[-1]),
    }


if __name__ == "__main__":
    result = {}
    for control in ("baseline", "reference", "hardware"):
        with RoboDojo(
            "stack_blocks",
            physics="baseline",
            control=control if control != "hardware" else None,
            hardware_control=control == "hardware",
        ) as env:
            result[control] = [response(env, j) for j in range(6)]
    print(json.dumps(result, allow_nan=False))
