"""Probe the same arm and hand command in a fresh process for each kitchen profile."""

import argparse
import hashlib
import json

import numpy as np


def probe(version, hardware):
    if version == "365":
        from emb.casa365 import Casa365 as Casa
    else:
        from emb.casa import Casa

    with Casa("OpenDrawer", hardware_control=hardware) as env:
        env.reset()
        m, d = env.model, env.data
        robot = env.env.robots[0]
        original = robot.control
        start = hashlib.sha256(d.qpos.tobytes()).hexdigest()
        ctrl = []
        forces = []
        depth = []

        def record(action, policy_step=False):
            out = original(action, policy_step=policy_step)
            ctrl.append(d.ctrl.copy())
            forces.append(d.actuator_force[-2:].copy())
            depth.append(-d.contact.dist.min(initial=0))
            return out

        robot.control = record
        for k in range(20):
            a = env.neutral.copy()
            a[0] = 0.4 if k == 4 else 0
            a[6] = 1 if 8 <= k < 13 else -1
            env.step(a)
        forces.append(d.actuator_force[-2:].copy())
        rate = np.abs(np.diff(ctrl, axis=0)) / m.opt.timestep
        return {
            "version": version,
            "hardware": hardware,
            "start_sha256": start,
            "samples": len(ctrl),
            "max_torque_Nm": float(np.abs(np.array(ctrl)[:, :7]).max()),
            "max_slew_Nm_s": float(rate[:, :7].max()),
            "max_finger_rate_m_s": float(rate[:, -2:].max()),
            "peak_slider_N": float(np.abs(forces).max()),
            "depth_mm": float(1000 * max(depth)),
            "warnings": int(d.warning.number.sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=("02", "365"))
    p.add_argument("--hardware", action="store_true")
    a = p.parse_args()
    print(json.dumps(probe(a.version, a.hardware), allow_nan=False))
