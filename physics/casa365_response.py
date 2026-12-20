"""Measure actual contact friction and a small Panda OSC input pulse with the base still."""

import json

import numpy as np

from emb.casa365 import Casa365


def measure(physics, control):
    with Casa365("AddSweetener", physics=physics, control=control) as e:
        e.reset()
        m, d = e.model, e.data
        cfg = next(
            c for c in e.meta["object_cfgs"] if c.get("info", {}).get("cat") == "plate"
        )
        body = m.body(cfg["name"] + "_main")
        subtree = m.body_rootid == body.id
        osc = e.env.robots[0].part_controllers["right"]
        original = osc.run_controller
        samples = []

        def monitor():
            u = original()
            samples.append((u.copy(), osc.torque_compensation.copy()))
            return u

        osc.run_controller = monitor
        start = d.xpos[body.id].copy()
        tip = osc.ref_pos.copy()
        friction = set()
        max_depth = 0.0
        peak_drift = 0.0
        for i in range(20):
            a = e.neutral.copy()
            if i == 4:
                a[0] = 0.4
            e.step(a)
            for c in d.contact:
                if c.efc_address < 0 or sum(subtree[m.geom_bodyid[c.geom]]) != 1:
                    continue
                max_depth = max(max_depth, -1000 * c.dist)
                friction.add(round(float(c.friction[0]), 5))
            peak_drift = max(peak_drift, 1000 * np.linalg.norm(d.xpos[body.id] - start))
        torque, bias = np.array(samples).transpose(1, 0, 2)
        residual_slew = np.diff(torque - bias, axis=0) / m.opt.timestep
        if not np.isfinite(d.qpos).all() or d.warning.number.any():
            raise ValueError("solver warning")
        return {
            "physics": physics,
            "control": control,
            "scene": [int(e.meta[k]) for k in ("layout_id", "style_id")],
            "asset": cfg["info"]["mjcf_path"].split("/")[-2],
            "mass_g": float(m.body_mass[subtree].sum()) * 1000,
            "active_friction": sorted(friction),
            "max_depth_mm": float(max_depth),
            "peak_drift_mm": float(peak_drift),
            "kp": osc.kp.tolist(),
            "kd": osc.kd.tolist(),
            "dt_s": m.opt.timestep,
            "samples": len(torque),
            "max_abs_command_Nm": np.max(abs(torque), axis=0).tolist(),
            "max_abs_residual_slew_Nm_s": float(abs(residual_slew).max()),
            "end_effector_change_mm": ((osc.ref_pos - tip) * 1000).tolist(),
        }


if __name__ == "__main__":
    modes = ["baseline", "reference"]
    result = [measure(x, y) for x in modes for y in modes]
    if len({(*x["scene"], x["asset"]) for x in result}) != 1:
        raise ValueError("unpaired trials")
    print(json.dumps(result))
