"""Close both R1Pro grippers on fixed gauges at the URDF rate limit."""

import json
from xml.etree.ElementTree import SubElement as add
from xml.etree.ElementTree import tostring

import mujoco as mj
import numpy as np

from emb.behavior import robot_scene
from emb.r1_contact import split
from emb.x5 import vec


def measure(width, method):
    root, world, _ = robot_scene(True)
    if method == "split":
        split(root)

    def compile_scene():
        m = mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))
        d = mj.MjData(m)
        d.qpos[[14, 15, 23, 24]] = 0.05
        mj.mj_forward(m, d)
        return m, d

    m, d = compile_scene()
    for side in ("left", "right"):
        center = d.body(side + "_gripper_link").xpos - [0, 0, 0.069]
        add(
            world,
            "geom",
            name=side + "_coupon",
            type="box",
            pos=vec(center),
            size=vec([0.018, width / 2, 0.013]),
            friction=".5 .005 .0001",
        )
    m, d = compile_scene()
    gauges = {m.geom(side + "_coupon").id for side in ("left", "right")}
    joint_ids = [14, 15, 23, 24]
    fingers = list(m.jnt_bodyid[joint_ids])
    forces = []
    gaps = []
    speed = []
    penetration = 0
    f = np.zeros(6)
    for j in range(400):
        d.ctrl[joint_ids] = max(0, 0.05 - 0.25 * j * m.opt.timestep)
        mj.mj_step(m, d)
        r = np.zeros(4)
        for k, c in enumerate(d.contact):
            if not gauges.intersection(c.geom):
                continue
            bodies = [b for b in m.geom_bodyid[c.geom] if b in fingers]
            if not bodies:
                continue
            mj.mj_contactForce(m, d, k, f)
            r[fingers.index(bodies[0])] += f[0]
            penetration = max(penetration, -1000 * c.dist)
        forces.append(r)
        gaps.append(d.qpos[joint_ids].reshape(2, 2).sum(1) * 1000)
        speed.append(max(abs(d.qvel[joint_ids])))
    if d.warning.number.any():
        raise ValueError("solver warning")
    return {
        "geometry": method,
        "width_mm": width * 1000,
        "root_mass_kg": float(m.body("base_link").subtreemass[0]),
        "mean_normal_per_finger_N": np.mean(forces[-30:], axis=0).round(4).tolist(),
        "peak_normal_N": float(np.max(forces)),
        "mean_joint_sum_mm": np.mean(gaps[-30:], axis=0).round(4).tolist(),
        "max_penetration_mm": float(penetration),
        "peak_speed_m_s": float(max(speed)),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [
                measure(w, method)
                for w in (0.02, 0.035, 0.05, 0.066, 0.08)
                for method in ("hull", "split")
            ],
            indent=2,
        )
    )
