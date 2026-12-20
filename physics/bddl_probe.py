"""Independent checks of the collision boxes, friction, and inertia in exported MJCF."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np


def measure(directory, dt):
    src = ET.parse(directory / "laying_paving_stones.xml").getroot()
    world = src.find("worldbody")
    item = world.find("body[@name='paving_stone.n.01_2']")
    # Keep the exported slab, contact plane and solver. Remove everything else.
    for child in list(world):
        if child is not item and child.get("type") != "plane":
            world.remove(child)
    src.remove(src.find("keyframe"))
    item.set("pos", "0 0 1.025")
    src.find("option").set("timestep", str(dt))
    m = mj.MjModel.from_xml_string(ET.tostring(src, encoding="unicode"))
    d = mj.MjData(m)
    assert m.ngeom == 2 and m.nv == 6
    mass = m.body_mass[1]
    d.xfrc_applied[1] = [10, 0, 0, 0, 0, 1]
    mj.mj_forward(m, d)
    assert d.ncon == 0
    ax, alpha = d.qacc[[0, 5]]
    length, width, height = 2 * m.geom_size[1]
    expected = 12 / (mass * (length**2 + width**2))
    np.testing.assert_allclose([10 / mass, expected], [ax, alpha], rtol=1e-7)
    mj.mj_resetData(m, d)
    d.qpos[2] = height / 2 + 0.001
    mj.mj_step(m, d, nstep=round(0.5 / dt))
    if d.ncon != 4:
        raise ValueError("missing support")
    mu = float(d.contact.friction[0, 0])
    force = np.zeros(6)
    load = 0
    for i in range(d.ncon):
        mj.mj_contactForce(m, d, i, force)
        load += force[0]
    g = -m.opt.gravity[2]
    np.testing.assert_allclose(load, mass * g, rtol=1e-5)
    d.qvel[0] = 0.5
    x0 = d.qpos[0]
    peak = 0.0
    for _ in range(round(0.5 / dt)):
        mj.mj_step(m, d)
        peak = max(peak, d.qpos[0] - x0)
    if d.warning.number.any() or not np.isfinite(d.qacc).all():
        raise ValueError(directory)
    theoretical = 0.5**2 / (2 * mu * g)
    return {
        "profile": directory.name,
        "step_ms": dt * 1000,
        "mass_kg": mass,
        "mu": mu,
        "normal_N": load,
        "accel_m_s2": ax,
        "yaw_rad_s2": alpha,
        "sliding_mm": 1000 * peak,
        "theory_mm": 1000 * theoretical,
        "rel_error": peak / theoretical - 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for profile in ("baseline", "reference"):
        for dt in (0.002, 0.001, 0.0005):
            print(json.dumps(measure(args.root / profile, dt), allow_nan=False))
