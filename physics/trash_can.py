"""Isolated model checks for the BDDL can, without task or robot assets."""

import argparse
import json
import xml.etree.ElementTree as et
from math import acos, cos, degrees, pi, radians, sin, sqrt

import mujoco as mj
import numpy as np

from emb.trash_can import DAMPING_RATIO, PROFILES, TRAVEL, configure, parameters

NAME = "can__of__soda.n.01_1"


def fixture(profile, dt, *, fixed=False, soft=False):
    """Drop onto a stationary bin-base surrogate whose upper surface is z=0."""
    root = et.fromstring(f"""
    <mujoco>
      <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom type="box" size="1 1 .0045" pos="0 0 -.0045"
              friction=".3 .005 .0001" solref="{0.006 if soft else 0.002} 1"/>
        <body name="{NAME}" pos="0 0 .691">
          <freejoint name="{NAME}"/>
          <geom type="cylinder" size=".033 .061" mass=".013" friction=".3 .005 .0001"/>
        </body>
      </worldbody>
    </mujoco>""")
    configure(root, profile, solref=0.0045 if soft else 0.002)
    if fixed:
        b = root.find("worldbody/body")
        b.remove(b.find("freejoint"))
    m = mj.MjModel.from_xml_string(et.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    return m, d


def oscillator(profile, dt):
    """Measured damped frequency and attenuation with the can held upright."""
    m, d = fixture(profile, dt, fixed=True)
    omega = parameters(profile)["omega"]
    wd = omega * sqrt(1 - DAMPING_RATIO**2)
    d.joint("slosh_1_x").qpos[0] = 0.002
    crossings = []
    prev = d.qpos[0]
    peak = -1
    for _ in range(round(2 * pi * 1.6 / wd / dt)):
        mj.mj_step(m, d)
        x = d.qpos[0]
        if prev >= 0 and x < 0:
            crossings.append(d.time - dt * x / (x - prev))
        if pi < d.time * wd < 3 * pi:
            peak = max(peak, x)
        prev = x
    if len(crossings) != 2 or d.warning.number.any():
        raise RuntimeError(f"invalid ringdown {profile}")
    return {
        "damped_Hz": 1 / (crossings[1] - crossings[0]),
        "expected_Hz": wd / (2 * pi),
        "amplitude_ratio": peak / 0.002,
        "cross_axis_mm": abs(d.qpos[1]) * 1000,
    }


def drop(profile, dt, tilt, *, soft=False):
    m, d = fixture(profile, dt, soft=soft)
    a = radians(tilt) / 2
    d.joint(NAME).qpos[3:] = [cos(a), 0, sin(a), 0]
    max_depth = max_slide = 0
    stop_steps = 0
    for _ in range(round(3 / dt)):
        mj.mj_step(m, d)
        if d.ncon:
            max_depth = max(max_depth, -d.contact.dist.min())
        if m.nq > 7:
            slide = np.abs(d.qpos[7:]).max()
            max_slide = max(max_slide, slide)
            stop_steps += int(slide > TRAVEL)
    mj.mj_forward(m, d)
    if d.warning.number.any() or not np.isfinite(d.qpos).all():
        raise RuntimeError(f"unstable drop {profile}")
    return {
        "initial_deg": tilt,
        "final_deg": degrees(acos(np.clip(d.body(NAME).xmat[-1], -1, 1))),
        "peak_depth_mm": max_depth * 1000,
        "peak_slide_mm": max_slide * 1000,
        "overtravel_ms": stop_steps * dt * 1000,
        "final_speed_m_s": np.linalg.norm(d.qvel[:3]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-ms", type=float, choices=(0.5, 1, 2), default=1)
    parser.add_argument(
        "--soft",
        action="store_true",
        help="Compare 4.5 ms can and 6 ms panel contact time constants",
    )
    args = parser.parse_args()
    dt = args.step_ms / 1000
    result = {"mujoco": mj.__version__, "dt": dt, "soft": args.soft, "profiles": {}}
    for profile in PROFILES:
        p = parameters(profile)
        result["profiles"][profile] = {
            "parameters": p,
            "oscillator": oscillator(profile, dt) if p["moving"] else None,
            "drops": [
                drop(profile, dt, tilt, soft=args.soft) for tilt in (0, 2, 10, 30)
            ],
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
