"""Measure X5A finger effort, contact normals and load retention on a simulated stand."""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from emb import x5
from emb.assets import REV
from emb.x5_grasp import FINGERS, FULL_GAP_M, GAP_SPEED_M_S, configure

DT = 0.0005
LIFT = 0.080
MASS = 0.200
CONTROL_DT = 0.002


def static_effort(mass_kg, friction, margin=2):
    """Force per opposing pad for a vertical static load with equal contact forces."""
    if any(not math.isfinite(x) or x <= 0 for x in (mass_kg, friction, margin)):
        raise ValueError("Expected a positive mass, coefficient and factor")
    return mass_kg * 9.81 * margin / (2 * friction)


def fixture(width_m, friction):
    """Place the imported fingers on a vertical carriage and leave one hand empty."""
    if (
        any(not math.isfinite(x) or x <= 0 for x in (width_m, friction))
        or width_m >= FULL_GAP_M
    ):
        raise ValueError(
            "Expected positive friction and width smaller than the open gap"
        )
    source = ET.Element("mujoco")
    x5.arms(source, ET.SubElement(source, "worldbody"))
    root = ET.Element("mujoco")
    add = ET.SubElement
    add(root, "compiler", angle="radian", eulerseq="XYZ", balanceinertia="true")
    add(
        root,
        "option",
        timestep=str(DT),
        integrator="discrete",
        cone="elliptic",
        impratio="5",
    )
    world = add(root, "worldbody")
    act = add(root, "actuator")
    add(
        world,
        "geom",
        name="floor",
        type="plane",
        size="1 1 .01",
        solref=".001 1",
        solimp=".96 .995 .001",
    )
    stage = add(world, "body", name="carriage", gravcomp="1")
    add(stage, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
    add(stage, "joint", name="z", type="slide", axis="0 0 1")
    add(act, "position", name="lift", joint="z", kp="5000", kv="130")
    for name in FINGERS:
        side, number = name.split("_joint")
        body = source.find(f".//body[@name='{side}_link{number}']")
        # The visual STL has no collision or inertia role.
        for geo in body.findall("geom"):
            if geo.get("type") == "mesh":
                body.remove(geo)
            elif geo.get("priority") == "1":
                geo.attrib.update(
                    name=name + "_pad",
                    priority="2",
                    friction=f"{friction} .01 .001",
                    solref=".001 1",
                    solimp=".96 .995 .001",
                )
        rail = stage.find(f"body[@name='{side}']")
        if rail is None:
            x = 0 if side == "left" else 0.20
            rail = add(stage, "body", name=side, pos=f"{x} 0 .170", quat="1 0 1 0")
        rail.append(body)
        act.append(source.find(f"./actuator/position[@name='{name}']"))
    load = add(world, "body", name="load", pos="0 0 .030")
    add(load, "freejoint")
    add(
        load,
        "geom",
        name="coupon",
        type="box",
        size=f".015 {width_m / 2} .03",
        mass=str(MASS),
    )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def run(width_mm, friction, effort, *, closed_mm=1.0, hardware_control=False):
    target = closed_mm * 0.001
    if not 0 <= target < FULL_GAP_M / 2:
        raise ValueError("Invalid closed slide target")
    m = fixture(width_mm * 0.001, friction)
    effort = configure(m, effort)
    if hardware_control:
        from emb.x5_control import configure_hand

        configure_hand(m)
        effort = float(m.actuator(FINGERS[0]).forcerange[1])
    d = mj.MjData(m)
    # Four 44 mm slides start fully open. Only the coupon has a free joint.
    d.qpos[1:5] = d.ctrl[1:5] = FULL_GAP_M / 2
    mj.mj_forward(m, d)
    pads = [m.geom(name + "_pad").id for name in FINGERS]
    coupon = m.geom("coupon").id
    floor = m.geom("floor").id
    # The rail's local y is world y. The gap between inner pad faces
    # includes the offset of the pad boxes relative to the joint origins.
    a, b = pads[2:]
    pad_half_widths = m.geom_size[[a, b], 1].sum()
    records = []
    wrench = np.zeros(6)
    stride = round(CONTROL_DT / DT)
    for k in range(round(2 / DT)):
        t = k * DT
        # Updated every 2 ms with a 0.30 m/s target speed over the full gap.
        if k % stride == 0:
            u = np.clip((t - 0.55) / 0.5, 0, 1)
            d.ctrl[0] = LIFT * u * u * (3 - 2 * u)
            d.ctrl[1:5] = (
                np.clip(
                    FULL_GAP_M / 2 - GAP_SPEED_M_S / 2 * (t - 0.05),
                    target,
                    FULL_GAP_M / 2,
                )
                if t < 1.55
                else min(FULL_GAP_M / 2, target + GAP_SPEED_M_S / 2 * (t - 1.55))
            )
        mj.mj_step(m, d)
        forces = np.zeros(3)
        for j, c in enumerate(d.contact):
            if c.efc_address < 0 or coupon not in c.geom:
                continue
            partner = int(c.geom.sum() - coupon)
            if partner not in (*pads[:2], floor):
                raise RuntimeError("Unexpected coupon contact")
            mj.mj_contactForce(m, d, j, wrench)
            forces[2 if partner == floor else pads.index(partner)] += wrench[0]
        records.append(
            [
                t,
                *forces,
                d.body("load").xpos[2],
                d.body("carriage").xpos[2],
                *d.actuator_force[1:5],
                *d.qvel[1:5],
                d.qpos[3:5].sum(),
                abs(d.geom_xpos[a, 1] - d.geom_xpos[b, 1]) - pad_half_widths,
            ]
        )
    r = np.asarray(records)
    if not np.isfinite(r).all() or d.warning.number.any():
        raise RuntimeError("Unstable gripper fixture")
    hold = r[(r[:, 0] >= 1.15) & (r[:, 0] < 1.55)]
    lift = hold[:, 4] - 0.030
    support = hold[:, 3]
    normals = hold[:, 1:3]
    peak_sample = np.argmax(r[:, 1:3].max(axis=1))
    return {
        "effort_per_slide_N": effort,
        "closed_slide_target_mm": closed_mm,
        "coupon_width_mm": width_mm,
        "pad_friction": friction,
        "samples": len(r),
        "peak_actuator_N": float(abs(r[:, 6:10]).max()),
        "peak_finger_normal_N": float(r[peak_sample, 1:3].max()),
        "peak_finger_normal_time_s": float(r[peak_sample, 0]),
        "mean_finger_normals_held_N": normals.mean(axis=0).tolist(),
        "minimum_lift_held_mm": float(1000 * lift.min()),
        "max_floor_support_held_N": float(support.max()),
        "max_lag_held_mm": float(1000 * (hold[:, 5] - lift).max()),
        "held": bool(
            lift.min() >= LIFT - 0.002 and support.max() < 0.01 and normals.min() > 0.01
        ),
        "empty_hand_slide_sum_mm": float(1000 * hold[:, 14].mean()),
        "empty_hand_surface_gap_mm": float(1000 * hold[:, 15].mean()),
        "peak_empty_hand_gap_speed_m_s": float(abs(r[:, 12:14].sum(axis=1)).max()),
        "released_on_floor": bool(
            r[-1, 3] > 0.95 * MASS * 9.81 and r[-1, 1:3].max() == 0
        ),
    }


def report(*, hardware_control=False):
    return {
        **({"hardware_control": True} if hardware_control else {}),
        "asset_revision": REV,
        "mujoco": mj.__version__,
        "dt": DT,
        "target_update_s": CONTROL_DT,
        "target_gap_speed_m_s": GAP_SPEED_M_S,
        "mass_kg": MASS,
        "static_effort_per_pad_N_mu_0.5_margin_2": static_effort(MASS, 0.5),
        "lift_m": LIFT,
        "trials": [
            run(w, mu, f, closed_mm=q, hardware_control=hardware_control)
            for q in (0.4, 1.0, 1.2)
            for w in (4.8, 10.0)
            for mu in (0.5, 1.0)
            for f in (2.0, 4.0, 8.0)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hardware-control", action="store_true")
    args = parser.parse_args()
    obj = report(hardware_control=args.hardware_control)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
