"""R1 Pro arm step tests, fixed gauges and optional paired house summary."""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import SubElement, tostring

import mujoco as mj
import numpy as np

from emb import r1_control
from emb.behavior import robot_scene
from emb.r1_contact import split
from emb.x5 import vec

FINGERS = [14, 15, 23, 24]


def bench(width, hardware):
    root, w, _ = robot_scene(True)
    split(root)

    def compile_model():
        m = mj.MjModel.from_xml_string(tostring(root, encoding="unicode"))
        m.opt.timestep = 0.001
        m.opt.impratio = 10.0
        d = mj.MjData(m)
        d.qpos[FINGERS] = d.ctrl[FINGERS] = 0.05
        mj.mj_forward(m, d)
        return m, d

    m, d = compile_model()
    if width is not None:
        for side in ("left", "right"):
            p = d.body(side + "_gripper_link").xpos - [0, 0, 0.069]
            SubElement(
                w,
                "geom",
                name=side + "_gauge",
                type="box",
                pos=vec(p),
                size=vec([0.018, width / 2000, 0.013]),
                friction=".5 .005 .0001",
            )
        m, d = compile_model()
    if hardware:
        r1_control.configure(m, np.full(22, np.inf))
    return m, d


def gauge(width, hardware):
    m, d = bench(width, hardware)
    fingers = {m.jnt_bodyid[j]: k for k, j in enumerate(FINGERS)}
    gauges = {m.geom(side + "_gauge").id for side in ("left", "right")}
    forces = np.zeros((1550, 4))
    for t in range(len(forces)):
        d.ctrl[FINGERS] = max(0, 0.05 - 0.04 * t * 0.001)
        mj.mj_step(m, d)
        for c in d.contact:
            if c.efc_address < 0 or not gauges.intersection(c.geom):
                continue
            for b in m.geom_bodyid[c.geom]:
                if b in fingers:
                    forces[t, fingers[b]] += d.efc_force[c.efc_address]
    if d.warning.number.any():
        raise RuntimeError("gauge solver warning")
    return {
        "width_mm": width,
        "normal_N": forces[-100:].mean(axis=0).tolist(),
        "peak_N": float(forces.max()),
    }


def arms(hardware):
    m, d = bench(None, hardware)
    result = []
    for idx in [*range(7, 14), *range(16, 23)]:
        mj.mj_resetData(m, d)
        mj.mj_forward(m, d)
        # Same goal at t=0 in both cases. Observe the actual 20 Hz setpoint filter.
        y = []
        tau = []
        speed = []
        for i in range(700):
            d.ctrl[idx] = 0.10 * min(1, (i // 2 + 1) / 25) if hardware else 0.10
            mj.mj_step(m, d)
            y.append(d.qpos[idx])
            tau.append(abs(d.actuator_force[idx]))
            speed.append(abs(d.qvel[idx]))
        if d.warning.number.any():
            raise RuntimeError("arm solver warning")
        outside = np.flatnonzero(np.abs(np.array(y) - 0.10) > 0.002)
        result.append(
            {
                "name": m.joint(idx).name,
                "settled_ms": int(outside[-1]) + 2
                if len(outside) and outside[-1] < 699
                else None,
                "overshoot_pct": float(max(0, max(y) - 0.10) * 1000),
                "peak_effort_Nm": float(max(tau)),
                "peak_speed_rad_s": float(max(speed)),
                "limit_Nm": float(m.actuator_forcerange[idx, 1]),
            }
        )
    return result


def house(root):
    rows = []
    for label in ["empty", "10", "50", "165", "baseline"]:

        def read(folder, name, label=label):
            return json.loads((root / folder / label / (name + ".json")).read_text())

        for mode, a in [
            ("previous", read("old", "audit-1ms")),
            ("transfer", read("old", "transfer-1ms")),
            ("previous_close", read("r1", "transfer-1ms")),
            ("hardware_close", read("r1", "audit-1ms")),
            ("half_ms", read("r1", "audit-0.5ms")),
        ]:
            if (
                mode in ("transfer", "hardware_close")
                and rows[-1]["action_sha256"] != a["action_sha256"]
            ):
                raise ValueError("unpaired transfer")
            if mode == "half_ms" and rows[-1]["action_sha256"] != a["action_sha256"]:
                raise ValueError("unpaired timestep trial")
            peaks = a["contacts"]["peaks"]
            rows.append(
                {
                    "mode": mode,
                    "load": label,
                    **{
                        k: a[k]
                        for k in (
                            "action_sha256",
                            "positions_sha256",
                            "actions",
                            "duration_s",
                            "warnings",
                            "final_release",
                            "furniture_contacts",
                            "inside",
                            "contained",
                            "all_contained_last_second",
                            "first_success_s",
                        )
                    },
                    "peak_per_finger_N": max(c["peak_per_finger_N"] for c in a["cans"]),
                    "lifted": sum(
                        c["paired_contact_above_50cm_s"] > 1 for c in a["cans"]
                    ),
                    "substeps": a["contacts"]["samples"],
                    "overlap_mm": peaks["depth_mm"]["value"],
                    "pair_peak": peaks["pair_resultant_N"],
                    "above": a["contacts"]["samples_above"],
                }
            )
    return rows


def summary(root):
    rows = list(map(json.loads, (root / "r1-bddl.jsonl").read_text().splitlines()))
    if len({(r["profile"], r["task"]) for r in rows if r["hardware_control"]}) != 2032:
        raise ValueError("Incomplete run")
    out = {}
    for p in ("baseline", "reference"):
        batch = [r for r in rows if r["profile"] == p]
        out[p] = {
            "tested": len(batch),
            "ok": sum(r["ok"] for r in batch),
            "scored": sum(bool(r.get("scored")) for r in batch),
            "passive_success": sum(bool(r.get("passive_success")) for r in batch),
            "sampled_over_5mm": sum(r.get("peak_mm", 0) > 5 for r in batch),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    args = p.parse_args()
    data = {
        k: {"arms": arms(hw), "gauges": [gauge(w, hw) for w in (20, 35, 50, 66, 80)]}
        for k, hw in [("previous", False), ("hardware", True)]
    }
    if args.root:
        data.update(house=house(args.root), bddl=summary(args.root))
    print(json.dumps(data, indent=2, allow_nan=False))
