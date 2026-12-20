"""Check a fixed-size trial against its plan, raw load samples, geometry and rewards."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.adult import ADULT, SIZED, Fabric, fabric, pattern, pose
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter
from physics.random_fold import collect_trial, paired_contacts, write


def marker_heights(mode, qpos, episode=0):
    """Height of each mapped landmark above the work surface, in mm at 25 Hz."""
    with RoboDojo("fold_clothes", physics="reference", cloth=mode) as env:
        env.reset(episode)
        adapter = Adapter(env)
        m, d = env.model, env.data
        z = d.geom("table").xpos[2] + m.geom("table").size[2]
        series = {key: [] for key in adapter.landmarks}
        for q in qpos:
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            adapter.update()
            for key, values in series.items():
                values.append((adapter.position(key)[2] - z) * 1000)
        return {key: np.array(values) for key, values in series.items()}


def carry_stages(stages, adult):
    # The right arm approaches during the end of the left tuck. A single
    # CSV label can encode only one. Preserve the CSV for replay and count
    # the left carry through its own release, matching the right duration.
    adjusted = stages.copy()
    if (
        adult
        and len(stages) == 481
        and stages[112] == "left_tuck"
        and stages[113] == "right_approach"
    ):
        adjusted[113:122] = "left_tuck"
    return adjusted


def check(folder, plan):
    report = json.loads((folder / "judge.json").read_text())
    mode = report["cloth"]
    if mode not in ("sewn_panel", *SIZED):
        raise ValueError("Expected the original panel or a size experiment")
    material = fabric(mode) if mode in SIZED else Fabric(180, 8)

    episode = report["episode"]
    identity = {"episode": episode}
    if mode in ADULT:
        shift, angle = pose(episode)
        identity.update(
            xy_m=shift.tolist(),
            yaw_deg=float(np.rad2deg(angle)),
            initial_vertices_sha256=hashlib.sha256(
                pattern(mode, episode)[0].tobytes()
            ).hexdigest(),
        )
    row = collect_trial(
        folder, plan, report, identity, "fold_clothes", episode, mode, plan.stem
    )
    if row["evidence_binding"] != "bound" or row["integration_strain"] is None:
        raise ValueError("Run with --verify --measure-strain before collecting")
    with (
        np.load(folder / "trace.npz", allow_pickle=False) as tr,
        np.load(folder / "metrics.npz", allow_pickle=False) as data,
    ):
        stages = carry_stages(tr["stage"], mode in ADULT)
        row["paired_contact_during_carry"] = paired_contacts(stages, tr["contacts"])
        heights = marker_heights(mode, tr["qpos"], episode)
        windows = {
            "left": ("left_lift", "left_cross", "left_tuck"),
            "right": ("right_lift", "right_cross", "right_tuck"),
            "hem": ("lower_hem_lift", "lower_raise", "lower_roll"),
        }
        carry = {}
        stride = len(data["time_s"]) // len(stages)
        for phase, keys in windows.items():
            frames = np.isin(stages, keys)
            if not frames.any():
                continue
            carry[phase] = {"frames": int(frames.sum())}
            if phase == "hem":
                both = (tr["contacts"] > 0).all(axis=1) & frames
                lower = np.minimum(heights["left_hem"], heights["right_hem"])
                carry[phase]["paired_height_mm"] = float(lower[both].max(initial=0))
            for side in ["left", "right"] if phase == "hem" else [phase]:
                key = side + ("_hem" if phase == "hem" else "_sleeve")
                carried_z = heights[key][frames]
                carry[phase][side + "_peak_height_mm"] = float(carried_z.max())
                carry[phase][side + "_end_height_mm"] = float(carried_z[-1])
                normal = data[side + "_fingers_N"].reshape(-1, stride)[frames]
                carry[phase][side + "_median_N"] = float(np.median(normal))
                carry[phase][side + "_peak_N"] = float(normal.max())
    return {
        **row,
        "adult": mode in ADULT,
        "gsm": material.gsm,
        "per_slide_limit_N": material.effort,
        "thickness_mm": material.THICKNESS * 1000,
        "bending_N_m": material.BENDING,
        "final_height_mm": {key: float(v[-1]) for key, v in heights.items()},
        "carry_finger_loads": carry,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("plan", type=Path)
    options = parser.parse_args()
    result = check(options.folder, options.plan)
    write(options.folder / "size.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
