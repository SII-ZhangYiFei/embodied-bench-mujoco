"""Map a known dual-X5 tape onto a different flat garment before rollout.

This is an open-loop, layout-informed controller. It only reads initial garment
metadata. Independent IK may command overlapping arms. Only use in simulation.
The original tape always stays available for paired measurements.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.assets import layout
from emb.cloth import markers, pattern
from emb.dojo import RoboDojo
from emb.dojo_assets import folder
from examples.cloth_grasp import pose, solve
from examples.dual_fold import read_plan

PLANS = Path(__file__).resolve().parents[1] / "docs/physics/fabric/sewn"


def garment(task, episode):
    description = json.loads(layout(task, episode).read_text())
    shirt = description["Garment"]["Top_Long"][0]
    _, _, _, axes = pattern(description, "sewn_recovery")
    points = markers(folder("Garment", shirt))
    return (
        np.array(shirt["default_pos"][:2]),
        axes,
        {key: xy * shirt["scale"][:2] for key, xy in points.items()},
    )


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def map_xy(xy, source, target, frame, side):
    """Follow the sleeve opening during its pickup, then the torso and hem."""
    center, axes, ref = source
    new_center, new_axes, pts = target
    local = (xy - center) @ axes

    def extent(points):
        return np.array(
            [
                points["right_hem"][0] - points["left_hem"][0],
                points["right_shoulder"][1] - points["right_hem"][1],
            ]
        )

    def hem(points):
        return 0.5 * (points["left_hem"] + points["right_hem"])

    mapped = hem(pts) + (local - hem(ref)) * extent(pts) / extent(ref)
    # Carry the real offset of each cuff relative to the torso. Use the same
    # interpolation on left and right during the corresponding sleeve motion.
    key = side + "_sleeve"
    cuff = pts[key] + local - ref[key]
    weight = (
        1 - smooth((frame - 63) / 55)
        if side == "left"
        else smooth((frame - 94) / 61) * (1 - smooth((frame - 194) / 55))
    )
    return new_center + ((1 - weight) * mapped + weight * cuff) @ new_axes.T


def screen_arms(model, commands):
    """Check requested postures only. Tracking dynamics can cause other contacts."""
    scratch = mj.MjData(model)
    candidates = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
    left, right = (
        [
            g
            for g in candidates
            if model.body(model.geom_bodyid[g]).name.startswith(prefix)
        ]
        for prefix in ("left_", "right_")
    )
    pairs = [
        (a, b)
        for a in left
        for b in right
        if (model.geom_contype[a] & model.geom_conaffinity[b])
        or (model.geom_contype[b] & model.geom_conaffinity[a])
    ]
    frames = []
    for step, action in enumerate(commands, 1):
        arm = action.reshape(2, 7)
        jaw = arm[:, 6] * 0.044
        scratch.qpos[:16] = np.column_stack([arm[:, :6], jaw, jaw]).ravel()
        mj.mj_fwdPosition(model, scratch)
        if any(
            mj.mj_geomDistance(model, scratch, a, b, 0.05, None) <= 0 for a, b in pairs
        ):
            frames.append(step)
    return frames


def retarget(model, commands, source, target):
    if commands.shape != (446, 14):
        raise ValueError("Expected a 446-frame sewn shirt reference")
    result = commands.copy()
    scratch = mj.MjData(model)
    rotation = target[1] @ source[1].T
    offset = np.arctan2(rotation[1, 0], rotation[0, 0])
    errors = []
    positional = []
    for arm, side in enumerate(("left", "right")):
        joints = slice(arm * 7, arm * 7 + 6)
        delta = np.array([arm * 0.6, 0, 0])
        q = None
        for i in range(23, 403):
            base = commands[i, joints]
            scratch.qpos[:6] = base
            mj.mj_kinematics(model, scratch)
            pos, rot = pose(scratch)
            weight = 1 - smooth((i - 389) / 14)
            xy = pos[:2] + delta[:2]
            goal = pos.copy()
            goal[:2] += weight * (map_xy(xy, source, target, i, side) - xy)
            yaw = np.arctan2(rot[1, 1], rot[0, 1]) + weight * offset
            q, err = solve(model, scratch, goal, yaw, base if q is None else q)
            scratch.qpos[:6] = q
            mj.mj_kinematics(model, scratch)
            positional.append(np.linalg.norm(pose(scratch)[0] - goal))
            errors.append(err)
            result[i, joints] = q
        # Preserve the source ramp into the first approach posture, including
        # the original gripper openings and all retreat and homing commands.
        start = commands[23, joints]
        ramp = (commands[:23, joints] @ start) / (start @ start)
        result[:23, joints] = ramp[:, None] * result[23, joints]
    return result, {
        "requested_arm_overlap_steps": screen_arms(model, result),
        "max_weighted_pose_residual": float(max(errors)),
        "max_target_error_mm": float(max(positional) * 1000),
        "p95_target_error_mm": float(np.percentile(positional, 95) * 1000),
    }


def generate(plan, out, task, episode):
    if plan.resolve() == out.resolve():
        raise ValueError("Keep the input plan separate from its retargeted output")
    stages, commands = read_plan(plan)
    if len(stages) != 446 or [stages[i] for i in (23, 63, 194, 389, 403)] != [
        "left_approach",
        "left_hold",
        "right_hold",
        "lower_clear",
        "withdraw",
    ]:
        raise ValueError("Expected the sewn plan phase schedule")
    with RoboDojo(task, physics="reference", cloth="sewn_recovery") as env:
        env.reset(episode)
        result, report = retarget(
            env.model, commands, garment("fold_clothes", 0), garment(task, episode)
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    with plan.open() as f, out.open("w", newline="") as w:
        rows = csv.writer(w, lineterminator="\n")
        rows.writerow(next(csv.reader(f)))
        for name, a in zip(stages, result, strict=True):
            rows.writerow([name, *a])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLANS / "plan.csv")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(generate(args.plan, args.out, "fold_clothes_random", args.episode))
    )
