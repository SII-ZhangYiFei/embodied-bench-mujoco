"""Pinch and release the flat shirt using only X5 joint commands, layout 0."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from emb.dojo import RoboDojo


def pose(d):
    b = d.body("left_link6")
    R = b.xmat.reshape(3, 3)
    return b.xpos + R[:, 0] * 0.15727, R


def solve(m, d, goal, yaw, q=None):
    """Bounded IK on scratch data. Wrist rotation may relax at joint limits."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0])
    x = np.array([0, 0, -1])
    R0 = np.column_stack([x, y, np.cross(x, y)])

    def fn(q):
        d.qpos[:6] = q
        mj.mj_kinematics(m, d)
        p, R = pose(d)
        return np.r_[p - goal, 0.10 * (R - R0).ravel()]

    r = least_squares(
        fn,
        [0, 1.2, 0.95, 0, 1, 0] if q is None else q,
        bounds=m.jnt_range[:6].T,
        gtol=1e-10,
    )
    return r.x, np.linalg.norm(r.fun)


def actions(e):
    """Joint targets for a single fixed demonstration. Right arm remains home."""
    x, y, h, yaw, ini, closed, top = -0.02, -0.165, 0.765, 1.82, 0.036, 0.003, 1.18
    m = e.model
    kin = mj.MjData(m)
    q, mx = solve(m, kin, [x, y, 0.9], yaw)
    if mx > 0.001:
        raise RuntimeError("Cannot reach initial pose")
    steps = []

    def reach(p, grip, N):
        start = steps[-1] if steps else np.r_[[-0.30, -0.215, 0.92], 0.044]
        for u in np.linspace(0, 1, N + 1)[1:]:
            u = u * u * (3 - 2 * u)
            steps.append((1 - u) * start + u * np.r_[p, grip])

    reach([x, y, 0.90], ini, 22)
    reach([x, y, h], ini, 13)
    reach([x, y, h], ini, 4)
    reach([x, y, h], closed, 9)
    reach([x, y, h], closed, 4)
    reach([x, y, top], closed, 31)
    reach([x, y, top], closed, 12)
    reach([x, y, top], ini, 10)
    reach([x, y, top], ini, 12)
    plan = []
    for i, cmd in enumerate(steps):
        if i < 22:
            u = (i + 1) / 22
            plan.append(np.r_[q * u * u * (3 - 2 * u), cmd[3] / 0.044])
        else:
            q, mx = solve(m, kin, cmd[:3], yaw, q)
            plan.append(np.r_[q, cmd[3] / 0.044])

    return np.column_stack([plan, np.tile(e.neutral[7:], (len(plan), 1))])


def run(out, cloth="flex"):
    out.mkdir(parents=True, exist_ok=True)
    with RoboDojo("fold_clothes", physics="reference", cloth=cloth) as e:
        e.reset(0)
        m, d = e.model, e.data
        table = m.geom("table").id
        z0 = d.geom_xpos[table, 2] + m.geom_size[table, 2]
        pads = [m.body("left_link" + str(i)).id for i in (7, 8)]
        plan = actions(e)
        frames = []
        rows = []
        for act in plan:
            _, _, success, _, _ = e.step(act)
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                raise RuntimeError("Unstable simulation")
            if d.xfrc_applied.any() or d.qfrc_applied.any():
                raise RuntimeError("Unexpected external force")
            c = d.contact
            active = (c.flex >= 0).any(axis=1) & (c.efc_address >= 0)
            # Each flex-to-rigid contact has exactly one valid geom id.
            geoms = c.geom.max(axis=1)
            counts, normals = [], []
            for pad in pads:
                contacts = np.flatnonzero(
                    active & (geoms >= 0) & (m.geom_bodyid[geoms.clip(min=0)] == pad)
                )
                counts.append(len(contacts))
                wrench = np.zeros(6)
                normal = 0.0
                for i in contacts:
                    mj.mj_contactForce(m, d, int(i), wrench)
                    normal += float(wrench[0])
                normals.append(normal)
            z = d.flexvert_xpos[:, 2] - z0
            rows.append(
                {
                    "time": float(d.time),
                    "finger_contacts": counts,
                    "finger_normal_sum_N": normals,
                    "min_clearance_mm": float((z.min() - m.flex_radius[0]) * 1e3),
                    "mean_height_mm": float(z.mean() * 1e3),
                    "max_height_mm": float(z.max() * 1e3),
                    "max_contact_depth_mm": float(-1000 * c.dist.min(initial=0)),
                    "max_edge_extension_pct": float(
                        100 * (np.max(d.flexedge_length / m.flexedge_length0) - 1)
                    ),
                }
            )
            frames.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.time))
        np.savez(
            out / "trace.npz",
            actions=plan,
            **dict(
                zip(
                    ["qpos", "qvel", "ctrl", "time"],
                    map(np.array, zip(*frames, strict=True)),
                    strict=True,
                )
            ),
        )
        held = [r for r in rows if all(r["finger_contacts"])]
        clear = [r for r in held if r["min_clearance_mm"] > 1]
        report = {
            "task": e.task,
            "episode": 0,
            "physics": e.physics,
            "cloth": e.cloth,
            "mujoco": mj.__version__,
            "hz": 25,
            "frames": len(rows),
            "bilateral_frames": len(held),
            "fully_clear_bilateral_frames": len(clear),
            "median_clear_pad_normals_N": np.median(
                [r["finger_normal_sum_N"] for r in clear], axis=0
            ).tolist()
            if clear
            else None,
            "max_clearance_held_mm": max(
                (r["min_clearance_mm"] for r in held), default=None
            ),
            "max_mean_lift_held_mm": max(
                (r["mean_height_mm"] - rows[10]["mean_height_mm"] for r in held),
                default=None,
            ),
            "max_depth_sampled_mm": max(r["max_contact_depth_mm"] for r in rows),
            "released": not any(rows[-1]["finger_contacts"])
            and rows[-1]["min_clearance_mm"] < 1,
            "task_success": success,
        }
        print(json.dumps(report, indent=2))
        (out / "grasp.json").write_text(
            json.dumps({**report, "samples": rows}, indent=2) + "\n"
        )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/grip"))
    parser.add_argument("--cloth", choices=["flex", "legacy"], default="flex")
    args = parser.parse_args()
    run(args.out, args.cloth)
