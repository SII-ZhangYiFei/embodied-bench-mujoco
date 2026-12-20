"""Sample measured support joint motion at 1 kHz during selected release recordings."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo
from emb.peer import drive, finger_vertices
from emb.trajectories import read
from physics.peer_contacts import _setup_tic

# Franka.usd physxJoint:maxJointVelocity, converted to SI for revolute joints.
LIMIT = np.r_[np.deg2rad([124.61832] * 4 + [149.542] * 3), 0.2, 0.2]


def measure(job):
    task, index, shape = job
    with RoboDojo(task, peer_fingers=shape) as e:
        key = index
        e.reset(0 if task == "play_tic_tac_toe" else index)
        if task == "play_tic_tac_toe":
            _setup_tic(e, index)
            key = f"{index // 9}_{index % 9}"
        elif task == "make_kong":
            xs = [e.targets[f"mahjong{i}_0"]["default_pos"][0] for i in range(5, 9)]
            key = sorted(xs).index(xs[e.tile])
        q, _ = read(task, key)
        m, d = e.model, e.data
        n = len(q) * 4
        positions = np.empty((n, 9))
        velocities = np.empty_like(positions)
        force = np.empty_like(positions)
        # The X5 arms keep their initial controls. Advance support by one
        # 4 ms command every four simulation steps, exactly as RoboDojo.step.
        for i in range(n):
            drive(e)
            mj.mj_step(m, d)
            positions[i] = d.qpos[16:25]
            velocities[i] = d.qvel[16:25]
            force[i] = d.actuator_force[16:25]
        err = positions[3::4] - q
        return {
            "task": task,
            "case": index,
            "shape": shape,
            "samples": n,
            "arm_rmse_rad": np.round(
                np.sqrt(np.mean(err[:, :7] ** 2, axis=0)), 5
            ).tolist(),
            "arm_peak_Nm": np.round(np.max(abs(force[:, :7]), axis=0), 4).tolist(),
            "arm_peak_rad_s": np.round(
                np.max(abs(velocities[:, :7]), axis=0), 4
            ).tolist(),
            "arm_over_limit_ms": int(
                np.any(abs(velocities[:, :7]) > LIMIT[:7], axis=1).sum()
            ),
            "jaw_peak_m_s": round(float(abs(velocities[:, 7:]).max()), 5),
            "jaw_peak_N": round(float(abs(force[:, 7:]).max()), 4),
            "jaw_over_limit_ms": int(
                np.any(abs(velocities[:, 7:]) > LIMIT[7:], axis=1).sum()
            ),
            "warnings": int(d.warning.number.sum()),
        }


if __name__ == "__main__":
    finger_vertices("left")
    cases = [
        (task, i, g)
        for task, ids in [
            ("make_kong", (0, 1, 4, 9)),
            ("play_tic_tac_toe", (0, 11, 24, 35)),
            ("imitate_sorting_sequence", (0, 4, 7, 36)),
        ]
        for i in ids
        for g in ("box", "usd")
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for row in pool.map(measure, cases):
            print(json.dumps(row, allow_nan=False), flush=True)
