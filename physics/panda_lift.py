"""State-feedback robosuite Lift probe on both motor envelopes."""

import argparse
import json

import mujoco as mj
import numpy as np

from emb.suite_tasks import make
from physics.panda_control import Audit, pose_hash, release_models


def policy(e):
    m, d = e.model, e.data
    cube = d.body(e.env.cube_body_id)
    origin = cube.xpos[:2].copy()
    a = cube.xmat.reshape(3, 3)
    x = a[:, np.abs(a[1, :2]).argmax()]
    x = x * np.sign(x[1])
    z = np.array([0.0, 0.0, -1.0])
    goal_rot = np.column_stack((x, np.cross(z, x), z))
    site = m.site("gripper0_grip_site").id
    jac = np.zeros((6, m.nv))
    for height, steps, jaw in [
        (0.975, 65, -1),
        (0.821, 65, -1),
        (0.821, 24, 1),
        (0.962, 70, 1),
    ]:
        goal = np.r_[origin, height]
        for _ in range(steps):
            mj.mj_jacSite(m, d, jac[:3], jac[3:], site)
            J = jac[:, :7]
            orient = (
                np.cross(d.site_xmat[site].reshape(3, 3).T, goal_rot.T).sum(0) * 0.5
            )
            v = np.r_[2.3 * (goal - d.site_xpos[site]), 1.7 * orient]
            qdot = J.T @ np.linalg.solve(J @ J.T + 0.02**2 * np.eye(6), v)
            yield np.r_[np.clip((0.5 * qdot - 0.9 * d.qvel[:7]) / 0.5, -1, 1), jaw]


def trial(seed, hardware):
    with make("Lift", hardware_control=hardware) as e:
        e.reset(seed)
        start = pose_hash(e)
        audit = Audit(e)
        held = []
        with audit.observe():
            for a in policy(e):
                info = e.step(a)[-1]
                held.append(bool(info["success"]))
        return {
            "suite": "robosuite",
            "task": "Lift",
            "episode": seed,
            "origin": "feedback",
            "hardware": hardware,
            "start_hash": start,
            "steps": len(held),
            "ever": any(held),
            "final": held[-1],
            "held_last_second": all(held[-20:]),
            **audit.report(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=5)
    args = p.parse_args()
    for i in range(args.count):
        pair = [trial(i, h) for h in (False, True)]
        if pair[0]["start_hash"] != pair[1]["start_hash"]:
            raise ValueError("Lift initial states differ")
        for row in pair:
            print(json.dumps(row, allow_nan=False), flush=True)
        release_models()
