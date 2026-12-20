"""Cross material and control on one original recorded XML episode per LIBERO task."""

import argparse
import hashlib
import json
import multiprocessing as mp
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.materials import apply

from .libero_demo import Libero, restore, task_map
from .libero_demo_fetch import destination, manifest


def replay(e, t, ep, component=None):
    a, x = t["actions"], t["states"]
    restore(e, t["model"].item(), x[0], ep)
    m, d = e.model, e.data
    if component is not None:
        if e.physics != "baseline" or component not in {"friction", "mass"}:
            raise ValueError(component)
        keep = (
            ("geom_friction",) if component == "mass" else ("body_mass", "body_inertia")
        )
        original = {k: getattr(m, k).copy() for k in keep}
        apply(m, d)
        for k, v in original.items():
            getattr(m, k)[:] = v
        mj.mj_setConst(m, mj.MjData(m))
        mj.mj_forward(m, d)
        np.testing.assert_allclose(e.env.get_sim_state(), x[0], rtol=0, atol=1e-10)
    # Only call an object a lift target if the recording raised its origin by >=3 cm.
    lifted = {}
    for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
        i = m.jnt_qposadr[j]
        z = x[:, i + 3]
        if np.max(z) - z[0] >= 0.03:
            b = int(m.jnt_bodyid[j])
            lifted[b] = (i, float(np.max(z) - z[0]))
    body = m.geom_bodyid
    fingers = {
        m.body(name).id: j
        for j, name in enumerate(
            [
                "gripper0_leftfinger",
                "gripper0_rightfinger",
                "gripper0_finger_joint1_tip",
                "gripper0_finger_joint2_tip",
            ]
        )
    }
    bilateral = {b: 0 for b in lifted}
    heights = {b: 0.0 for b in lifted}
    arm = []
    offsets = []
    first = None
    initial = bool(e.env.check_success())
    for k, act in enumerate(a, 1):
        _, _, success, _, _ = e.step(act)
        if success and first is None:
            first = k
        if d.warning.number.any() or not np.all(np.isfinite(d.qacc)):
            raise RuntimeError("solver")
        if k < len(x):
            arm.append(float(np.max(abs(d.qpos[:7] - x[k, 1:8]))))
            if lifted:
                offsets.append(
                    max(
                        float(np.linalg.norm(d.qpos[j : j + 3] - x[k, j + 1 : j + 4]))
                        for j, _ in lifted.values()
                    )
                )
        touched = {b: set() for b in lifted}
        for c in d.contact:
            if not touched:
                break
            if c.efc_address < 0:
                continue
            left, right = body[c.geom]
            for f, b in ((left, right), (right, left)):
                if f in fingers and m.body_rootid[b] in touched:
                    touched[m.body_rootid[b]].add(fingers[f] % 2)
        for b, (j, _) in lifted.items():
            bilateral[b] += int(len(touched[b]) == 2)
            heights[b] = max(heights[b], float(d.qpos[j + 2] - x[0, j + 3]))

    def crossing(errors, tol):
        return next((i for i, v in enumerate(errors, 1) if v > tol), None)

    return {
        "n": len(a),
        "steps": k,
        "first_success": first,
        "initial_success": initial,
        "final_success": bool(success),
        "arm_over_05rad": crossing(arm, 0.05),
        "object_over_2cm": crossing(offsets, 0.02),
        "objects": {
            m.body(b).name: {
                "source_lift_mm": round(ref * 1000, 2),
                "replay_lift_mm": round(heights[b] * 1000, 2),
                "both_fingers": bilateral[b],
                "mass_g": round(m.body_mass[b] * 1000, 2),
            }
            for b, (_, ref) in lifted.items()
        },
    }


def run(job):
    path, suite, index, ep, split = job
    with np.load(path, allow_pickle=False) as z:
        trace = dict(z)
    result = {
        "suite": suite,
        "index": index,
        "episode": ep,
        "source": path.parent.name,
        "action_sha256": hashlib.sha256(trace["actions"].tobytes()).hexdigest(),
    }
    modes = ("friction", "mass") if split else ("baseline", "reference")
    for i, j in product(modes, ("baseline", "reference")):
        with Libero(suite, index, physics="baseline" if split else i, control=j) as env:
            result[i[0] + j[0]] = replay(env, trace, ep, i if split else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache", type=Path, default=Path.home() / "nvme1/libexp-replay")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument(
        "--split",
        action="store_true",
        help="Cross mass-only and friction-only with both control profiles",
    )
    a = p.parse_args()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.touch()
    existing = list(map(json.loads, a.output.read_text().splitlines()))
    if any(("fb" in r) != a.split for r in existing):
        p.error("Use separate logs for material split and combined runs")
    done = {(r["suite"], r["index"], r["episode"]) for r in existing}
    tasks = task_map("libero")
    jobs = [
        (destination(a.cache, r, a.episode), s, i, a.episode, a.split)
        for r in manifest(a.cache)
        for s, i in tasks[r["path"]]
        if (s, i, a.episode) not in done
    ]
    with (
        mp.get_context("spawn").Pool(a.workers, maxtasksperchild=12) as pool,
        a.output.open("a") as f,
    ):
        for result in pool.imap_unordered(run, jobs):
            print(json.dumps(result), file=f, flush=True)
