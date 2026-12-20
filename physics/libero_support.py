"""Check release penetrations with and without vertical support correction."""

import argparse
import gc
import gzip
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.control import configure_panda
from emb.diagnostics import deepest, resolve_support
from emb.libero import Libero
from emb.materials import apply

SOURCE = Path(__file__).resolve().parents[1] / "docs/physics/sweeps"
PROFILES = ("baseline", "reference")


def jobs(family):
    groups = defaultdict(dict)
    with (
        gzip.open(SOURCE / "initial-plus.jsonl.gz", "rt")
        if family == "plus"
        else open(SOURCE / f"initial-{family}.jsonl")
    ) as f:
        for row in map(json.loads, f):
            if not row.get("over_5mm"):
                continue
            key = (row["suite"], row.get("representative", row.get("task")))
            groups[key][row.get("pose", 0)] = row["over_5mm"]
    return [
        (suite, index, episodes)
        for (suite, index), episodes in sorted(
            groups.items(), key=lambda x: -sum(map(len, x[1].values()))
        )
    ]


def start(e, state):
    m, d = e.model, e.data
    mj.mj_resetData(m, d)
    d.time = state[0]
    d.qpos[:] = state[1 : 1 + m.nq]
    d.qvel[:] = state[1 + m.nq :]
    mj.mj_forward(m, d)
    if d.warning.number.any() or not np.isfinite(d.qacc).all():
        raise ValueError("invalid restored state")


def check(e, state):
    m = e.model
    start(e, state)
    before = deepest(e)
    if before.get("depth_mm", 0) <= 5:
        raise ValueError(("mismatched initial scan", before))
    _, lifts = resolve_support(e)
    expected = state.copy()
    for name, amount in lifts.items():
        joint = m.body(name).jntadr[0]
        if m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE or not 0.005 < amount < 0.1:
            raise ValueError("unexpected repair")
        expected[3 + m.jnt_qposadr[joint]] += amount
    np.testing.assert_allclose(e.env.get_sim_state(), expected, rtol=0, atol=1e-10)
    # Reset solver warmstart identically for comparing forces.
    start(e, expected)
    after = deepest(e)
    return [
        round(before["depth_mm"], 6),
        round(after.get("depth_mm", 0), 6),
        round(before["normal_N"], 6),
        round(after.get("normal_N", 0), 6),
        {k: round(v * 1000, 6) for k, v in lifts.items()},
        after.get("depth_mm", 0) > 5,
    ]


def inspect(job):
    gc.collect()
    suite, index, variants = job
    with Libero(suite, index) as e:
        e.reset()
        robot = e.env.robots[0].robot_model
        results = []
        for profile in PROFILES:
            if profile == "reference":
                from emb import pro

                apply(e.model, e.data, scale=pro.scale_map(e.cfg) if e.cfg else {})
                configure_panda(e.model)
            for variant, episodes in variants.items():
                pose = None
                if variant:
                    from libero.libero.envs import robots

                    pose = getattr(
                        robots, type(robot).__name__ + str(variant)
                    ).init_qpos.fget(robot)
                values = {}
                for ep in episodes:
                    state = e.states[ep].copy()
                    if pose is not None:
                        state[1:8] = pose
                    if e.cfg:
                        from emb.pro import initialize

                        state = initialize(e, state)
                    values[ep] = check(e, state)
                results.append(
                    {
                        "suite": suite,
                        "model": index,
                        "pose": variant,
                        "profile": profile,
                        "checks": values,
                    }
                )
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=28) as pool:
        for rows in pool.imap_unordered(inspect, jobs(a.family)[a.start : a.stop]):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
