"""Audit unique Plus release states and Panda poses without repeating image-only variants."""

import argparse
import gc
import json
import multiprocessing as mp
import re
from collections import defaultdict

import mujoco as mj
import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero
from emb.variants import catalogue


def groups():
    for suite, tasks in catalogue("plus").items():
        by_file = defaultdict(lambda: defaultdict(list))
        for idx, t in enumerate(tasks):
            match = re.search(r"_initstate_([1-9]\d*)", t.name)
            by_file[t.init][match[1] if match else "0"].append(idx)
        for variants in by_file.values():
            yield suite, dict(variants)


def audit(job):
    gc.collect()
    suite, variants = job
    results = []
    with Libero(suite, variants["0"][0]) as e:
        e.reset()
        m, d = e.model, e.data
        robot = e.env.robots[0].robot_model
        for variant, indices in variants.items():
            pose = None
            if variant != "0":
                from libero.libero.envs import robots

                cls = getattr(robots, type(robot).__name__ + variant)
                pose = cls.init_qpos.fget(robot)
            failures = []
            worst = {}
            for ep, state in enumerate(e.states):
                mj.mj_resetData(m, d)
                d.time = state[0]
                d.qpos[:] = state[1 : 1 + m.nq]
                d.qvel[:] = state[1 + m.nq :]
                if pose is not None:
                    d.qpos[:7] = pose
                mj.mj_forward(m, d)
                if not np.all(np.isfinite(d.qacc)) or d.warning.number.any():
                    raise ValueError((suite, indices[0], ep))
                contact = deepest(e)
                if contact.get("depth_mm", 0) > 5:
                    failures.append(ep)
                if contact.get("depth_mm", 0) > worst.get("depth_mm", 0):
                    worst = {**contact, "episode": ep}
            results.append(
                {
                    "suite": suite,
                    "representative": variants["0"][0],
                    "task_indices": indices,
                    "pose": int(variant),
                    "restored": len(e.states),
                    "over_5mm": failures,
                    "worst": worst,
                }
            )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--start", type=int, default=0, help="First unique state file (zero based)"
    )
    p.add_argument("--stop", type=int, help="Exclusive end of state file range")
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=32) as pool:
        for rows in pool.imap_unordered(audit, list(groups())[a.start : a.stop]):
            for item in rows:
                print(json.dumps(item), flush=True)
