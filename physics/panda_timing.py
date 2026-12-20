"""Insert 400 ms of zero OSC deltas after each gripper direction change."""

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np

from emb.libero import Libero
from physics.libero_demo import pose_hash, release_models, restore, task_map
from physics.panda_control import Audit


def retime(actions, wait):
    for i, action in enumerate(actions):
        yield action
        if i and np.sign(action[-1]) != np.sign(actions[i - 1, -1]):
            dwell = np.zeros_like(action)
            dwell[-1] = action[-1]
            for _ in range(wait):
                yield dwell


def trial(job):
    suite, index, path = job
    try:
        with Libero(suite, index, hardware_control=True) as e:
            with np.load(path, allow_pickle=False) as tr:
                restore(e, tr["model"].item(), tr["states"][0], 0)
                source = tr["actions"]
            wait = round(0.4 * e.env.env.control_freq)
            actions = np.stack(list(retime(source, wait)))
            start = pose_hash(e)
            audit = Audit(e)
            ever = False
            with audit.observe():
                for a in actions:
                    final = bool(e.step(a)[-1]["success"])
                    ever |= final
            return {
                "suite": suite,
                "task": index,
                "episode": 0,
                "origin": e.origin,
                "hardware": True,
                "wait_per_switch": wait,
                "start_hash": start,
                "source_action_hash": hashlib.sha256(source.tobytes()).hexdigest(),
                "action_hash": hashlib.sha256(actions.tobytes()).hexdigest(),
                "source_steps": len(source),
                "steps": len(actions),
                "ever": ever,
                "final": final,
                **audit.report(),
            }
    finally:
        release_models()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    jobs = [
        (*items[0], args.cache / "traces" / key / "0.npz")
        for key, items in sorted(task_map("libero").items())
        if key.startswith(("libero_goal/", "libero_object/", "libero_spatial/"))
    ]
    if len(jobs) != 30:
        raise ValueError("Expected 30 LIBERO Goal/Object/Spatial traces")
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap(trial, jobs):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
