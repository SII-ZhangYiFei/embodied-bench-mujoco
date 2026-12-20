"""Compare frozen command envelopes with full upstream episodes."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.native_tasks import make, names


def run(job):
    suite, task, seed, hardware, repaired = job
    with make(suite, task, hardware_control=hardware) as e:
        obs = e.reset(seed)
        if repaired:
            # Secondary experiment only. Retain fixture, contact and object
            # changes. Reapply the fixed profile before the first action.
            from emb.metaworld_force import configure_force
            from emb.metaworld_limits import workpiece_limits
            from emb.metaworld_repair import configure
            from emb.native_control import sawyer

            obs, changes = configure(e.task, e.env, obs)
            changes.update(workpiece_limits(e.task, e.model))
            configure_force(e.task, e.model, changes)
            if sawyer(e.model) != e.changes[0]:
                raise RuntimeError("Inconsistent Sawyer profile")
        audit = ContactAudit(e.model, e.data)
        total = 0.0
        ever = False
        with audit.observe():
            for t in range(e.horizon):
                act = e.scripted_action(obs)
                obs, r, term, trunc, info = e.step(act)
                if e.env._did_see_sim_exception or not np.isfinite(r):
                    raise ValueError(job)
                total += r
                ever |= info["success"]
                if term or trunc:
                    break
        return {
            "repaired": repaired,
            "suite": suite,
            "task": task,
            "seed": seed,
            "hardware": hardware,
            "steps": t + 1,
            "return": total,
            "ever": ever,
            "final": info["success"],
            "samples": audit.samples,
            **{k: v["value"] for k, v in audit.peaks.items()},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--first", type=int, default=0)
    p.add_argument(
        "--repaired",
        action="store_true",
        help="Run only the secondary experiment with modified fixtures, geometry and contacts",
    )
    args = p.parse_args()
    jobs = [
        ("metaworld", task, seed, hardware, args.repaired)
        for seed in range(args.first, args.first + args.seeds)
        for task in names("metaworld")
        for hardware in ((True,) if args.repaired else (False, True))
    ]
    with get_context("spawn").Pool(args.workers) as pool, args.out.open("w") as out:
        for row in pool.imap(run, jobs):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
