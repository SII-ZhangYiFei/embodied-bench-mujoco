"""Compare frozen command envelopes with full upstream episodes."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.native_tasks import make, names


def run(job):
    suite, task, seed, hardware, repaired, *extra = job
    policy = extra[0] if extra else "scripted"
    with make(suite, task, hardware_control=hardware) as e:
        obs = e.reset(seed)
        if repaired:
            from emb.metaworld_repair import hardware_repair

            obs = hardware_repair(e, obs)
        audit = ContactAudit(e.model, e.data)
        if extra:
            h = hashlib.sha256()
            for x in (
                obs,
                e.data.qpos,
                e.data.qvel,
                e.model.body_pos,
                e.model.body_quat,
            ):
                h.update(x.tobytes())
            initial = h.hexdigest()
            rng = np.random.default_rng(
                seed + (names("metaworld").index(task) + 1) * 10000
            )
            actions = hashlib.sha256()
            first = None
        total = 0.0
        ever = False
        with audit.observe():
            for t in range(e.horizon):
                if policy == "scripted":
                    act = e.scripted_action(obs)
                elif policy == "neutral":
                    act = e.neutral
                elif policy == "random":
                    act = rng.uniform(-1, 1, e.neutral.shape)
                else:
                    raise ValueError(policy)
                if extra:
                    actions.update(act.tobytes())
                obs, r, term, trunc, info = e.step(act)
                if e.env._did_see_sim_exception or not np.isfinite(r):
                    raise ValueError(job)
                total += r
                if extra and info["success"] and not ever:
                    first = t + 1
                ever |= info["success"]
                if term or trunc:
                    break
        return {
            **(
                {
                    "initial": initial,
                    "action_sha256": actions.hexdigest(),
                    "first": first,
                    "policy": policy,
                    "entry": audit.entry,
                    "phase_peaks": audit.phase_peaks,
                }
                if extra
                else {}
            ),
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
