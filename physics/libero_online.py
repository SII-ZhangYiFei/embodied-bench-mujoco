"""Open-loop reachability probes using public task resets without source XML."""

import argparse
import json
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_split import split
from physics.fair_libero import replay_jobs
from physics.libero_demo import pose_hash, release_models


def trial(job, *, wait=False):
    suite, task, episode, src, _ = job
    with np.load(src, allow_pickle=False) as f:
        commands = f["actions"]
    if wait:
        from physics.panda_timing import retime

        commands = np.stack(list(retime(commands, 8)))
    result = []
    for hardware in (True,) if wait else (False, True):
        with Libero(suite, task, hardware_control=hardware, benchmark=True) as e:
            e.reset(episode)
            initial = pose_hash(e)
            if result and initial != result[0]["initial"]:
                raise ValueError("Unpaired online reset")
            passive = bool(e.env.check_success())
            first = None
            budget = None
            audit = ContactAudit(e.model, e.data)
            with audit.observe():
                for _ in range(10):
                    passive |= bool(e.step(e.neutral)[-1]["success"])
                for a in commands:
                    _, _, _, trunc, info = e.step(a)
                    if info["success"] and first is None:
                        first = e.steps
                    if budget is None and (
                        first
                        or e.steps >= 280
                        or e.steps >= 10 + len(commands)
                        or trunc
                    ):
                        budget = {
                            "steps": e.steps,
                            "ever": first is not None and not passive,
                            "peak_depth_mm": audit.peak_depth_mm(),
                            "peak_pair_N": audit.peaks.get("pair_resultant_N", {}).get(
                                "value", 0.0
                            ),
                            "warnings": int(e.data.warning.number.sum()),
                        }
                    if trunc:
                        break
            result.append(
                {
                    "suite": suite,
                    **({"wait_steps": 8} if wait else {}),
                    "task": task,
                    "episode": episode,
                    "split": split(suite, task),
                    "hardware": hardware,
                    "initial": initial,
                    "passive": passive,
                    "at_most_280": budget,
                    "first_success_step": first,
                    "steps": e.steps,
                    "truncated": trunc,
                    "final": bool(info["success"]),
                    "action_hash": sha256(commands.tobytes()).hexdigest(),
                    "end": pose_hash(e),
                    "warnings": int(e.data.warning.number.sum()),
                    "substeps": audit.samples,
                    "peak_depth_mm": audit.peak_depth_mm(),
                    "peak_pair_N": audit.peaks.get("pair_resultant_N", {}).get(
                        "value", 0.0
                    ),
                }
            )
        del e
        release_models()
    return result


def timed(job):
    return trial(job, wait=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--extra",
        type=Path,
        help="Also probe the selected alternate episodes listed in a witness file",
    )
    p.add_argument(
        "--timed-short",
        action="store_true",
        help="Hardware-only 400 ms dwell sensitivity on the 30 short tasks",
    )
    args = p.parse_args()
    jobs = list(replay_jobs("libero", args.cache))
    if args.timed_short:
        if args.extra:
            p.error("Timing diagnostics use only episode 0")
        jobs = [
            j
            for j in jobs
            if j[0] in ("libero_goal", "libero_object", "libero_spatial")
        ]
    if args.extra:
        choices = {
            (r["suite"], r["task"]): r["episode"]
            for r in map(json.loads, args.extra.read_text().splitlines())
        }
        jobs.extend(
            (s, t, choices[s, t], f.with_name(f"{choices[s, t]}.npz"), None)
            for s, t, _, f, _ in jobs.copy()
            if (s, t) in choices
        )
    with get_context("spawn").Pool(args.workers) as pool:
        for batch in pool.imap(timed if args.timed_short else trial, jobs):
            for r in batch:
                print(json.dumps(r, allow_nan=False), flush=True)
