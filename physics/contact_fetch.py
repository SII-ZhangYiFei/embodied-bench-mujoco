"""Compare original policy, feedback and command smoothing on matched Fetch tasks."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from gymnasium.wrappers import TimeLimit

from emb.fetch_slew import install
from emb.native_tasks import make
from examples.fetch import TASKS, feedback

from .native_fetch_timing import EXTENDED, NATIVE, Policy, StepAudit


def run(job):
    task, seed, adaptive, horizon, controller = job
    hw = controller != "original"
    with make("fetch", task, hardware_control=hw) as e:
        if e.horizon != NATIVE or not isinstance(e.env, TimeLimit):
            raise ValueError("Unexpected Fetch horizon")
        if horizon != NATIVE:
            e.env = TimeLimit(e.env.env, max_episode_steps=horizon)
        obs = e.reset(seed)
        adaptive_policy = Policy()
        command = (
            adaptive_policy.push if task == "FetchPush-v4" else adaptive_policy.pick
        )
        a = StepAudit(e.model, e.data) if task != "FetchReach-v4" else None
        if a is None:
            from emb.contact_audit import ContactAudit

            a = ContactAudit(e.model, e.data)
        first = None
        digest = hashlib.sha256()
        start = hashlib.sha256(
            np.r_[e.data.qpos, e.data.qvel, obs["desired_goal"]].tobytes()
        ).hexdigest()
        with (
            a.observe(),
            install(e, limit=controller == "slew") if hw else nullcontext({}) as stats,
        ):
            for t in range(horizon):
                request = command(obs) if adaptive else feedback(task, obs, t)
                a.depth = 0.0
                obs, _, term, trunc, info = e.step(request)
                if t < NATIVE:
                    digest.update(e.data.qpos.tobytes())
                if info["success"] and first is None:
                    first = t + 1
                if term or trunc:
                    break
        if t + 1 != horizon:
            raise ValueError("Early stop")
        return dict(
            task=task,
            seed=seed,
            adaptive=adaptive,
            steps=horizon,
            controller=controller,
            initial=start,
            first=first,
            final=bool(info["success"]),
            native_prefix=digest.hexdigest(),
            samples=a.samples,
            **stats,
            **{k: v["value"] for k, v in a.peaks.items()},
        )


def jobs():
    for task in TASKS:
        for seed in range(20):
            for mode in ("original", "hardware", "slew"):
                yield task, seed, False, NATIVE, mode
    for task in ("FetchPush-v4", "FetchPickAndPlace-v4"):
        for seed in range(20, 40):
            for horizon in (NATIVE, EXTENDED):
                for mode in ("hardware", "slew"):
                    yield task, seed, True, horizon, mode


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers) as pool, a.path.open("w") as f:
        for row in pool.imap(run, jobs()):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
