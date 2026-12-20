"""Compare native DMC and adapter observations, reward, discount and dynamics."""

import argparse
import json
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np

from emb import dmc
from emb.diagnostics import deepest


def compare(env, upstream, obs, ts):
    if list(obs) != list(ts.observation):
        raise ValueError("Observation keys differ")
    for key, value in obs.items():
        a, b = np.asarray(value), np.asarray(ts.observation[key])
        if a.dtype != b.dtype or not np.array_equal(a, b) or not np.isfinite(a).all():
            raise ValueError(f"Observation mismatch at {env.steps}: {key}")
    d = upstream.physics.data.ptr
    for key in ("qpos", "qvel", "act", "ctrl", "sensordata", "time"):
        a, b = getattr(env.data, key), getattr(d, key)
        if not np.array_equal(a, b) or not np.isfinite(a).all():
            raise ValueError(f"State mismatch at {env.steps}: {key}")
    if env.data.warning.number.any() or d.warning.number.any():
        raise ValueError(f"MuJoCo warning at {env.steps}")


def verify(task, seed, limit):
    from dm_control import manipulation, suite

    domain, name = task.split("-", 1)
    is_jaco = domain == "manipulation"
    with dmc.make(task) as env:
        obs = env.reset(seed)
        native = (
            manipulation.load(name, seed=seed)
            if is_jaco
            else suite.load(domain, name, task_kwargs={"random": seed})
        )
        try:
            ts = native.reset()
            compare(env, native, obs, ts)
            spec = native.action_spec()
            rng = np.random.default_rng(seed)
            total = 0.0
            peak = deepest(env)
            for _ in range(limit):
                action = rng.uniform(-0.03, 0.03, spec.shape).astype(spec.dtype)
                ts = native.step(action.copy())
                obs, reward, terminated, truncated, info = env.step(action)
                compare(env, native, obs, ts)
                if not (
                    np.isfinite(reward)
                    and reward == ts.reward
                    and info["discount"] == ts.discount
                    and info["step_type"] == ts.step_type.name
                    and terminated == (ts.last() and ts.discount == 0)
                    and truncated == (ts.last() and ts.discount != 0)
                ):
                    raise ValueError(f"Outcome mismatch at {env.steps}")
                total += reward
                if env.data.ncon and -1000 * env.data.contact.dist.min() > peak.get(
                    "depth_mm", 0
                ):
                    sample = deepest(env)
                    if sample.get("depth_mm", 0) > peak.get("depth_mm", 0):
                        peak = sample
                if ts.last():
                    break
            # dm_control may refresh positions after the last solve. Matching
            # contact indices to older constraint forces is not reliable.
            peak.pop("normal_N", None)
            return {
                "task": task,
                "steps": env.steps,
                "nominal_horizon": env.horizon,
                "final_type": ts.step_type.name,
                "discount": float(ts.discount),
                "episode_return": total,
                "peak_contact": peak,
                "exact": True,
            }
        finally:
            if not is_jaco:
                native.physics.free()
            native.close()


def check(job):
    try:
        return verify(*job)
    except Exception as exc:  # noqa: BLE001 - retain failed tasks in the report
        traceback.print_exc()
        return {"task": job[0], "exact": False, "error": f"{type(exc).__name__}: {exc}"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.limit < 1 or args.workers < 1:
        p.error("Use positive step and worker limits")
    jobs = [(t, args.seed, args.limit) for t in dmc.names()]
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = []
        for row in pool.map(check, jobs):
            print(row["task"], row["exact"], row.get("steps"), flush=True)
            results.append(row)
    report = {
        "mujoco": mj.__version__,
        "dm_control": version("dm-control"),
        "seed": args.seed,
        "limit": args.limit,
        "tasks": results,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(r["exact"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
