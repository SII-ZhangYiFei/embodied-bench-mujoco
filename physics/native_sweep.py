"""Exercise seeded resets, offscreen rendering and an independent replay per native task."""

import argparse
import hashlib
import json
import multiprocessing
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from emb import native_tasks
from emb.diagnostics import deepest


def rollout(env, seed, n, output=None):
    obs = env.reset(seed)
    m, d = env.model, env.data
    h = hashlib.sha256()

    def capture():
        for value in (d.qpos, d.qvel, d.ctrl):
            if not np.isfinite(value).all():
                raise ValueError("Non-finite dynamics")
            h.update(value.tobytes())
        if d.warning.number.any():
            raise RuntimeError("MuJoCo warning")
        return deepest(env).get("depth_mm", 0.0)

    depth = [capture()]
    initial = h.hexdigest()
    if isinstance(obs, dict) and "desired_goal" in obs:
        h.update(repr(obs["desired_goal"]).encode())
    rng = np.random.default_rng(seed)
    first = None
    for i in range(n):
        a = env.neutral.copy()
        if i:
            a = np.clip(a + rng.uniform(-0.03, 0.03, a.shape), -1, 1)
        obs, reward, done, trunc, info = env.step(a)
        success = info.get("success")
        if not np.isfinite(reward) or (
            success is not None and not isinstance(success, bool)
        ):
            raise ValueError("Invalid reward or success flag")
        h.update(
            np.array(
                [reward, done, trunc, -1 if success is None else success], float
            ).tobytes()
        )
        depth.append(capture())
        if success and first is None:
            first = env.steps
        if done or trunc:
            break
    row = {
        "initial": initial,
        "trajectory": h.hexdigest(),
        "peak_mm": round(max(depth), 5),
        "first_success": first,
        "has_success_flag": success is not None,
        "action_dim": int(a.size),
        "steps": env.steps,
        "nq": m.nq,
    }
    if output is not None:
        camera = (
            "fixed"
            if getattr(env, "task", "").startswith("AdroitHand")
            else env.cameras[0]
        )
        before = d.qpos.copy()
        frame = env.render(camera, 192)
        np.testing.assert_array_equal(before, d.qpos)
        if frame.shape != (192, 192, 3) or frame.std() < 1:
            raise ValueError("Invalid image")
        Image.fromarray(frame).save(output)
        row.update(camera=camera, rgb_std=round(float(frame.std()), 2))
    return row


def check(args):
    suite, task, seed, n, folder, repair = args
    row = {"suite": suite, "task": task, "seed": seed, "mujoco": mj.__version__}
    try:
        with native_tasks.make(suite, task) as e:
            if repair:
                e.repair_clearance = True
            a = rollout(e, seed, n, folder / (task + ".png"))
            row.update(a)
        with native_tasks.make(suite, task) as e:
            if repair:
                e.repair_clearance = True
                row["repair_clearance"] = True
            b = rollout(e, seed, n)
        row.update(
            same_initial=a["initial"] == b["initial"],
            same_trajectory=a["trajectory"] == b["trajectory"],
        )
    except Exception as exc:  # noqa: BLE001 - keep failing tasks in the denominator
        traceback.print_exc()
        row.update(error=type(exc).__name__ + ": " + str(exc))
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=native_tasks.SUITES)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--repair-clearance", action="store_true")
    args = p.parse_args()
    if args.repair_clearance and args.suite != "robosuite":
        p.error("robosuite only")
    if args.steps < 1:
        p.error("Expected positive steps")
    folder = args.out.parent / (
        "images-clearance" if args.repair_clearance else "images"
    )
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.suite, t, args.seed, args.steps, folder, args.repair_clearance)
        for t in native_tasks.names(args.suite)
    ]
    failed = False
    with (
        ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
        args.out.open("w") as out,
    ):
        for row in pool.map(check, jobs):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            failed |= not row.get("same_trajectory")
    if failed:
        raise SystemExit(1)
