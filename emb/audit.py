"""One reset and a short rollout per task. Run as a module in a fresh process."""

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np


def check(job):
    suite, index, steps, size, episode = job
    try:
        if suite == "robodojo":
            from .dojo import RoboDojo

            env = RoboDojo(index)
        else:
            from .libero import Libero

            env = Libero(suite, index)
        with env:
            env.reset(episode)
            for _ in range(steps):
                _, r, done, trunc, _ = env.step(env.neutral)
                if (
                    not np.isfinite(r)
                    or not np.isfinite(env.data.qpos).all()
                    or not np.isfinite(env.data.qvel).all()
                ):
                    raise ArithmeticError("non-finite state")
                if done or trunc:
                    raise ValueError("unexpected early termination")
            frames = {}
            if size:
                for name in env.cameras:
                    frame = env.render(name, size)
                    if frame.shape != (size, size, 3) or frame.std() < 1:
                        raise ValueError(f"invalid camera {name}")
                    frames[name] = round(float(frame.std()), 2)
            return {
                "suite": suite,
                "task": index,
                "episode": episode,
                "steps": steps,
                "frame_std": frames,
                "ok": True,
            }
    except Exception:  # noqa: BLE001 - record per-task failures and continue
        return {
            "suite": suite,
            "task": index,
            "episode": episode,
            "ok": False,
            "error": traceback.format_exc(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=["libero", "robodojo"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--all-layouts",
        action="store_true",
        help="RoboDojo: check all released layout files",
    )
    parser.add_argument("--size", type=int, default=96)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.benchmark == "libero":
        from .libero import suites

        jobs = [
            (s, i, args.steps, args.size, 0)
            for s, tasks in suites().items()
            for i in range(len(tasks))
        ]
    else:
        from .assets import TASKS, layout_count

        jobs = [
            ("robodojo", task, args.steps, args.size, i)
            for task in TASKS
            for i in range((layout_count(task)) if args.all_layouts else 1)
        ]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = []
        for row in pool.map(check, jobs):
            print(json.dumps(row), flush=True)
            results.append(row)
    return int(any(not r["ok"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
