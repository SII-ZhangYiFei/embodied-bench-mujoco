"""Check upstream goal-observable Meta-World v3 policies and success flags."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from emb.metaworld import make, names
from emb.metaworld_setup import VERSION


def pair_names(model, contact):
    return [
        model.geom(g).name or model.body(model.geom_bodyid[g]).name or f"geom_{g}"
        for g in contact.geom
    ]


def rollout(task, episode, size, max_speed=None, repair=False):
    result = {
        "task": task,
        "episode": episode,
        "metaworld": VERSION,
        "mujoco": mujoco.__version__,
        "size": size,
        "max_target_m_s": max_speed,
    }
    with make(task, max_speed=max_speed, repair=repair) as env:
        obs = env.reset(episode)
        if repair:
            result.update(repair=env.changes[0], max_target_m_s=env._speed)
        result["initial_observation_sha256"] = hashlib.sha256(obs.tobytes()).hexdigest()
        result["sample_sha256"] = hashlib.sha256(
            env.env._last_rand_vec.tobytes()
        ).hexdigest()
        peak = 0.0
        force_step = 0
        force_pair = []
        pair = []
        peak_step = 0
        wrench = np.zeros(6)
        loaded = force = 0.0
        for _ in range(env.horizon):
            a = env.scripted_action(obs)
            obs, reward, terminated, truncated, info = env.step(a)
            d = env.data
            if (
                not np.isfinite(np.r_[obs, reward, d.qpos, d.qvel, d.qacc]).all()
                or d.warning.number.any()
                or env.env._did_see_sim_exception
            ):
                raise RuntimeError(
                    f"Nonfinite state or solver warning in {task} step {env.steps}"
                )
            for index, c in enumerate(d.contact):
                if c.efc_address < 0:
                    continue
                mujoco.mj_contactForce(env.model, d, index, wrench)
                if wrench[0] > force:
                    force = float(wrench[0])
                    force_step = env.steps
                    force_pair = pair_names(env.model, c)
                if wrench[0] > 0.01:
                    loaded = max(loaded, float(-c.dist))
                if -c.dist > peak:
                    peak = float(-c.dist)
                    pair = pair_names(env.model, c)
                    peak_step = env.steps
            if info["success"] or terminated or truncated:
                break
        if size:
            for camera in env.cameras:
                image = env.render(camera, size)
                if image.shape != (size, size, 3) or not np.ptp(image):
                    raise RuntimeError(f"Invalid {camera} in {task}")
        return dict(
            result,
            success=info["success"],
            steps=env.steps,
            truncated=bool(truncated),
            peak_depth_mm=round(peak * 1000, 4),
            peak_pair=pair,
            peak_contact_N=round(force, 4),
            force_step=force_step,
            force_pair=force_pair,
            loaded_depth_mm=round(loaded * 1000, 4),
            peak_step=peak_step,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/metaworld.jsonl"))
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--first-episode", type=int, default=0)
    p.add_argument(
        "--size",
        type=int,
        default=64,
        help="Check three views on the first episode, 0 disables",
    )
    p.add_argument(
        "--max-speed",
        type=float,
        help="Limit mocap target displacement per control step, specified in m/s",
    )
    p.add_argument("--repair", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.workers < 1 or args.size < 0 or args.episodes < 1 or args.first_episode < 0:
        p.error("Expected nonnegative size and positive episode count")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    jobs = [
        (
            t,
            seed + args.first_episode,
            args.size if seed == 0 else 0,
            args.max_speed,
            args.repair,
        )
        for t in args.tasks or names()
        for seed in range(args.episodes)
    ]
    if args.workers == 1:
        rows = [rollout(*job) for job in jobs]
    else:
        with get_context("spawn").Pool(args.workers) as pool:
            rows = pool.starmap(rollout, jobs, chunksize=2)
    args.out.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    print(
        f"{sum(r['success'] for r in rows)}/{len(rows)} reached the upstream success condition"
    )
