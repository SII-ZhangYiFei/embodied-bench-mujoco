"""Compare upstream first-hit success to the end of the same closed-loop episode."""

import argparse
import json
from pathlib import Path

import numpy as np

from emb.metaworld import make, names


def run(task, episode):
    with make(task) as env:
        obs = env.reset(episode)
        hits = []
        for _ in range(env.horizon):
            obs, reward, terminated, truncated, info = env.step(
                env.scripted_action(obs)
            )
            if (
                env.data.warning.number.any()
                or not np.isfinite(reward)
                or not np.isfinite(obs).all()
                or env.env._did_see_sim_exception
            ):
                raise RuntimeError((task, episode, env.steps))
            if info["success"]:
                hits.append(env.steps)
            if terminated or truncated:
                break
        return {
            "task": task,
            "episode": episode,
            "steps": env.steps,
            "first_success_step": hits[0] if hits else None,
            "last_success_step": hits[-1] if hits else None,
            "successful_steps": len(hits),
            "ever_success": bool(hits),
            "final_success": info["success"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for task in names():
            for i in range(args.episodes):
                print(json.dumps(run(task, i)), file=out, flush=True)
