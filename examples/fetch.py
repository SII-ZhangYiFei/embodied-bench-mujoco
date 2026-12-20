"""Local feedback examples. Upstream success is checked at every step."""

import argparse
import json
from pathlib import Path

import numpy as np

from emb.gym_tasks import make

TASKS = ("FetchReach-v4", "FetchPush-v4", "FetchPickAndPlace-v4")


def feedback(task, obs, k):
    state = obs["observation"]
    hand = state[:3]
    goal = obs["desired_goal"]
    if task == "FetchReach-v4":
        return np.r_[np.clip(13 * (goal - hand), -1, 1), 0]
    block = state[3:6]
    if task == "FetchPickAndPlace-v4":
        # Approach, close above the table, lift vertically and travel above the goal.
        if k < 21:
            target = block + [0, 0, 0.094 if k < 8 else 0.008]
        elif k < 25:
            target = block + [0, 0, 0.065]
        elif k < 35:
            target = np.array([*goal[:2], max(goal[2], 0.56)])
        else:
            target = goal + [0, 0, 0.012]
        return np.r_[np.clip(12 * (target - hand), -1, 1), 1 if k < 15 else -1]
    if task != "FetchPush-v4":
        raise ValueError(task)
    v = goal - block
    v[2] = 0
    distance = np.linalg.norm(v)
    v /= distance + 1e-10
    if k < 9:
        target = block - 0.105 * v + [0, 0, 0.085]
    elif k < 15:
        target = block - 0.096 * v + [0, 0, 0.001]
    else:
        if distance < 0.035:
            return np.array([0.0, 0.0, 0.8, 0.0])
        target = goal - 0.046 * v + [0, 0, 0.002]
        move = 8 * (target - hand)
        speed = 0.145 if distance < 0.09 else 0.35
        move[:2] *= min(1, speed / max(0.15, np.linalg.norm(move[:2])))
        return np.r_[np.clip(move, -1, 1), 0]
    return np.r_[np.clip(10 * (target - hand), -0.68, 0.68), 0]


def run(task, episodes, folder):
    with make(task) as env:
        for ep in range(episodes):
            obs = env.reset(ep)
            actions = []
            first = None
            for k in range(env.horizon):
                action = feedback(task, obs, k)
                actions.append(action)
                obs, _, done, trunc, info = env.step(action)
                if first is None and info["success"]:
                    first = k + 1
                if done or trunc:
                    break
            np.save(folder / f"{task}-{ep}.npy", actions)
            yield {
                "task": task,
                "episode": ep,
                "steps": env.steps,
                "first_success": first,
                "final_success": info["success"],
                "distance_m": float(
                    np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])
                ),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("artifacts/fetch"))
    p.add_argument("--episodes", type=int, default=10)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "episodes.jsonl").open("w") as f:
        for task in TASKS:
            for row in run(task, args.episodes, args.out):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
