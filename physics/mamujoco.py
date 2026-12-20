"""Compare global actuator replay and decentralized MaMuJoCo replay on CPU."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from emb.diagnostics import deepest
from emb.mamujoco import make, names


def _rollout(task, seed, actions, *, local, frames=None):
    with make(task) as env:
        obs = env.reset(seed)
        digest = hashlib.sha256()
        reward_sum = 0.0
        peak = {}
        for agent in env.agents:
            if not env.env.observation_space(agent).contains(obs[agent]):
                raise ValueError(f"Invalid initial observation for {task} {agent}")

        def record(obs):
            nonlocal peak
            for v in [env.data.qpos, env.data.qvel, *obs.values()]:
                if not np.isfinite(v).all():
                    raise ValueError(f"Non-finite observation in {task}")
                digest.update(v.tobytes())
            contact = deepest(env)
            if contact.get("depth_mm", 0) > peak.get("depth_mm", 0):
                peak = contact

        record(obs)
        reset_depth_mm = peak.get("depth_mm", 0)
        for a in actions:
            if local:
                parts = env.split(a)
                np.testing.assert_array_equal(env.join(parts), a)
                a = parts
            obs, reward, done, trunc, info = env.step(a)
            if not np.isfinite(reward) or set(info["agent_rewards"].values()) != {
                reward
            }:
                raise ValueError("Expected a shared finite reward")
            reward_sum += reward
            digest.update(np.asarray([reward, done, trunc], np.float64).tobytes())
            record(obs)
            if done or trunc:
                break
        report = {
            "seed": seed,
            "steps": env.steps,
            "return": float(reward_sum),
            "terminated": done,
            "truncated": trunc,
            "reset_depth_mm": round(reset_depth_mm, 5),
            "sampled_max_depth_mm": round(peak.get("depth_mm", 0), 5),
            "peak_contact": peak,
            "trajectory_sha256": digest.hexdigest(),
        }
        if frames:
            from OpenGL import GL
            from PIL import Image

            before = env.data.qpos.copy()
            image = env.render(size=192)
            np.testing.assert_array_equal(before, env.data.qpos)
            if image.shape != (192, 192, 3) or image.std() < 1:
                raise ValueError(f"Invalid RGB image in {task}")
            frames.mkdir(exist_ok=True, parents=True)
            Image.fromarray(image).save(frames / f"{task}.png")
            report["rgb_std"] = round(float(image.std()), 2)
            report["renderer"] = GL.glGetString(GL.GL_RENDERER).decode()
        meta = {"task": task, "observation_dims": [v.size for v in obs.values()]}
        meta["actuators"] = {
            a: [int(n.act_ids) for n in part]
            for a, part in zip(env.agents, env.env.agent_action_partitions, strict=True)
        }
    return meta, report


def run_case(task, seed, steps, frames=None):
    if steps <= 0:
        raise ValueError("Expected positive replay length")
    with make(task) as env:
        space = env.env.single_agent_env.action_space
        rng = np.random.default_rng(seed)
        actions = (
            rng.uniform(space.low, space.high, size=(steps, space.shape[0])) * 0.2
        ).astype(space.dtype)
    meta, report = _rollout(task, seed, actions, local=False, frames=frames)
    replica, local = _rollout(task, seed, actions, local=True)
    if meta != replica or any(report[k] != v for k, v in local.items()):
        raise ValueError(f"Replay mismatch for {task} seed {seed}")
    report["local_matches_global"] = True
    return meta, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/mamujoco/results.json")
    )
    parser.add_argument(
        "--frames", type=Path, default=Path("artifacts/mamujoco/frames")
    )
    args = parser.parse_args()
    cases = []
    for task in names():
        meta, first = run_case(task, 0, 32, args.frames)
        second_meta, second = run_case(task, 7, 32)
        if meta != second_meta:
            raise ValueError("Factorization changed across resets")
        cases.append({**meta, "trials": [first, second]})
    envs = ("mujoco", "gymnasium", "gymnasium-robotics", "pettingzoo", "numpy")
    report = {"versions": {k: version(k) for k in envs}, "cases": cases}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(cases)} configurations checked")


if __name__ == "__main__":
    main()
