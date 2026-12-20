"""Measure optional ground clearance for the lying HumanoidStandup start."""

import argparse
import json
from pathlib import Path

import numpy as np

from emb.diagnostics import deepest
from emb.mamujoco import floor_depth_m, make


def measure(env, seed):
    env.reset(seed)
    pose = env.data.qpos.copy()
    velocity = env.data.qvel.copy()
    initial = floor_depth_m(env) * 1000
    overall = deepest(env).get("depth_mm", 0)
    after = []
    for _ in range(32):
        _, reward, term, trunc, _ = env.step(env.neutral)
        if not np.isfinite(reward):
            raise ValueError("Non-finite reward")
        after.append(floor_depth_m(env) * 1000)
        if term or trunc:
            break
    return (
        pose,
        velocity,
        {
            "lift_mm": round(env.reset_lift_m * 1000, 5),
            "initial_ground_mm": round(initial, 5),
            "initial_any_pair_mm": round(overall, 5),
            "max_ground_after_step_mm": round(max(after), 5),
            "steps": env.steps,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/mamujoco/reset.json")
    )
    args = parser.parse_args()
    task = "HumanoidStandup-9+8"
    rows = []
    with make(task) as original, make(task, lift_reset=True) as lifted:
        for seed in range(32):
            q0, v0, a = measure(original, seed)
            q1, v1, b = measure(lifted, seed)
            q0[2] += lifted.reset_lift_m
            np.testing.assert_array_equal(q0, q1)
            np.testing.assert_array_equal(v0, v1)
            rows.append({"seed": seed, "baseline": a, "raised": b})
    report = {"task": task, "policy": "neutral", "trials": rows}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode in ["baseline", "raised"]:
        print(mode, {k: max(r[mode][k] for r in rows) for k in rows[0][mode]})


if __name__ == "__main__":
    main()
