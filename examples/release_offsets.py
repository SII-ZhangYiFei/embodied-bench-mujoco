"""Seeded near-snag command perturbations on the fixed X5 layout."""

import argparse
import csv
from pathlib import Path

import numpy as np

from examples.dual_fold import read_plan

PLAN = Path(__file__).resolve().parents[1] / "docs/physics/fabric/sewn/counter.csv"


def perturb(actions, seed):
    """Smooth offsets to the two base and wrist angles, never to the jaws."""
    if actions.shape != (446, 14):
        raise ValueError("Expected 446 commands from the sewn counterexample")
    offsets = np.random.default_rng(seed).uniform(-0.75, 0.75, 4)
    frame = np.arange(len(actions))
    u = np.clip(np.minimum((frame - 369) / 8, (397 - frame) / 8), 0, 1)
    result = actions.copy()
    result[:, [0, 4, 7, 11]] += (u * u * (3 - 2 * u))[:, None] * np.deg2rad(offsets)
    return result, offsets


def write_plan(out, seed):
    if out.resolve() == PLAN.resolve():
        raise ValueError("Keep the original input separate")
    stages, actions = read_plan(PLAN)
    result, offsets = perturb(actions, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PLAN.open() as f, out.open("w", newline="") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(next(csv.reader(f)))
        for name, command in zip(stages, result, strict=True):
            w.writerow([name, *command])
    return offsets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(write_plan(args.out, args.seed))
