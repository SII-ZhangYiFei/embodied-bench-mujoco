"""Two selected development examples for the X5 left sleeve placement error."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emb.control import X5_MAX, X5_MIN, X5_SPEED
from examples.adult_fold import placed
from examples.fold_transfer import transfer
from physics.dojo_servo_jersey import trial
from physics.fold_scale import housing_context


def reach(seed):
    phases, q = transfer(seed, "loft")
    before = (162.0, 60.0, 50.0, 0.68, 0.0, 0.4)
    after = (192.0, 60.0, 50.0, 0.68, 0.0, 0.4)
    delta = (placed(after, -1, seed) - placed(before, -1, seed))[:6]
    t = np.interp(np.arange(len(q)), [101, 119, 130, 145], [0.0, 1.0, 1.0, 0.0])
    gain = t * t * (3.0 - 2.0 * t)
    q[:, :6] += gain[:, None] * delta
    if (
        np.any(q[:, :6] < X5_MIN)
        or np.any(q[:, :6] > X5_MAX)
        or not np.isfinite(q).all()
        or np.any(np.abs(np.diff(q[:, :6], axis=0)) * 25 > X5_SPEED + 1e-10)
    ):
        raise ValueError("Left sleeve target outside the X5 envelope")
    return phases, q


def write(root, seed):
    phases, q = reach(seed)
    folder = root / "sleeve" / "plans" / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    plan = folder / "fold.csv"
    with plan.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["phase"]
            + [
                f"{side}_{k}"
                for side in ("left", "right")
                for k in ("q1", "q2", "q3", "q4", "q5", "q6", "open")
            ]
        )
        writer.writerows([p, *row] for p, row in zip(phases, q, strict=True))
    np.save(folder / "fold.npy", q)
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=(1, 6))
    a = p.parse_args()
    plan = write(a.root, a.seed)
    with housing_context():
        result = trial(
            plan, a.root / "sleeve" / str(a.seed) / "fold", a.seed, hardware=True
        )
    print(json.dumps(result, allow_nan=False))
