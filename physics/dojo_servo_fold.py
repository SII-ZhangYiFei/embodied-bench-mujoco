"""Compare the prior adult_ref plan with fixed arm/hand gains."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emb.dojo import RoboDojo
from examples.dual_fold import read_plan

from .random_fold_strain import EdgePeak


def trial(plan, hardware):
    _, actions = read_plan(plan)
    with RoboDojo(
        "fold_clothes",
        physics="reference",
        cloth="adult_ref",
        hardware_control=hardware,
    ) as e:
        e.reset(0)
        d = e.data
        peak = EdgePeak(e)
        depth = 0.0
        grip = 0.0

        def measure():
            nonlocal depth, grip
            peak.sample()
            depth = max(depth, float(-d.contact.dist.min(initial=0.0)))
            grip = max(grip, float(np.abs(d.actuator_force[[6, 7, 14, 15]]).max()))

        e.observer = measure
        for a in actions:
            _, _, success, _, _ = e.step(a)
            if not np.isfinite(d.qpos).all() or d.warning.number.any():
                raise RuntimeError("Solver warning")
        return {
            "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
            "hardware": hardware,
            "steps": e.steps,
            "success": bool(success),
            "score": float(e.score),
            "peak_slider_N": grip,
            "depth_mm": depth * 1000,
            "strain": peak.finish(d.time),
            "warnings": int(d.warning.number.sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--hardware", action="store_true")
    args = p.parse_args()
    print(json.dumps(trial(args.plan, args.hardware), allow_nan=False))
