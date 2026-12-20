"""Check every available challenge reset for the reduced spatial models."""

import argparse
import json
from multiprocessing import get_context

import numpy as np

from emb.behavior_rigid import make, tasks
from emb.diagnostics import deepest


def inspect(job):
    name, profile = job
    with make(name, physics=profile) as e:
        record = {
            "task": name,
            "profile": profile,
            "states": len(e.paths),
            "over_5mm": [],
            "initial_success": [],
            "solver_errors": [],
            "worst": {},
        }
        for ep in e.paths:
            e.reset(ep)
            c = deepest(e)
            if c.get("depth_mm", 0) > 5:
                record["over_5mm"].append(ep)
            if c.get("depth_mm", 0) > record["worst"].get("depth_mm", 0):
                record["worst"] = {**c, "episode": ep}
            if e.outcome()[2]:
                record["initial_success"].append(ep)
            e.step(e.neutral)
            if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
                record["solver_errors"].append(ep)
        return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=8) as pool:
        for row in pool.imap_unordered(
            inspect, [(n, m) for n in tasks() for m in ("baseline", "reference")]
        ):
            print(json.dumps(row), flush=True)
