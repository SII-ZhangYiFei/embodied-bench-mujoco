"""Counterfactual PRO endpoint occupancy at reset, before an agent can disturb the scene."""

import argparse
import json
from multiprocessing import get_context

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from emb.pro import check_destination, vec
from physics.libero_demo import pose_hash, release_models
from physics.scale_panel import sizes


def scan(pair):
    s, t = pair
    out = {
        "suite": s,
        "task": t,
        "requested": 50,
        "rejected": {},
        "blocked": {},
        "depth_mm": [],
    }
    with Libero(s, t, benchmark=True, reset_v3=True, hardware_control=True) as e:
        c = e.cfg["runtime_move"]
        obj = c["object"][0]
        delta = vec(c, "delta_xy")
        out.update(target=obj, delta_xy_m=delta.tolist())
        for i in range(50):
            try:
                e.reset(i)
            except ClearanceRejected as err:
                out["rejected"][str(i)] = str(err)
                out["depth_mm"].append(None)
                continue
            before = pose_hash(e)
            if i == 0:
                out["episode_zero_sha256"] = before
            try:
                check_destination(e, obj, delta)
            except ClearanceRejected:
                out["blocked"][str(i)] = e.runtime_move_check["bodies"]
            if pose_hash(e) != before or e.moved or e.steps:
                raise RuntimeError("Destination test mutated state")
            out["depth_mm"].append(e.runtime_move_check["depth_mm"])
    del e
    release_models()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    jobs = [
        (s, t)
        for s, n in sizes().items()
        if s.startswith("pro_") and s.endswith("_03")
        for t in range(n)
    ]
    with get_context("spawn").Pool(args.workers) as workers:
        for r in workers.imap(scan, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)
