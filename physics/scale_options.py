"""Check alternatives at reset. No simulation steps or policy scoring."""

import argparse
import json
from multiprocessing import get_context

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from emb.pro import check_destination, vec
from emb.pro_adjust import alternative, landing
from physics.libero_demo import pose_hash, release_models
from physics.scale_panel import sizes


def scan(pair):
    s, t = pair
    out = {"suite": s, "task": t, "requested": 50, "blocked": {}}
    with Libero(
        s,
        t,
        benchmark=True,
        reset_v3=True,
        hardware_control=True,
        guard_runtime_move=True,
    ) as e:
        c = e.cfg["runtime_move"]
        for i in range(50):
            e.reset(i)
            before = pose_hash(e)
            try:
                check_destination(e, c["object"][0], vec(c, "delta_xy"))
            except ClearanceRejected:
                a, b, h = alternative(e, False), alternative(e, True), landing(e)
                out["blocked"][str(i)] = {
                    "shortened_mm": a[1] if a else None,
                    "rotated_deg": b[1] if b else None,
                    "lift_mm": h[1] if h else None,
                }
            if (
                pose_hash(e) != before
                or e.moved
                or e.steps
                or e.cfg["runtime_move"] != c
            ):
                raise RuntimeError("Search mutated state")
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
