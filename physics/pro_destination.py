"""Replay every PRO group 03 row from the residual set until the displacement check."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected


def examine(r, cache):
    s = r["transfer"]
    ep = r["episode"]
    with Libero(
        r["suite"], r["task"], repair_clearance=True, guard_runtime_move=True
    ) as e:
        e.reset(ep)
        with np.load(
            cache / "traces" / s["source"] / f"{ep}.npz", allow_pickle=False
        ) as src:
            actions = src["actions"]
        if hashlib.sha256(actions.tobytes()).hexdigest() != s["action_sha256"]:
            raise ValueError("Action mismatch")
        for action in actions:
            qpos = e.data.qpos.copy()
            t = e.data.time
            try:
                e.step(action)
            except ClearanceRejected:
                if e.moved or not np.array_equal(e.data.qpos, qpos) or e.data.time != t:
                    raise RuntimeError("Rejected move altered simulation") from None
                break
            if e.moved:
                break
        return {
            "suite": r["suite"],
            "task": r["task"],
            "episode": ep,
            "applied": e.moved,
            "steps": e.steps,
            "check": e.runtime_move_check,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    with gzip.open("docs/physics/libero-support/reachability.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["suite"].startswith("pro_") and row["suite"].endswith("_03"):
                print(json.dumps(examine(row, args.cache)), flush=True)
