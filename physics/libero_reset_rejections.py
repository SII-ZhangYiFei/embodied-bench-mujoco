"""Inspect reset_v3 refusals of previously accepted support_v2 episodes."""

import argparse
import json
from pathlib import Path

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from physics.libero_demo import pose_hash, release_models


def read(path):
    return {
        (r["suite"], r["task"]): r
        for r in map(json.loads, path.read_text().splitlines())
    }


def compare(suite, task, episodes):
    records = {}
    for mode in ("support_v2", "reset_v3"):
        with Libero(suite, task, benchmark=True, **{mode: True}) as env:
            for ep in episodes:
                reason = ""
                try:
                    env.reset(ep)
                except ClearanceRejected as exc:
                    reason = str(exc)
                if bool(reason) != (mode == "reset_v3"):
                    raise RuntimeError(f"Unexpected decision on {suite}/{task}/{ep}")
                rec = records.setdefault(
                    ep, {"suite": suite, "task": task, "episode": ep}
                )
                rec[mode] = {
                    "pose": pose_hash(env),
                    "literal": env.clearance["strict"]["literal_initial_failed"],
                    "failed": env.clearance["strict"]["initial_failed"],
                    "depth_mm": env.clearance["strict"]["depth_mm"],
                    "refused": reason,
                }
                if mode == "reset_v3":
                    rec.update(env.clearance["reset_v3"])
        del env
        release_models()
    return records.values()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3", type=Path)
    parser.add_argument("v2", type=Path)
    args = parser.parse_args()
    v3 = read(args.v3)
    for (suite, task), old in read(args.v2).items():
        new = v3[suite, task]
        eps = sorted(map(int, set(new["rejected"]) - set(old["rejected"])))
        if eps:
            for row in compare(suite, task, eps):
                print(json.dumps(row, allow_nan=False), flush=True)
