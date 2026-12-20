"""One full trajectory per named dataset task at layout 0, never scored as aligned."""

import argparse
import json
from pathlib import Path

from emb.dojo import RoboDojo

from .dojo_demo import metadata, path, read, replay, sha


def trial(root, i, task, hardware=True):
    state, commands = read(root, i)
    with RoboDojo(task, physics="baseline", hardware_control=hardware) as env:
        r = {}
        replay(env, state, commands, r)
        return {
            "task": task,
            "episode": i,
            "sha256": sha(path(root, i)),
            "physics": "baseline",
            "control": "hardware" if hardware else "baseline",
            **{
                k: r[k]
                for k in (
                    "layout_sha256",
                    "steps",
                    "warnings",
                    "success_final",
                    "arm_rmse_rad",
                    "grip_rmse_frac",
                    "max_depth_m",
                    "support_failed",
                )
            },
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    for i, task in enumerate(metadata(args.root)[0]):
        if task != "dlc":
            print(
                json.dumps(
                    trial(args.root, i * 100, task, not args.baseline), allow_nan=False
                ),
                flush=True,
            )
