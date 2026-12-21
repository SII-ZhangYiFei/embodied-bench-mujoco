"""Recheck protocol controls and reachability evidence on Meta-World."""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

from emb.native_tasks import names
from physics.native_control import run

SEEDS = (*range(18), *range(1301, 1307))


def jobs():
    for seed in SEEDS:
        for task in names("metaworld"):
            for hardware, repair in ((False, False), (True, False), (True, True)):
                yield ("metaworld", task, seed, hardware, repair, "scripted")
            if seed < 18:
                for policy in ("neutral", "random"):
                    yield ("metaworld", task, seed, False, False, policy)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with get_context("spawn").Pool(a.workers) as pool, a.path.open("w") as out:
        for row in pool.imap(run, jobs()):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
