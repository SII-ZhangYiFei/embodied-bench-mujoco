"""Isolated Meta-World fixture comparison including the disclosed stress cases."""

import argparse
import json
import multiprocessing
from pathlib import Path

from emb import mw_panel as mw

STRESS = (
    "door-lock-v3",
    "drawer-open-v3",
    "lever-pull-v3",
    "pick-place-v3",
    "shelf-place-v3",
    "soccer-v3",
    "stick-pull-v3",
    "window-close-v3",
    "window-open-v3",
)
FRESH = tuple(range(930101, 930105))


def jobs():
    for split, tasks, seeds in (
        ("stress", STRESS, range(713501, 713509)),
        ("fresh", mw.tasks(), FRESH),
    ):
        for profile in ("cushioned", "fixture"):
            for task in tasks:
                for seed in seeds:
                    yield task, seed, "upstream", "state", split, profile
    for split in ("train", "validation", "test", "transfer"):
        for task in mw.tasks():
            for seed in mw.SEEDS[split]:
                yield task, seed, "upstream", "state", split, "fixture"


def run(job):
    row = mw.run(job, details=True)
    contacts = row.pop("contacts")
    if row["split"] in ("stress", "fresh") or row["task"] in STRESS:
        row["entry"] = contacts["entry_contact"]
        row["peaks"] = contacts["peaks"]
        row["samples_above"] = contacts["samples_above"]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with (
        multiprocessing.get_context("spawn").Pool(args.workers) as pool,
        args.out.open("x") as f,
    ):
        for row in pool.imap(run, jobs()):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
