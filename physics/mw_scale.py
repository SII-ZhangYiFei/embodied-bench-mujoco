"""Paired Meta-World contact checks. Do not stop the upstream expert on first success."""

import argparse
import json
import multiprocessing
from pathlib import Path

from emb import mw_panel as mw
from physics.mw_fixture import FRESH, STRESS


def jobs(group):
    if group == "old":
        for split, tasks, seeds in [
            ("stress", STRESS, range(713501, 713509)),
            ("fresh", mw.tasks(), FRESH),
            *(
                (name, mw.tasks(), mw.SEEDS[name])
                for name in ("train", "validation", "test", "transfer")
            ),
        ]:
            for task in tasks:
                for seed in seeds:
                    yield task, seed, "upstream", "state", split, "tabletop"
    elif group == "probe":
        # New paired trials only for the two isolated tasks.
        for task, profiles in (
            ("pick-place-v3", ("fixture", "tabletop", "wood", "support")),
            ("coffee-button-v3", ("fixture", "support")),
        ):
            for seed in range(865301, 865401):
                for profile in profiles:
                    yield task, seed, "upstream", "state", "probe", profile
    elif group in ("support", "wood"):
        tasks = (
            ("pick-place-v3", "coffee-button-v3")
            if group == "support"
            else ("pick-place-v3",)
        )
        for job in jobs("old"):
            if job[0] in tasks:
                yield *job[:5], group
        for task in tasks:
            for seed in mw.SEEDS["random20"]:
                yield task, seed, "upstream", "state", "random20", group
    elif group in ("fixture", "tabletop", "original"):
        for task in mw.tasks():
            for seed in mw.SEEDS["random20"]:
                yield task, seed, "upstream", "state", "random20", group
    else:
        raise ValueError(group)


def trial(job):
    row = mw.run(job, details=True)
    a = row.pop("contacts")
    if (
        row["depth_mm"] > 5
        or max(row["point_N"], row["pair_N"]) > 500
        or row["task"] == "pick-place-v3"
    ):
        row.update(
            entry=a["entry_contact"], peaks=a["peaks"], samples_above=a["samples_above"]
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--groups",
        nargs="+",
        choices=("original", "fixture", "tabletop", "old", "wood", "support", "probe"),
        default=("original", "fixture", "tabletop", "old", "wood", "support", "probe"),
    )
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for group in args.groups:
            with (args.directory / (group + ".jsonl")).open("x") as f:
                for row in pool.imap(trial, jobs(group)):
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
