"""Resume a CPU suite smoke test. One independent model per task and profile."""

import argparse
import gc
import json
import multiprocessing as mp
import signal
from collections import Counter
from pathlib import Path

import numpy as np

from emb.assets import TASKS, layout, layout_count
from emb.casa import Casa, kitchens
from emb.dojo import RoboDojo
from emb.libero import Libero, suites
from emb.variants import catalogue


def timeout(*args):
    raise TimeoutError("episode deadline exceeded")


def check(job):
    # robosuite retains large native models via Python reference cycles.
    gc.collect()
    suite, index, episode, profile, cat, steps, size = job
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    record = {
        "suite": suite,
        "index": index,
        "episode": episode,
        "profile": profile,
        "category": cat,
        "steps": steps,
        "size": size,
    }
    try:
        if suite == "behavior":
            from emb.behavior_rigid import make
        with (
            make(index, physics=profile)
            if suite == "behavior"
            else Casa(index, physics=profile)
            if suite == "robocasa"
            else RoboDojo(index, physics=profile)
            if suite == "robodojo"
            else Libero(suite, index, physics=profile)
        ) as e:
            e.reset(episode)
            m, d = e.model, e.data
            record["states"] = (
                len(e.states) if hasattr(e, "states") and e.states is not None else None
            )
            record["retained"] = [
                i["body"] for i in e.changes if i["basis"] == "retained"
            ]
            if any(
                np.any((m.body_mass[b] <= 0) & (m.body_inertia[b] > 0))
                for b in m.jnt_bodyid
            ):
                raise ValueError("invalid inertia")
            for _ in range(steps):
                _, _, success, _, _ = e.step(e.neutral)
                if (
                    not np.all(np.isfinite(np.r_[d.qpos, d.qvel, d.qacc]))
                    or d.warning.number.any()
                ):
                    raise ValueError("nonfinite state or solver warning")
            record.update(
                success=success,
                peak_speed=float(np.abs(d.qvel).max()),
                penetration_mm=float(max([0] + [-1000 * c.dist for c in d.contact])),
            )
            if size:
                for cam in e.cameras:
                    img = e.render(cam, size)
                    if (
                        img.shape != (size, size, 3)
                        or img.dtype != np.uint8
                        or np.ptp(img) == 0
                    ):
                        raise ValueError(f"invalid camera {cam}")
            record["ok"] = True
    except Exception as err:  # noqa: BLE001 - retain failures from each third-party loader
        record.update(ok=False, error=type(err).__name__ + ": " + str(err)[:320])
    finally:
        signal.alarm(0)
    return record


def jobs(args):
    if args.family == "libero":
        tasks = {k: list(v.values()) for k, v in suites().items()}
    elif args.family == "behavior":
        from emb.behavior_rigid import tasks as available

        tasks = {"behavior": available()}
    elif args.family == "robocasa":
        tasks = {"robocasa": kitchens()}
    elif args.family == "robodojo":
        tasks = {"robodojo": TASKS}
    else:
        tasks = catalogue(args.family)
    seen = set()
    for group, rows in tasks.items():
        for i, x in enumerate(rows):
            cat = getattr(x, "category", group)
            episodes = range(layout_count(x)) if group == "robodojo" else [0]
            for ep in episodes:
                if group == "robodojo" and not layout(x, ep).exists():
                    continue
                name = x if group in ("robodojo", "robocasa", "behavior") else i
                for profile in args.profiles:
                    key = group, cat, profile
                    if args.sample and key in seen:
                        continue
                    seen.add(key)
                    yield group, name, ep, profile, cat, args.steps, args.size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "family", choices=["libero", "pro", "plus", "robodojo", "robocasa", "behavior"]
    )
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--profiles", nargs="+", default=["baseline", "reference"])
    p.add_argument("--sample", action="store_true")
    p.add_argument(
        "--tasks", nargs="+", help="Only the listed RoboDojo or RoboCasa task names"
    )
    p.add_argument(
        "--skip",
        type=Path,
        nargs="*",
        default=[],
        help="Skip successful records from other shards",
    )
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Start of the deterministic task range before resuming",
    )
    a = p.parse_args()
    if a.steps < 1:
        p.error("positive steps required")

    def key(row):
        return tuple(
            row[x]
            for x in (
                "suite",
                "index",
                "episode",
                "profile",
                "category",
                "steps",
                "size",
            )
        )

    done = (
        {
            key(row)
            for row in map(json.loads, a.output.read_text().splitlines())
            if row["ok"]
        }
        if a.output.is_file()
        else set()
    )
    for path in a.skip:
        done.update(
            key(row)
            for row in map(json.loads, path.read_text().splitlines())
            if row["ok"]
        )
    queue = [j for j in jobs(a) if not a.tasks or j[1] in a.tasks]
    if a.reverse:
        queue.reverse()
    queue = queue[a.offset :]
    if a.limit is not None:
        queue = queue[: a.limit]
    queue = [j for j in queue if j not in done]
    counts = Counter()
    print(len(queue), "pending", flush=True)
    with (
        mp.get_context("spawn").Pool(a.workers, maxtasksperchild=16) as pool,
        a.output.open("a") as stream,
    ):
        for r in pool.imap_unordered(check, queue):
            print(json.dumps(r), file=stream, flush=True)
            counts[r["ok"]] += 1
    print(counts)


if __name__ == "__main__":
    main()
