"""Audit reset_v3 against the published canonical and Pro first starts."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from emb.variants import catalogue
from physics.fair_libero import variant_rows
from physics.libero_demo import pose_hash, release_models
from physics.libero_seat_check import check


def audit(job):
    suite, index = job
    with Libero(suite, index, benchmark=True, reset_v3=True) as e:
        result = check(e)
        result.update(
            v3=e.clearance["reset_v3"],
            failed_initial_v3=e.clearance["strict"]["initial_failed"],
            site_frame_mm=e.clearance.get("site_frame_mm", {}),
            stack_translation=e.clearance.get("stack_translation", {}),
            correction_xy_mm=e.clearance["strict"]["correction_xy_mm"],
        )
    del e
    release_models()
    return {"suite": suite, "task": index, "episode": 0, "result": result}


def all_tasks(family):
    if family == "libero":
        yield from variant_rows(family)
    elif family == "pro":
        for suite, items in sorted(catalogue(family).items()):
            for i in range(len(items)):
                yield suite, i
    else:
        raise ValueError(family)


def summarize(suite, index, records):
    """Keep all 50 starts, including rejected and duplicate poses."""
    if list(records) != list(range(50)):
        raise ValueError("Expected all 50 episode IDs exactly once, in order")
    poses = [x[0] for x in records.values()]
    rejected = {str(i): x[1] for i, x in records.items() if x[1]}
    literal = [i for i, x in records.items() if x[2]]
    digest = hashlib.sha256(
        json.dumps(list(records.values()), separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "suite": suite,
        "task": index,
        "requested": len(records),
        "accepted": len(records) - len(rejected),
        "unique_accepted": len({x[0] for x in records.values() if not x[1]}),
        "literal_failed_episodes": literal,
        "rejected": rejected,
        "episode_zero_sha256": poses[0],
        "records_sha256": digest,
    }


def scan(job):
    suite, index, mode = job
    records = {}
    with Libero(suite, index, benchmark=True, **{mode: True}) as e:
        if e.states is not None and len(e.states) < 50:
            raise RuntimeError(
                f"{suite}/{index} has only {len(e.states)} published states"
            )
        for episode in range(50):
            try:
                e.reset(episode)
                reasons = ""
            except ClearanceRejected as exc:
                reasons = str(exc)
            raw = e.clearance["strict"]["literal_initial_failed"]
            records[episode] = [pose_hash(e), reasons, raw]
    del e
    release_models()
    return summarize(suite, index, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "pro"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--scan",
        choices=["support_v2", "reset_v3"],
        help="Scan all 50 layouts per task, with no steps. Defaults to a 10-step neutral check on episode 0.",
    )
    p.add_argument(
        "--panel",
        choices=["first", "all", "env"],
        default=None,
        help="Select task set. For --scan the default is all tasks.",
    )
    p.add_argument(
        "--rejected-in",
        type=Path,
        help="Restrict to tasks with at least one rejection in a prior --scan JSONL.",
    )
    args = p.parse_args()
    if args.panel is None:
        args.panel = "all" if args.scan else "first"
    pairs = list(
        variant_rows(args.family) if args.panel == "first" else all_tasks(args.family)
    )
    if args.panel == "env":
        if args.family != "pro":
            p.error("Generated environments are specific to Pro")
        pairs = [job for job in pairs if job[0].endswith("_env")]
    if args.rejected_in:
        rows = map(json.loads, args.rejected_in.read_text().splitlines())
        rejected = {(r["suite"], r["task"]) for r in rows if r["rejected"]}
        pairs = [job for job in pairs if job in rejected]
        if not pairs:
            p.error("No rejected tasks in this selection")
    if args.scan:
        jobs = [(*job, args.scan) for job in pairs]
        fn = scan
    else:
        jobs = pairs
        fn = audit
    with get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap(fn, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)
