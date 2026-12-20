"""Paired contact experiment on published starts previously flagged during transfer."""

import argparse
import gzip
import hashlib
import json
import multiprocessing
from itertools import groupby
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected


def replay(e, record, cache):
    s = record["transfer"]
    if Path(s["source"]).is_absolute() or ".." in Path(s["source"]).parts:
        raise ValueError("Invalid trace path")
    ep = record["episode"]
    e.reset(ep)
    d, m = e.data, e.model
    start = hashlib.sha256(
        b"".join(
            x.tobytes()
            for x in (
                d.qpos,
                d.qvel,
                m.body_pos,
                m.body_quat,
                d.ctrl,
                d.act,
                d.mocap_pos,
                d.mocap_quat,
            )
        )
    ).hexdigest()
    with np.load(
        cache / "traces" / s["source"] / f"{ep}.npz", allow_pickle=False
    ) as src:
        actions = src["actions"]
    if hashlib.sha256(actions.tobytes()).hexdigest() != s["action_sha256"]:
        raise ValueError("Changed demonstration")
    audit = ContactAudit(m, d)
    first = None
    rejected = None
    ok = False
    with audit.observe():
        for action in actions:
            try:
                _, _, ok, _, _ = e.step(action)
            except ClearanceRejected:
                if not e.runtime_move_check:
                    raise
                rejected = e.runtime_move_check
                ok = False
                break
            if ok and first is None:
                first = e.steps
    if audit.samples != 25 * e.steps or (not rejected and e.steps != s["n"]):
        raise RuntimeError("Missed steps")
    return {
        "start": start,
        "rejected": rejected,
        "guard": e.contact_report,
        "samples": audit.samples,
        "peaks": audit.peaks,
        "above": audit.exceed,
        "first": first,
        "final": bool(ok),
    }


def batch(job):
    cache, rows, baseline, light_grasp, ungated = job
    light_grasp = light_grasp or ungated
    mode = "baseline" if baseline else "light_grasp" if light_grasp else "guarded"
    suite, task = rows[0]["suite"], rows[0]["task"]
    results = [
        {
            "suite": suite,
            "task": task,
            "episode": r["episode"],
            "steps": r["transfer"]["n"],
            "action_sha256": r["transfer"]["action_sha256"],
            "accepted": r["accepted"],
        }
        for r in rows
    ]
    with Libero(
        suite,
        task,
        repair_clearance=True,
        contact_guard=not baseline,
        light_grasp=light_grasp,
    ) as e:
        if light_grasp:
            e._guard.require_close = not ungated
        for row, item in zip(rows, results, strict=True):
            if light_grasp:
                item["scope"] = "ungated" if ungated else "close"
            item[mode] = replay(e, row, cache)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--source",
        type=Path,
        default=Path("docs/physics/libero-support/reachability.jsonl.gz"),
    )

    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument(
        "--light-grasp", action="store_true", help="Audit low-load finger approaches"
    )
    profiles.add_argument(
        "--ungated",
        action="store_true",
        help="Diagnostic relaxation even when not closing",
    )
    profiles.add_argument(
        "--baseline", action="store_true", help="Audit without the guard for comparison"
    )
    args = p.parse_args()
    jobs = []
    with gzip.open(args.source, "rt") as f:
        items = [
            r
            for r in map(json.loads, f)
            if r["suite"].startswith(args.family + "_") and r["transfer"]["peak_mm"] > 5
        ]
    for _, group in groupby(items, key=lambda r: (r["suite"], r["task"])):
        cases = list(group)
        jobs.extend(
            (
                args.cache,
                cases[i : i + 3],
                args.baseline,
                args.light_grasp,
                args.ungated,
            )
            for i in range(0, len(cases), 3)
        )
    with multiprocessing.get_context("spawn").Pool(
        args.workers, maxtasksperchild=10
    ) as pool:
        for records in pool.imap_unordered(batch, jobs):
            for record in records:
                print(json.dumps(record, allow_nan=False), flush=True)
