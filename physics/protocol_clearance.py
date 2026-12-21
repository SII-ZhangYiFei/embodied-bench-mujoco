"""Paired open-loop diagnostic on SmolVLA commands, with and without strict clearance."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from emb.scorecard import REFERENCE, read, references, roster, summarize
from physics.libero_demo import pose_hash


def trial(row, cmd, repair):
    with Libero(
        row["suite"],
        row["task"],
        benchmark=True,
        hardware_control=row["hardware"],
        repair_clearance=repair,
        strict_clearance=repair,
    ) as env:
        try:
            env.reset(row["episode"])
        except ClearanceRejected as exc:
            if not repair:
                raise
            return {"rejected": True, "success": False, "reason": str(exc)}
        initial = pose_hash(env)
        audit = ContactAudit(env.model, env.data)
        if env.env.check_success():
            raise ValueError("Passive initial success")
        first = None
        with audit.observe():
            for act in cmd:
                _, _, done, trunc, info = env.step(act)
                if info["success"]:
                    if env.steps <= 10:
                        raise ValueError("Passive success while settling")
                    first = env.steps
                if done or trunc:
                    break
        return {
            "rejected": False,
            "initial_sha256": initial,
            "steps": env.steps,
            "entry": audit.entry,
            "dynamic_depth": audit.peaks.get("depth_mm", {}),
            "success": first is not None,
            "first": first,
            "peak_depth_mm": audit.peak_depth_mm(),
            "pair_N": audit.peaks.get("pair_resultant_N", {}).get("value", 0),
            "samples": audit.samples,
        }


def run(job):
    r, root = job
    a = np.load(
        root / f"{r['suite']}-{r['task']}-{r['episode']}-{int(r['hardware'])}.npy",
        allow_pickle=False,
    )
    if (
        a.shape != (r["steps"], 7)
        or hashlib.sha256(a.tobytes()).hexdigest() != r["actions_sha256"]
    ):
        raise ValueError("Unverified command array")
    original = trial(r, a, False)
    if (
        any(
            original[k] != r[k]
            for k in ("initial_sha256", "steps", "samples", "peak_depth_mm", "pair_N")
        )
        or original["first"] != r["first_success_step"]
    ):
        raise ValueError("Different unmodified trajectory")
    return {
        **{k: r[k] for k in ("source", "episode", "hardware", "actions_sha256")},
        "original": original,
        "strict": trial(r, a, True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("applied", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rows = read(REFERENCE)
    subset = roster("test")
    selected = [r for r in rows if (r["suite"], r["task"], r["episode"]) in subset]
    summarize(selected, "test", references(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(run, [(r, args.applied) for r in selected]):
            print(json.dumps(out, allow_nan=False), flush=True)
