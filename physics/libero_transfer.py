"""Open-loop transfer from each same-index demonstration to repaired released layouts."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero

from .libero_clearance import jobs
from .libero_demo import task_map


def transfer(job):
    suite, index, eps, root, path, profile = job
    out = []
    with Libero(suite, index, physics=profile, repair_clearance=True) as e:
        for ep in eps:
            e.reset(ep)
            with np.load(
                root / "traces" / path / f"{ep}.npz", allow_pickle=False
            ) as trace:
                actions = trace["actions"]
            peak = deepest(e).get("depth_mm", 0.0)
            initial = bool(e.env.check_success())
            first = None
            warning = False
            for action in actions:
                _, _, done, _, _ = e.step(action)
                if done and first is None:
                    first = e.steps
                peak = max(peak, deepest(e).get("depth_mm", 0.0))
                if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
                    warning = True
                    break
            out.append(
                {
                    "suite": suite,
                    "task": index,
                    "episode": ep,
                    "profile": profile,
                    "source": path,
                    "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                    "steps": e.steps,
                    "n": len(actions),
                    "initial": initial,
                    "first": first,
                    "final": done and not warning,
                    "peak_mm": round(peak, 4),
                    "warning": warning,
                    "arm": bool(e.clearance.get("arm_rad")),
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--profile", choices=["baseline", "reference"], default="baseline")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    matching = {key: s for s, lst in task_map(a.family, True).items() for key in lst}
    batch = []
    for s, t, _, _, profile, cases in jobs(a.family):
        if profile == a.profile:
            for i in range(0, len(cases), 8):
                batch.append(
                    (s, t, sorted(cases)[i : i + 8], a.cache, matching[s, t], profile)
                )
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for rows in pool.imap_unordered(transfer, batch):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), flush=True)
