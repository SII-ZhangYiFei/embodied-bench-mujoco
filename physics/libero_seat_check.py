"""First-state audit across all base tasks and each Pro/Plus suite-category pair."""

import argparse
import json
from multiprocessing import get_context

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected, failed_predicates
from emb.libero_regions import missing, regions
from physics.fair_libero import variant_rows
from physics.libero_demo import pose_hash, release_models
from physics.libero_support_v2 import MODES


def check(env):
    rejected = None
    try:
        env.reset(0)
    except ClearanceRejected as exc:
        rejected = str(exc)
    e = env.env.env
    facts = failed_predicates(e, "goal_state")
    absent = missing(env, regions(env))
    m, d = env.model, env.data
    audit = ContactAudit(m, d)
    initial = pose_hash(env)
    success = bool(env.env.check_success())
    result = {
        "initial_sha256": initial,
        "failed_initial": absent,
        "literal_initial_failed": failed_predicates(e, "initial_state"),
        "pre_adjustment_failed": env.clearance.get("strict", {}).get(
            "pre_adjustment_failed"
        ),
        "failed_goal": facts,
        "initial_success": success,
        "rejected": rejected,
        "seat_mm": env.clearance.get("support_v2", {}).get("seat_mm", {}),
    }
    if rejected:
        audit._capture_entry()
        result.update(entry=audit.entry)
        return result
    before = d.qpos.copy()
    free = m.jnt_qposadr[m.jnt_type == mj.mjtJoint.mjJNT_FREE]
    motion = 0.0
    passive = False
    with audit.observe():
        for _ in range(10):
            *_, done, trunc, info = env.step(env.neutral)
            passive |= bool(info["success"])
            for q in free:
                motion = max(
                    motion, float(np.linalg.norm(before[q : q + 3] - d.qpos[q : q + 3]))
                )
            if done or trunc:
                break
    if audit.samples != 25 * env.steps:
        raise ValueError("Incomplete integration")
    result.update(
        entry=audit.entry,
        samples=audit.samples,
        passive=passive,
        peak_depth_mm=audit.peak_depth_mm(),
        dynamic_mm=audit.peaks.get("depth_mm", {}).get("value", 0.0),
        pair_N=audit.peaks.get("pair_resultant_N", {}).get("value", 0.0),
        max_displacement_mm=1000 * motion,
        warnings=int(d.warning.number.sum()),
    )
    return result


def run(job):
    suite, index = job
    out = {"suite": suite, "task": index, "episode": 0}
    for mode in MODES:
        with Libero(
            suite,
            index,
            benchmark=True,
            strict_clearance=mode == "strict",
            support_v2=mode == "support_v2",
        ) as e:
            out[mode] = check(e)
        del e
        release_models()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("libero", "pro", "plus"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap(run, list(variant_rows(args.family))):
            print(json.dumps(row, allow_nan=False), flush=True)
