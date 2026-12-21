"""Paired diagnostic of initial_pose, before projection and after each repair.

Counterfactual resets only. Do not alter the original tasks or scoring.
"""

import argparse
import json
from multiprocessing import get_context

import numpy as np

from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected, failed_predicates
from emb.libero_regions import missing, regions
from physics.libero_demo import pose_hash, release_models
from physics.libero_reset_v3 import all_tasks, summarize


def disable_offset(e):
    # Copy the cached config. Keep the fixed-fixture restore and
    # all other initializer paths identical to the configured run.
    e.cfg = {
        **e.cfg,
        "initial_pose": {**e.cfg["initial_pose"], "delta_xy": ["0", "0"], "yaw": ["0"]},
    }


def raw(suite, index, enabled):
    """Toggle only initial_pose, and sample the target's deepest active contact."""
    rows = []
    with Libero(suite, index, benchmark=True) as e:
        config = e.cfg["initial_pose"]
        target = config["target"][0]
        if not enabled:
            disable_offset(e)
        m = e.model
        roots = m.body_rootid[m.geom_bodyid]
        b = m.body(target + "_main").id
        for ep in range(50):
            e.reset(ep)
            bad = missing(e, regions(e))
            contacts = [
                (float(-1000 * c.dist), m.body(int(other)).name)
                for c in e.data.contact
                if c.efc_address >= 0 and c.dist < 0 and b in roots[c.geom]
                for other in roots[c.geom]
                if other != b
            ]
            depth, other = max(contacts, default=(0.0, None))
            rows.append(
                (
                    bad,
                    depth,
                    other,
                    e.data.xpos[b, :2].copy(),
                    failed_predicates(e.env.env, "goal_state"),
                )
            )
    del e
    release_models()
    return config, rows


def corrected(suite, index, mode, original, *, zero=False):
    records = {}
    with Libero(suite, index, benchmark=True, **{mode: True}) as e:
        if zero:
            disable_offset(e)
        for ep in range(50):
            reasons = ""
            try:
                e.reset(ep)
            except ClearanceRejected as exc:
                reasons = str(exc)
            strict = e.clearance["strict"]
            if (
                original[ep][0] != strict["original_failed"]
                or original[ep][4] != strict["goal_failed_before"]
            ):
                raise RuntimeError(f"Unpaired reset {suite}/{index}/{ep}")
            records[ep] = [pose_hash(e), reasons, strict["literal_initial_failed"]]
    del e
    release_models()
    return summarize(suite, index, records)


def audit(job):
    suite, index = job
    config, before = raw(suite, index, False)
    _, original = raw(suite, index, True)
    delta = np.array(config["delta_xy"], float)
    if not all(
        np.allclose(b[3] - a[3], delta, atol=1e-7, rtol=0)
        for a, b in zip(before, original, strict=True)
    ):
        raise RuntimeError(f"Pose offset mismatch {suite}/{index}")
    baseline = corrected(suite, index, "support_v2", original)
    candidate = corrected(suite, index, "reset_v3", original)
    counterfactual = corrected(suite, index, "reset_v3", before, zero=True)
    goal_diff = [ep for ep in range(50) if before[ep][4] != original[ep][4]]
    failures = {}
    for key in candidate["rejected"]:
        ep = int(key)
        prev, prev_depth, _, _, _ = before[ep]
        bad, depth, other, _, _ = original[ep]
        failures[key] = {
            "before_missing": prev,
            "configured_missing": bad,
            "before_depth_mm": prev_depth,
            "configured_depth_mm": depth,
            "other": other,
        }
    return {
        "suite": suite,
        "task": index,
        "target": config["target"][0],
        "xy_mm": (1000 * delta).tolist(),
        "yaw_rad": float(config["yaw"][0]),
        "before_missing": sum(bool(x[0]) for x in before),
        "configured_missing": sum(bool(x[0]) for x in original),
        "before_above_5mm": sum(x[1] > 5 for x in before),
        "configured_above_5mm": sum(x[1] > 5 for x in original),
        "zero_goal_diff_episodes": goal_diff,
        "zero_v3_rejected": counterfactual["rejected"],
        "zero_v3_sha256": counterfactual["records_sha256"],
        "zero_v3_literal_failed_episodes": counterfactual["literal_failed_episodes"],
        "v2_rejected": list(baseline["rejected"]),
        "v3_sha256": candidate["records_sha256"],
        "v3_rejected": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        jobs = [job for job in all_tasks("pro") if job[0].endswith("_07")]
        for row in pool.imap(audit, jobs):
            print(json.dumps(row, allow_nan=False), flush=True)
