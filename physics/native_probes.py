"""Paired, fixed-seed command probes. No expert policies or synthetic success."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.native_tasks import make, names


def run(job):
    suite, task, seed = job
    pair = []
    for hardware in (False, True):
        with make(suite, task, hardware_control=hardware) as e:
            e.reset(seed)
            m, d = e.model, e.data
            audit = ContactAudit(m, d)  # Preserve the legacy control-frame fields.
            integration = ContactAudit(m, d)
            rng = np.random.default_rng(seed)
            initial = hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
            total = 0.0
            speed = 0.0
            h = hashlib.sha256()
            ever = False
            with integration.observe():
                for i in range(e.horizon):
                    # Same upstream action per seed and step. Exercise slew
                    # and velocity limits. Composer has heterogeneous units.
                    if suite == "dmc":
                        spec = e.action_spec
                        act = rng.uniform(
                            spec.minimum, spec.maximum, spec.shape
                        ).astype(spec.dtype)
                    else:
                        act = rng.uniform(-1.0, 1.0, e.neutral.shape).astype(
                            e.neutral.dtype
                        )
                    _obs, r, term, trunc, info = e.step(act)
                    if not np.isfinite(r) or d.warning.number.any():
                        raise ValueError(job)
                    total += r
                    ever |= bool(info["success"])
                    if suite == "dmc":
                        # dm_control can refresh geometry with mj_step1 after
                        # solving. The current contact ids may no longer match
                        # the previous constraint forces. Only inspect geometry.
                        for contact in d.contact:
                            if contact.efc_address >= 0 and contact.dist < 0:
                                bodies = tuple(
                                    int(m.geom_bodyid[g]) for g in contact.geom
                                )
                                audit.record("depth_mm", -1000 * contact.dist, bodies)
                    else:
                        audit.sample()
                    speed = max(
                        speed, float(np.abs(d.actuator_velocity).max(initial=0.0))
                    )
                    h.update(d.qpos.tobytes())
                    if term or trunc:
                        break
            pair.append(
                {
                    "hardware": hardware,
                    "integration_contacts": integration.summary(),
                    "steps": i + 1,
                    "return": total,
                    "ever": ever if info["success"] is not None else None,
                    "final": info["success"],
                    "initial": initial,
                    "trajectory": h.hexdigest(),
                    "max_abs_actuator_velocity": speed,
                    **{k: v["value"] for k, v in audit.peaks.items()},
                }
            )
    return {
        "suite": suite,
        "task": task,
        "seed": seed,
        "same_initial": pair[0]["initial"] == pair[1]["initial"],
        "changed": pair[0]["trajectory"] != pair[1]["trajectory"],
        "pair": pair,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    jobs = [
        (suite, task, args.seed)
        for suite in ("fetch", "franka", "shadow", "adroit", "dmc")
        for task in names(suite)
        if suite != "dmc" or task.startswith("manipulation-")
    ]
    with get_context("spawn").Pool(args.workers) as pool, args.out.open("w") as out:
        for row in pool.imap(run, jobs):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
