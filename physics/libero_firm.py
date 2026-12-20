"""Paired contact experiment on published starts previously flagged during transfer."""

import argparse
import gzip
import hashlib
import json
import multiprocessing
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from emb.libero import Libero


def configure(m):
    if not np.isclose(m.opt.timestep, 0.002):
        raise ValueError("Expected a 2 ms LIBERO model")
    tau = m.geom_solref[:, 0]
    # Preserve direct-format and already faster contacts, padding and friction.
    mask = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (tau > 0.004)
    tau[mask] = 0.004
    m.geom_solimp[mask, :2] = np.maximum(m.geom_solimp[mask, :2], 0.985)
    return int(mask.sum())


def bound_target(action):
    """Limit requested OSC pose increments, leaving gripper commands unchanged."""
    target = action.copy()
    for coords, bound in ((slice(0, 3), 0.25), (slice(3, 6), 0.15)):
        length = np.linalg.norm(target[coords])
        if length > bound:
            target[coords] *= bound / length
    return target


def replay(e, record, cache, mode):
    s = record["transfer"]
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
    if mode == "refine":
        # Keep OSC and gripper updates at 500 Hz. Integrate twice per torque command.
        tau = m.geom_solref[:, 0]
        enabled = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (tau > 0.004)
        changed = int(enabled.sum())
        tau[enabled] = 0.004
        m.opt.timestep = 0.001
    else:
        changed = configure(m) if mode != "baseline" else 0
    if mode == "limited":
        controller = e.env.robots[0].controller
        if not np.allclose(
            controller.output_max, [0.05] * 3 + [0.5] * 3
        ) or not np.isclose(e.env.env.control_timestep, 0.05):
            raise ValueError("Unexpected OSC units")
    altered = 0
    sim = e.env.sim
    step = sim.step
    t = d.time
    force = np.zeros(6)
    samples = 0
    peak = {}

    def sample():
        integrate()
        if mode == "refine":
            integrate()

    def integrate():
        nonlocal samples
        step()
        samples += 1
        if d.warning.number.any() or not np.isfinite(d.qacc).all():
            raise RuntimeError("Unstable solver")
        for i, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, i, force)
            mm = -1000 * c.dist
            for key, x in (
                ("N", force[0]),
                ("mm", mm),
                ("loaded_mm", mm if force[0] > 0.01 else 0),
            ):
                if x > peak.get(key, 0.0):
                    peak[key] = float(x)
                    peak[key + "_step"] = samples
                    peak[key + "_pair"] = [
                        m.body(m.geom_bodyid[g]).name for g in c.geom
                    ]

    first = None
    with patch.object(sim, "step", sample):
        for a in actions:
            if mode == "limited":
                action = bound_target(a)
                altered += int(not np.array_equal(action, a))
            else:
                action = a
            _, _, ok, _, _ = e.step(action)
            if ok and first is None:
                first = e.steps
    if not samples or not np.isclose(
        samples * m.opt.timestep, d.time - t, atol=1e-8, rtol=0
    ):
        raise RuntimeError("Missed steps")
    if mode == "baseline" and (first != s["first"] or bool(ok) != s["final"]):
        raise RuntimeError("Baseline changed")
    return {
        "start": start,
        "changed": changed,
        "altered": altered,
        "samples": samples,
        "first": first,
        "final": bool(ok),
        **peak,
    }


def batch(job):
    cache, rows, refine = job
    suite, task = rows[0]["suite"], rows[0]["task"]
    results = [
        {
            "suite": suite,
            "task": task,
            "episode": r["episode"],
            "steps": r["transfer"]["n"],
        }
        for r in rows
    ]
    for mode in ["refine"] if refine else ["baseline", "firm", "limited"]:
        with Libero(suite, task, repair_clearance=True) as e:
            dt = e.model.opt.timestep
            ref = e.model.geom_solref.copy()
            imp = e.model.geom_solimp.copy()
            for row, item in zip(rows, results, strict=True):
                e.model.opt.timestep = dt
                e.model.geom_solref[:] = ref
                e.model.geom_solimp[:] = imp
                item[mode] = replay(e, row, cache, mode)
    if refine:
        return results
    for item in results:
        if len({item[key]["start"] for key in ("baseline", "firm", "limited")}) != 1:
            raise RuntimeError("Mismatched start")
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
    p.add_argument("--refine", action="store_true")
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
            (args.cache, cases[i : i + 3], args.refine) for i in range(0, len(cases), 3)
        )
    with multiprocessing.get_context("spawn").Pool(
        args.workers, maxtasksperchild=10
    ) as pool:
        for records in pool.imap_unordered(batch, jobs):
            for record in records:
                print(json.dumps(record, allow_nan=False), flush=True)
