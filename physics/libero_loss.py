"""Factorial replay of transfers whose final success changed under contact protection."""

import argparse
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from emb.libero import Libero
from emb.libero_clearance import failed_predicates
from physics.libero_force import replay
from physics.libero_force_report import ROOT, read

MODES = ("baseline", "contact_only", "control_only", "guarded")
OMIT = {
    "without_approach": "approach",
    "without_pressure": "pressure",
    "without_joint": "joint",
}


def jobs(cache, family):
    starts = read([ROOT / "reachability.jsonl.gz"])
    paired = read([ROOT / "force/replay.jsonl.gz"])
    for key, r in paired.items():
        if (
            key[0].startswith(family + "_")
            and r["baseline"]["final"]
            and not r["guarded"]["final"]
        ):
            yield cache, r, starts[key]


def compare(e, rec, start, cache, mode):
    m, d = e.model, e.data
    step = e.step
    subject = next((g[1] for g in start["goals"] if g[0] in ("in", "on")), None)
    target = m.body(subject + "_main").id if subject else None
    fingers = [m.body(f"gripper0_{side}finger").id for side in ("left", "right")]
    pads = [m.body(f"gripper0_finger_joint{i}_tip").id for i in (1, 2)]
    xyz = []
    hand = []
    both = []
    interventions = {}

    def record():
        if target:
            xyz.append(d.xpos[target].copy())
            pairs = m.geom_bodyid[d.contact.geom[d.contact.efc_address >= 0]]
            hits = pairs[(pairs == target).any(axis=1)]
            both.append(
                all(
                    np.isin(hits, [f, p]).any()
                    for f, p in zip(fingers, pads, strict=True)
                )
            )
        hand.append(d.xpos[m.body("gripper0_right_gripper").id].copy())

    def observe(action):
        response = step(action)
        record()
        for tag in ("approaches", "brakes", "unloads", "joint_brakes"):
            if e.contact_report.get(tag):
                interventions.setdefault(tag, e.steps)
        return response

    def apply(env):
        # Libero.reset has already restored the contact model, sampled the
        # fixtures, loaded qpos and projected overlaps. Split the two factors
        # only here so the intervention never changes the initial condition.

        controller = env.env.robots[0].controller
        native = controller.run_controller
        if mode != "baseline":
            original(env, _audit_omit=OMIT.get(mode))
            if mode == "contact_only":
                controller.run_controller = native
            elif mode == "control_only":
                env._guard.restore(m)
        record()

    original = e._guard.apply
    with patch.object(e._guard, "apply", apply), patch.object(e, "step", observe):
        data = replay(e, start, cache)
    if data["start"] != rec["baseline"]["start"]:
        raise ValueError("Different initial state")
    if mode in ("baseline", "guarded"):
        for k in ("first", "final", "peaks", "above", "samples"):
            if data[k] != rec[mode][k]:
                raise ValueError((mode, k, data[k], rec[mode][k]))
    data.update(
        first_intervention=interventions,
        failed=failed_predicates(e.env.env, "goal_state"),
    )
    if target:
        xyz = np.array(xyz)
        rise = 1000 * (xyz[:, 2] - xyz[0, 2])
        data.update(
            max_rise_mm=float(rise.max()),
            peak_step=int(rise.argmax()),
            first_two_finger=both.index(True) if any(both) else None,
            two_finger_count=sum(both),
            last_two_finger=len(both) - 1 - both[::-1].index(True)
            if any(both)
            else None,
            translation_mm=(1000 * (xyz[-1] - xyz[0])).tolist(),
        )
    return data, np.array(hand), np.array(xyz)


def divergence(a, b):
    if not len(a):
        return None
    delta = np.linalg.norm(a - b, axis=1) * 1000
    return {
        "first_5mm": int(np.argmax(delta > 5)) if np.any(delta > 5) else None,
        "peak_mm": float(delta.max()),
        "final_mm": float(delta[-1]),
    }


def batch(job):
    cache, r, s, components = job
    out = {
        k: r[k]
        for k in ("suite", "task", "episode", "accepted", "action_sha256", "steps")
    }
    if r["guarded"]["rejected"]:
        raise ValueError("Only compare complete episodes")
    with Libero(r["suite"], r["task"], repair_clearance=True, contact_guard=True) as e:
        if "runtime_move" in e.cfg:
            raise ValueError("Runtime move not covered")
        if components:
            for mode in OMIT:
                out[mode] = compare(e, r, s, cache, mode)[0]
            return out
        poses = {}
        for mode in MODES:
            out[mode], *poses[mode] = compare(e, r, s, cache, mode)
        out["goals"] = s["goals"]
        for name, original, guarded in zip(
            ("hand", "object"), poses["baseline"], poses["guarded"], strict=True
        ):
            out[name] = divergence(original, guarded)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("family", choices=("libero", "pro", "plus"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--components", action="store_true", help="Disable one protection at a time"
    )
    args = p.parse_args()
    selected = ((*job, args.components) for job in jobs(args.cache, args.family))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(batch, selected):
            print(json.dumps(r, allow_nan=False), flush=True)
