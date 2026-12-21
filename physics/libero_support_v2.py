"""Verify strict support repairs on applied commands and additional public starts."""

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

MODES = ("original", "strict", "support_v2")


def trial(row, actions, mode, episode):
    case = {
        "suite": row["suite"],
        "task": row["task"],
        "episode": episode,
        "hardware": bool(row["hardware"]),
        "mode": mode,
        "source_episode": row["episode"],
        "actions_sha256": row["actions_sha256"],
    }
    with Libero(
        row["suite"],
        row["task"],
        benchmark=True,
        hardware_control=row["hardware"],
        strict_clearance=mode == "strict",
        support_v2=mode in ("support_v2", "guarded"),
    ) as env:
        try:
            env.reset(episode)
        except ClearanceRejected as exc:
            return {**case, "rejected": True, "reason": str(exc), "success": False}
        m, d = env.model, env.data
        guard = None
        if mode == "guarded":
            # Separate transfer diagnostic. ContactGuard replaces the solver
            # profile while retaining the seated state and calibrated z limit.
            from emb.libero_force import ContactGuard

            if row["hardware"]:
                raise ValueError(
                    "Guarded transfer is separate from the hardware controller"
                )
            guard = ContactGuard(m, light_grasp=True)
            guard.apply(env)
        initial = pose_hash(env)
        audit = ContactAudit(m, d)
        if env.env.check_success():
            raise ValueError("Passive initial success")
        first = None
        with audit.observe():
            for act in actions:
                if guard is not None:
                    guard.close_command = act[-1] > 0
                _, _, done, trunc, info = env.step(act)
                if info["success"]:
                    if env.steps <= 10:
                        raise ValueError("Passive success while settling")
                    first = env.steps
                if done or trunc:
                    break
        if audit.samples != env.steps * 25:
            raise ValueError("Integration gap")
        return {
            **case,
            **(
                {
                    "guard": env.contact_report,
                    "peak_pair": audit.peaks.get("pair_resultant_N", {}),
                }
                if guard is not None
                else {}
            ),
            "rejected": False,
            "initial_sha256": initial,
            "steps": env.steps,
            "entry": audit.entry,
            "dynamic_depth": audit.peaks.get("depth_mm", {}),
            "success": first is not None,
            "first": first,
            "peak_depth_mm": audit.peak_depth_mm(),
            "pair_N": audit.peaks.get("pair_resultant_N", {}).get("value", 0),
            "point_N": audit.peaks.get("point_normal_N", {}).get("value", 0),
            "samples": audit.samples,
            "warnings": int(d.warning.number.sum()),
            "limited_goals": env.clearance.get("support_v2", {}).get(
                "limited_goals", 0
            ),
            "seat_mm": env.clearance.get("support_v2", {}).get("seat_mm", {}),
            "reset_missing": env.clearance.get("strict", {}).get("initial_failed"),
        }


def replay(job):
    r, root, mode, episode = job
    a = np.load(
        root / f"{r['suite']}-{r['task']}-{r['episode']}-{int(r['hardware'])}.npy",
        allow_pickle=False,
    )
    if (
        a.shape != (r["steps"], 7)
        or hashlib.sha256(a.tobytes()).hexdigest() != r["actions_sha256"]
    ):
        raise ValueError("Unverified command array")
    out = trial(r, a, mode, episode)
    if (
        mode == "original"
        and episode == r["episode"]
        and (
            any(
                out[k] != r[k]
                for k in (
                    "initial_sha256",
                    "steps",
                    "samples",
                    "peak_depth_mm",
                    "pair_N",
                )
            )
            or out["first"] != r["first_success_step"]
        )
    ):
        raise ValueError("Unmodified trajectory changed")
    return out


def jobs(root, modes=MODES):
    rows = read(REFERENCE)
    subset = roster("test")
    selected = [r for r in rows if (r["suite"], r["task"], r["episode"]) in subset]
    summarize(selected, "test", references(rows))
    for offset in (0, 3):
        for mode in modes:
            for r in selected:
                if mode != "guarded" or not r["hardware"]:
                    yield r, root, mode, r["episode"] + offset


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("applied", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mode", choices=(*MODES, "guarded"))
    args = p.parse_args()
    tasks = list(jobs(args.applied, MODES if args.mode is None else [args.mode]))
    with ProcessPoolExecutor(args.workers) as pool:
        for out in pool.map(replay, tasks):
            print(json.dumps(out, allow_nan=False), flush=True)
