"""Rescore archived garment trajectories without regenerating dynamics."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo

from .fold_judge import evaluate, trace_layout
from .jersey import evidence


def decisions(trace):
    offline = []

    def record(frame, state, stop):
        offline.append((frame, state["reward"] > 1 - 1e-3, float(state["score"]), stop))

    result = evaluate(trace, on_frame=record)
    with np.load(trace, allow_pickle=False) as raw:
        task, seed = trace_layout(raw)
        hw = bool(raw.get("hardware_control", False))
        mode = str(raw["cloth"])
        qpos, qvel, ctrl, times = (raw[k] for k in ("qpos", "qvel", "ctrl", "time"))
        legacy = raw["local_success"]
    with RoboDojo(
        task, physics="reference", cloth=mode, benchmark=True, hardware_control=hw
    ) as e:
        e.reset(seed)
        m, d = e.model, e.data
        for t, expected in enumerate(offline):
            d.qpos[:] = qpos[t]
            d.qvel[:] = qvel[t]
            d.ctrl[:] = ctrl[t]
            d.time = times[t]
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            e.steps = t + 1
            success = e._advance_goal()
            if (e.steps, success, e.score, e._decision["stop"]) != expected:
                raise ValueError(f"Frame {e.steps} differs from offline judge")
            if e._decision["legacy_success"] != legacy[t]:
                raise ValueError(f"Frame {e.steps} differs from archived geometry")
    return result, hw


def job(args):
    src, plan, seed, hardware = args
    judged, hw = decisions(src / "trace.npz")
    if hw != hardware:
        raise ValueError("Wrong controller")
    # The historical collector regenerates audit sidecars. Never overwrite the originals.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("metrics.npz", "trace.npz", "strain.json", "judge.json"):
            (folder / name).symlink_to((src / name).resolve(strict=True))
        r = evidence(folder, plan, "adult_ref", seed)
    if (
        r["success"] != judged["success"]
        or r["score"] != judged["score"]
        or r["stop_step"] != judged["evaluated_steps"]
    ):
        raise ValueError("Historical score mismatch")
    return {
        "hardware": hw,
        "legacy_at_stop": judged["local_folded"],
        **{
            k: r[k]
            for k in (
                "episode",
                "plan",
                "steps",
                "score",
                "success",
                "verified_success",
                "stop_step",
                "stop",
                "lift_and_clear",
                "lift_and_active_recovery",
                "physical_failures",
                "release_failures",
                "initial_vertices_sha256",
                "actions_sha256",
                "final_state_sha256",
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("hardware", type=Path)
    p.add_argument("plans", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    jobs = [
        (base / str(i) / plan, a.plans / str(i) / (plan + ".csv"), i, hw)
        for plan, n in (("fold", 6), ("lift", 12))
        for i in range(1, n + 1)
        for hw, base in ((False, a.old), (True, a.hardware))
    ]
    identities = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(job, jobs):
            pair = (r["plan"], r["episode"])
            identity = (r["initial_vertices_sha256"], r["actions_sha256"])
            if identities.setdefault(pair, identity) != identity:
                raise ValueError("Inconsistent pair")
            print(json.dumps(r, allow_nan=False), flush=True)
