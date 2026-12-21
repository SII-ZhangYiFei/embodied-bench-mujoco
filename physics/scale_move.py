"""Replay the Pro runtime moves from an LP50 database with endpoint rejection enabled."""

import argparse
import json
import sqlite3
from pathlib import Path

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_clearance import ClearanceRejected
from emb.libero_shell import configure
from physics.libero_demo import pose_hash, release_models
from physics.panda_retract import WristAudit
from physics.scale_panel import MODELS, PROFILES, pilot, sizes
from physics.scale_report import check, decode


def replay(row, blob, *, shorten=False, rotate=False, lift=False):
    job = check(row)
    actions = decode(row, blob)
    hw = job.profile == "reference"
    if actions is None:
        return {"outcome": row["status"]}
    with Libero(
        job.suite,
        job.task,
        benchmark=True,
        reset_v3=hw,
        hardware_control=hw,
        guard_runtime_move=True,
    ) as e:
        e.reset(job.episode)
        if pose_hash(e) != row["initial_sha256"]:
            raise ValueError("Changed starting pose")
        if hw:
            configure(e.model)
            wrist = WristAudit(e)
            wrist.install(e.env.robots[0].controller)
        audit = ContactAudit(e.model, e.data)
        correction = None
        with audit.observe():
            for command in actions:
                before = pose_hash(e) if not e.moved else None
                try:
                    _, _, done, trunc, _ = e.step(command)
                except ClearanceRejected:
                    move = e.runtime_move_check
                    if (
                        e.moved
                        or pose_hash(e) != before
                        or not move["rejected"]
                        or move["step"] != e.steps + 1
                    ):
                        raise ValueError(
                            "Unsafe move was not atomically rejected"
                        ) from None
                    from emb.pro_adjust import retry

                    mode = (
                        "lift"
                        if lift
                        else "rotate"
                        if rotate
                        else "shorten"
                        if shorten
                        else None
                    )
                    result = retry(e, command, mode) if mode else None
                    if result is None:
                        return {
                            "outcome": "blocked",
                            "move": move,
                            "steps": e.steps,
                            "prefix_mm": audit.peak_depth_mm(),
                        }
                    (_, _, done, trunc, _), correction = result
                if done or trunc:
                    break
        if correction:
            if audit.samples != 25 * e.steps or e.data.warning.number.any() or trunc:
                raise RuntimeError("Invalid projected replay")
            return {
                "outcome": "lifted" if lift else "rotated" if rotate else "shortened",
                **correction,
                "steps": e.steps,
                "adjusted_peak_mm": audit.peak_depth_mm(),
                "adjusted_pair_N": audit.peaks.get("pair_resultant_N", {}).get(
                    "value", 0.0
                ),
                "adjusted_goal": done,
            }
        if (
            e.steps != row["steps"]
            or done != (row["status"] in ("success", "passive_settle"))
            or audit.peak_depth_mm() != row["peak_depth_mm"]
        ):
            raise ValueError("Changed replay")
        return {
            "outcome": "allowed" if e.moved else "not_triggered",
            "move": e.runtime_move_check,
            "steps": e.steps,
            "prefix_mm": audit.peak_depth_mm(),
        }


def run(root, *, shorten=False, rotate=False, lift=False):
    for model in MODELS:
        path = root / (model + ".sqlite")
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            if dict(db.execute("SELECT k,v FROM config"))["model"] != model:
                raise ValueError("Model mismatch")
            for s in sorted(sizes()):
                if not s.startswith("pro_") or not s.endswith("_03"):
                    continue
                for p in PROFILES:
                    key = s, pilot(s), 0, p
                    raw = db.execute(
                        "SELECT record,data FROM results WHERE suite=? AND task=? AND episode=? AND profile=?",
                        key,
                    ).fetchone()
                    if not raw:
                        raise ValueError(f"Missing {model} {key}")
                    row = json.loads(raw[0])
                    if check(row).key != key:
                        raise ValueError("Record mismatch")
                    yield {
                        "model": model,
                        **{
                            k: row[k]
                            for k in (
                                "suite",
                                "task",
                                "profile",
                                "episode",
                                "initial_sha256",
                                "status",
                                "peak_depth_mm",
                                "actions_sha256",
                            )
                            if k in row
                        },
                        **replay(
                            row, raw[1], shorten=shorten, rotate=rotate, lift=lift
                        ),
                    }
                    release_models()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--rotate",
        action="store_true",
        help="Counterfactual fixed-length moves within 20 degrees. Never for scoring.",
    )
    mode.add_argument(
        "--shorten",
        action="store_true",
        help="Try reduced displacements on blocked moves. Never for scoring.",
    )
    mode.add_argument(
        "--lift",
        action="store_true",
        help="Test upward support at fixed horizontal displacement. Never for scoring.",
    )
    args = p.parse_args()
    for r in run(args.source, shorten=args.shorten, rotate=args.rotate, lift=args.lift):
        print(json.dumps(r, allow_nan=False), flush=True)
