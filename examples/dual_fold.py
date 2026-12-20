"""Replay joint targets for a dual X5 fold attempt on RoboDojo layout zero."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo
from physics.fold_judge import evaluate

PLAN = Path(__file__).resolve().parents[1] / "docs/physics/fabric/dual_fold.csv"


def read_plan(path):
    with path.open() as f:
        rows = list(csv.reader(f))
    header = ["phase"] + [
        f"{s}_{k}"
        for s in ("left", "right")
        for k in ("q1", "q2", "q3", "q4", "q5", "q6", "open")
    ]
    if not rows or rows[0] != header or not 1 <= len(rows) - 1 <= 500:
        raise ValueError("Expected 1–500 dual X5 commands")
    actions = np.asarray([r[1:] for r in rows[1:]], dtype=np.float64)
    if (
        actions.shape != (len(rows) - 1, 14)
        or not np.isfinite(actions).all()
        or np.any((actions[:, [6, 13]] < 0) | (actions[:, [6, 13]] > 1))
    ):
        raise ValueError("Invalid X5 action")
    return np.asarray([r[0] for r in rows[1:]]), actions


def replay(plan, out, cloth="flex", audit=False, *, recovery_rates=None):
    plan_hash = hashlib.sha256(plan.read_bytes()).hexdigest()
    stages, commands = read_plan(plan)
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "trace.npz"
    with RoboDojo("fold_clothes", physics="reference", cloth=cloth) as env:
        env.reset(0)
        settings = {}
        if recovery_rates is not None:
            from emb.sewn_guard import SnagRecovery

            if (
                cloth != "sewn_recovery"
                or tuple(recovery_rates) not in SnagRecovery.TESTED_RATES
            ):
                raise ValueError("Expected sewn_recovery and tested yaw/wrist rates")
            env.touch.YAW_RATE, env.touch.WRIST_RATE = recovery_rates
            settings["recovery_wrist_rad_s"] = env.touch.WRIST_RATE
            settings["recovery_yaw_rad_s"] = env.touch.YAW_RATE
        m, d = env.model, env.data
        if audit:
            from physics.fold_metrics import FoldMetrics

            monitor = FoldMetrics(env)
            env.observer = monitor.sample
        pads = [
            m.body(f"{side}_link{j}").id for side in ("left", "right") for j in (7, 8)
        ]
        left, right = [
            np.array(
                [
                    m.body(m.geom_bodyid[i]).name.startswith(side + "_")
                    for i in range(m.ngeom)
                ]
            )
            for side in ("left", "right")
        ]
        rows = []
        for action in commands:
            _, _, ok, _, _ = env.step(action)
            if (
                np.any(d.warning.number)
                or np.any(d.xfrc_applied)
                or np.any(d.qfrc_applied)
                or not np.isfinite(d.qpos).all()
            ):
                raise RuntimeError(f"Invalid physics state at step {env.steps}")
            c = d.contact
            # Measure active constraints at the final substep of each 40 ms interval.
            g = c.geom.max(1)
            hit = (c.flex >= 0).any(1) & (c.efc_address >= 0) & (g >= 0)
            ids = m.geom_bodyid[g[hit]]
            counts = [int(np.count_nonzero(ids == p)) for p in pads]
            a, b = c.geom.T
            pair = (
                (a >= 0)
                & (b >= 0)
                & (c.efc_address >= 0)
                & ((left[a] & right[b]) | (right[a] & left[b]))
            )
            rows.append(
                (
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.ctrl.copy(),
                    d.time,
                    counts,
                    bool(ok),
                    bool(pair.any()),
                )
            )
        data = dict(
            zip(
                (
                    "qpos",
                    "qvel",
                    "ctrl",
                    "time",
                    "contacts",
                    "local_success",
                    "arm_contact",
                ),
                map(np.asarray, zip(*rows)),
                strict=True,
            )
        )
        np.savez(trace, actions=commands, stage=stages, cloth=cloth, **data, **settings)
        report = evaluate(trace)
        if audit:
            report["metrics"] = monitor.save(out)
        report["replay"] = {
            "mujoco": mj.__version__,
            **settings,
            **(
                {"snag_hold": env.touch.latched, "snag_events": env.touch.events}
                if cloth in ("sewn_guard", "sewn_recovery")
                else {}
            ),
            "actions_sha256": plan_hash,
            "steps": len(commands),
            "seconds": len(commands) / 25,
            "warnings": d.warning.number.tolist(),
            "sampled_arm_contact_steps": (
                np.flatnonzero(data["arm_contact"]) + 1
            ).tolist(),
            "both_fingers_on_cloth_frames": {
                s: int((data["contacts"][:, i : i + 2] > 0).all(1).sum())
                for i, s in ((0, "left"), (2, "right"))
            },
            "final_state_sha256": hashlib.sha256(
                data["qpos"][-1].tobytes()
            ).hexdigest(),
        }
    (out / "judge.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path, default=Path("artifacts/dual-fold"))
    p.add_argument(
        "--cloth",
        choices=[
            "flex",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
        ],
        default="flex",
    )
    p.add_argument(
        "--recovery-rates",
        type=float,
        nargs=2,
        metavar=("YAW", "WRIST"),
        help="Yaw and wrist rates in rad/s for sewn_recovery, e.g. 0.14 0.20",
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also check post-release stability and mesh validity of sewn cloth",
    )
    args = p.parse_args()
    if args.recovery_rates is not None and args.cloth != "sewn_recovery":
        p.error("--recovery-rates requires --cloth sewn_recovery")
    if args.verify and args.cloth not in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
    ):
        p.error("--verify requires a sewn cloth model")
    if args.verify:
        args.audit = True
    report = replay(
        args.plan, args.out, args.cloth, args.audit, recovery_rates=args.recovery_rates
    )
    if args.verify:
        from physics.fold_verify import verify

        record = verify(args.out)
        (args.out / "verification.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        report["verification"] = record
    print(json.dumps({k: v for k, v in report.items() if k != "events"}))
