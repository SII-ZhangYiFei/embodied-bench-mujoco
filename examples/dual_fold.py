"""Replay joint targets for a dual X5 fold attempt on RoboDojo layouts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.adult import SIZED, layout_bytes
from emb.dojo import RoboDojo
from physics.fold_judge import evaluate

PLAN = Path(__file__).resolve().parents[1] / "docs/physics/fabric/dual_fold.csv"


RATE_MODES = (
    "sewn_recovery",
    "sewn_strain",
    "sewn_panel",
    *(mode for mode in SIZED if mode not in ("adult_guard", "adult_ref")),
)


def audit_digest(record, metrics):
    """Bind the reported controller decisions and load summary to a saved trace."""
    payload = json.dumps(
        [record, metrics], sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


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


def replay(
    plan,
    out,
    cloth="flex",
    audit=False,
    *,
    recovery_rates=None,
    task="fold_clothes",
    episode=0,
    measure_strain=False,
    hardware_control=False,
):
    if task not in ("fold_clothes", "fold_clothes_random"):
        raise ValueError("Expected a RoboDojo folding task")
    if recovery_rates is not None and cloth not in RATE_MODES:
        raise ValueError("Yaw and wrist rates require a yaw-based recovery controller")
    if measure_strain and cloth not in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ):
        raise ValueError("Expected a sewn shirt for edge measurement")
    plan_hash = hashlib.sha256(plan.read_bytes()).hexdigest()
    stages, commands = read_plan(plan)
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "trace.npz"
    with RoboDojo(
        task, physics="reference", cloth=cloth, hardware_control=hardware_control
    ) as env:
        env.reset(episode)
        settings = {
            "task": task,
            "episode": episode,
            "layout_sha256": hashlib.sha256(
                layout_bytes(task, episode, cloth)
            ).hexdigest(),
        }
        if hardware_control:
            settings["hardware_control"] = True
        if recovery_rates is not None:
            from emb.sewn_guard import SnagRecovery

            if tuple(recovery_rates) not in SnagRecovery.TESTED_RATES:
                raise ValueError(
                    "Expected a recovery controller and tested yaw/wrist rates"
                )
            env.touch.YAW_RATE, env.touch.WRIST_RATE = recovery_rates
            settings["recovery_wrist_rad_s"] = env.touch.WRIST_RATE
            settings["recovery_yaw_rad_s"] = env.touch.YAW_RATE
        m, d = env.model, env.data
        if audit:
            from physics.fold_metrics import FoldMetrics

            monitor = FoldMetrics(env)
            env.observer = monitor.sample
        if measure_strain:
            from physics.random_fold_strain import EdgePeak

            peak = EdgePeak(env)

            def sample():
                if audit:
                    monitor.sample()
                peak.sample()

            env.observer = sample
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
        if measure_strain:
            strain = peak.finish(d.time)
            payload = (json.dumps(strain, indent=2, allow_nan=False) + "\n").encode()
            (out / "strain.json").write_bytes(payload)
            settings["strain_sha256"] = hashlib.sha256(payload).hexdigest()
        else:
            # Ignore a previous run's optional sidecar in a reused directory.
            settings["strain_sha256"] = ""
        record = {
            "mujoco": mj.__version__,
            **({"hardware_control": True} if hardware_control else {}),
            **{k: v for k, v in settings.items() if k.startswith("recovery_")},
            **(
                {"snag_hold": env.touch.latched, "snag_events": env.touch.events}
                if cloth
                in ("sewn_guard", "sewn_recovery", "sewn_strain", "sewn_panel", *SIZED)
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
        metrics = monitor.save(out) if audit else None
        settings["metrics_sha256"] = (
            hashlib.sha256((out / "metrics.npz").read_bytes()).hexdigest()
            if audit
            else ""
        )
        settings["audit_sha256"] = audit_digest(record, metrics)
        np.savez(trace, actions=commands, stage=stages, cloth=cloth, **data, **settings)
        report = evaluate(trace)
        if audit:
            report["metrics"] = metrics
        report["replay"] = record
    (out / "judge.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task",
        choices=["fold_clothes", "fold_clothes_random"],
        default="fold_clothes",
    )
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--cloth",
        choices=[
            "flex",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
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
    p.add_argument(
        "--measure-strain",
        action="store_true",
        help="Measure maximum sewn edge extension at every integration state",
    )
    p.add_argument("--audit", action="store_true")
    p.add_argument("--hardware-control", action="store_true")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Also check post-release stability and mesh validity of sewn cloth",
    )
    args = p.parse_args()
    if args.out is None:
        args.out = Path(
            "artifacts/dual-fold-hardware"
            if args.hardware_control
            else "artifacts/dual-fold"
        )
    if args.recovery_rates is not None and args.cloth not in RATE_MODES:
        p.error("--recovery-rates requires a yaw-based recovery controller")
    if args.verify and args.cloth not in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ):
        p.error("--verify requires a sewn cloth model")
    if args.verify:
        args.audit = True
    report = replay(
        args.plan,
        args.out,
        args.cloth,
        args.audit,
        recovery_rates=args.recovery_rates,
        task=args.task,
        episode=args.episode,
        measure_strain=args.measure_strain,
        hardware_control=args.hardware_control,
    )
    if args.verify:
        from physics.fold_verify import verify

        record = verify(args.out)
        (args.out / "verification.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        report["verification"] = record
    print(json.dumps({k: v for k, v in report.items() if k != "events"}))
