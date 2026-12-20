"""Paired fold_clothes_random runs, measuring verified folds and unhooking separately."""

import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from emb.assets import REV, layout
from emb.cloth import pattern
from emb.dojo_assets import rotation
from examples.dual_fold import PLAN, audit_digest, read_plan, replay
from physics.fold_judge import UPSTREAM, trace_layout
from physics.fold_verify import (
    HOLD_S,
    ROBOT_N,
    SUPPORT_TOL,
    check_series,
    verify_evidence,
)

TASK = "fold_clothes_random"
PLANS = PLAN.parent / "sewn"


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def layout_info(index, cloth):
    raw = layout(TASK, index).read_bytes()
    description = json.loads(raw)
    target = description["Garment"]["Top_Long"][0]
    points = pattern(description, cloth)[0]
    mat = rotation(target["default_ori"])
    return {
        "episode": index,
        "garment": int(target["category_idx"]),
        "xy_m": target["default_pos"][:2],
        "yaw_deg": float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))),
        "layout_sha256": fingerprint(raw),
        "initial_vertices_sha256": fingerprint(points.tobytes()),
    }


def trigger_loads(events, metrics, weight, dt):
    """Match a guard's load to the stored solver sample, never infer side from trigger order."""
    left = metrics["left_fingers_N"]
    right = metrics["right_fingers_N"]
    result = []
    for event in events:
        j = round(event["time_s"] / dt)
        if event["side"] not in ("left", "right"):
            raise ValueError("Invalid guard side")
        if "finger_loads_N" in event:
            values = np.asarray(event["finger_loads_N"], float)
            if (
                values.shape != (2,)
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or values[int(event["side"] == "right")] != event["normal_N"]
            ):
                raise ValueError("Invalid guard load snapshot")
            result.append(
                {
                    "source": "controller",
                    "left_N": float(values[0]),
                    "right_N": float(values[1]),
                    "both_over_weight": bool(values.min() > weight),
                }
            )
            continue
        # The 1 kHz guard normally sees the preceding solver sample. At a
        # control boundary mj_forward refreshes the constraint calculation.
        side = left if event["side"] == "left" else right
        idx = next(
            (
                k
                for k in [j - 1, j]
                if 0 <= k < len(side)
                and np.isclose(side[k], event["normal_N"], rtol=1e-6, atol=1e-8)
            ),
            None,
        )
        if idx is None:
            result.append(None)
            continue
        result.append(
            {
                "source": "solver",
                "sample": idx + 1,
                "left_N": float(left[idx]),
                "right_N": float(right[idx]),
                "both_over_weight": bool(min(left[idx], right[idx]) > weight),
            }
        )
    return result


def outcomes(events, held, tail_free, physical_pass, cutoff_s):
    """Count each affected trial once, including passive-only and aborted cases."""
    attempts = [e for e in events if "recovery_s" in e]
    settled = bool(not held and tail_free and physical_pass)
    unloaded = settled and all(e.get("released_s", np.inf) <= cutoff_s for e in events)
    complete = unloaded and all(
        "aborted_s" not in e
        and e["recovery_s"] <= e["released_s"] <= e.get("cleared_s", np.inf) <= cutoff_s
        for e in attempts
    )
    return {
        "guard_triggered": bool(events),
        "active_attempted": bool(attempts),
        "active_aborted": any("aborted_s" in e for e in attempts),
        "guard_held": held,
        "unloaded_after_guard": bool(unloaded) if events else None,
        "active_recovery_verified": bool(complete) if attempts else None,
    }


def paired_contacts(stages, contacts):
    """Count 25 Hz samples with both fingers touching during the commanded carry."""
    left = (contacts[:, :2] > 0).all(axis=1)
    right = (contacts[:, 2:] > 0).all(axis=1)
    phases = {
        "left_sleeve": (left, ["left_lift", "left_cross", "left_tuck"]),
        "right_sleeve": (right, ["right_lift", "right_cross", "right_tuck"]),
        "both_hem": (left & right, ["lower_hem_lift", "lower_raise", "lower_roll"]),
    }
    return {
        name: int(np.count_nonzero(contact & np.isin(stages, names)))
        for name, (contact, names) in phases.items()
    }


def summarize(rows):
    if not rows or len({r["initial_vertices_sha256"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct random layouts within each plan")
    result = {"trials": len(rows)}
    for key in [
        "success",
        "verified_success",
        "guard_triggered",
        "active_attempted",
        "active_aborted",
        "guard_held",
        "unloaded_after_guard",
        "active_recovery_verified",
    ]:
        result[key] = sum(bool(r[key]) for r in rows)
    for rate, n, d in (
        ("unload_rate", "unloaded_after_guard", "guard_triggered"),
        ("active_recovery_rate", "active_recovery_verified", "active_attempted"),
    ):
        result[rate] = result[n] / result[d] if result[d] else None
    for key in ("guards_after_stop", "unmatched_trigger_samples"):
        result[key] = sum(r.get(key, 0) for r in rows)
    return result


def bindings(tr, record, metrics):
    audit = "audit_sha256" in tr
    loads = "metrics_sha256" in tr
    if not audit and not loads:
        return "legacy_unbound"
    if (
        not (audit and loads)
        or not str(tr["metrics_sha256"])
        or str(tr["audit_sha256"]) != audit_digest(record, metrics)
    ):
        raise ValueError("Controller record or load summary does not match trace")
    # verify_evidence checks the raw metrics.npz digest separately.
    return "bound"


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def check_metrics(summary, metrics, dt):
    """Also cross-check legacy sidecars created before digests were recorded."""
    peak = {
        name[:-2]: float(metrics[name].max())
        for name in metrics.files
        if name.endswith("_N")
    }
    if (
        summary["peak_N"] != peak
        or summary["samples"] != len(metrics["time_s"])
        or summary["inter_arm_ms"]
        != float(metrics["inter_arm_contact"].sum() * dt * 1000)
        or summary["max_table_penetration_mm"]
        != float(metrics["table_penetration_mm"].max())
    ):
        raise ValueError("Inconsistent load summary")


def trial(job):
    index, name, args = job
    plan = args.plans / str(index) / (name + ".csv")
    if not plan.is_file():
        plan = args.plans / (name + ".csv")
    folder = args.out / args.cloth / str(index) / name
    identity = layout_info(index, args.cloth)
    if not args.collect:
        result = replay(
            plan,
            folder,
            args.cloth,
            audit=True,
            task=TASK,
            episode=index,
            measure_strain=True,
        )
    else:
        result = json.loads((folder / "judge.json").read_text())
    return collect_trial(folder, plan, result, identity, TASK, index, args.cloth, name)


def collect_trial(folder, plan, result, identity, task, index, cloth, name):
    """Check a saved fixed or random folding trial against its actual commands."""
    record = result["replay"]
    if (
        result["task"] != task
        or result["episode"] != index
        or result["cloth"] != cloth
        or result["asset_revision"] != REV
        or result["upstream"] != UPSTREAM
        or record["actions_sha256"] != fingerprint(plan.read_bytes())
        or any(record["warnings"])
    ):
        raise ValueError(f"Unexpected run identity or warnings at {folder}")
    trace = folder / "trace.npz"
    with np.load(trace, allow_pickle=False) as tr:
        if trace_layout(tr) != (task, index) or str(tr["cloth"]) != cloth:
            raise ValueError(f"Unexpected trace layout at {folder}")
        binding = bindings(tr, record, result["metrics"])
        strain_hash = str(tr["strain_sha256"]) if "strain_sha256" in tr else None
        stages, actions = read_plan(plan)
        np.testing.assert_array_equal(tr["stage"], stages)
        np.testing.assert_array_equal(tr["actions"], actions)
        carried = paired_contacts(stages, tr["contacts"])
        if fingerprint(tr["qpos"][-1].tobytes()) != record["final_state_sha256"]:
            raise ValueError("Changed final state")
    verified, mesh, judged = verify_evidence(folder)
    write(folder / "verification.json", verified)
    if (
        verified["upstream_score"] != result["score"]
        or verified["upstream_success"] != result["success"]
        or verified["trigger_or_stop_step"] != result["evaluated_steps"]
        or verified["frames"] != len(actions)
        or judged["events"] != result["events"]
        or judged["stop"] != result["stop"]
        or len(actions) != record["steps"]
    ):
        raise ValueError(f"Score mismatch at {folder}")
    write(folder / "audit.json", mesh)
    dt = result["metrics"]["dt_s"]
    events = record["snag_events"]
    with np.load(folder / "metrics.npz", allow_pickle=False) as metrics:
        stride = check_series(metrics, len(actions), dt)
        check_metrics(result["metrics"], metrics, dt)
        window = round(HOLD_S / dt)
        forces = sum(
            metrics[k + "_N"]
            for k in ("left_fingers", "right_fingers", "left_wrist", "right_wrist")
        )
        tail_peak = float(forces[-window:].max())
        table = metrics["table_N"][-window:].reshape(-1, stride).mean(axis=1)
        weight = mesh["mass_g"] * 0.001 * 9.81
        support_error = float(np.abs(table / weight - 1).max())
        triggers = trigger_loads(events, metrics, weight, dt)
    strain_path = folder / "strain.json"
    strain = None
    if strain_hash or (strain_hash is None and strain_path.exists()):
        payload = strain_path.read_bytes()
        if strain_hash and strain_hash != fingerprint(payload):
            raise ValueError("Edge samples do not match trace")
        strain = json.loads(payload)
        if (
            strain["geometry_samples"] != len(forces) + 1
            or strain["dt_s"] != dt
            or strain["max_extension"] + 1e-7 < mesh["max_relative_extension"]
        ):
            raise ValueError("Inconsistent integration strain record")
    end = len(actions) * 0.04
    settled = bool(
        end >= HOLD_S
        and tail_peak <= ROBOT_N
        and support_error <= SUPPORT_TOL
        and verified["sampled_tail_gap_mm"] > 0
    )
    status = outcomes(
        events,
        record["snag_hold"],
        settled,
        verified["mesh_and_contact_pass"],
        end - HOLD_S,
    )
    return {
        **identity,
        "plan": name,
        "cloth": cloth,
        "mujoco": record["mujoco"],
        "actions_sha256": record["actions_sha256"],
        "final_state_sha256": record["final_state_sha256"],
        "steps": len(actions),
        "samples": len(forces),
        "dt_s": dt,
        "max_mapping_offset_mm": max(result["mapping_offset_mm"].values()),
        "mass_g": mesh["mass_g"],
        "max_extension_at_25hz": mesh["max_relative_extension"],
        "integration_strain": strain,
        "score": result["score"],
        "success": result["success"],
        "stop": result["stop"],
        "stop_step": result["evaluated_steps"],
        "failed_criteria_at_stop": [
            k for k, v in result["events"][-1]["geometry"].items() if not v["passed"]
        ],
        "verified_success": verified["verified_success"],
        "physical_failures": verified["physical_failures"],
        "release_failures": verified["release_failures"],
        "gate_at_stop": result["events"][-1]["gate"],
        "peak_N": result["metrics"]["peak_N"],
        "max_table_penetration_mm": result["metrics"]["max_table_penetration_mm"],
        "crossing_frames_25hz": len(verified["crossing_steps"]),
        "inter_arm_ms": result["metrics"]["inter_arm_ms"],
        "paired_finger_contact_frames": record["both_fingers_on_cloth_frames"],
        "paired_contact_during_carry": carried,
        "events": events,
        "guards_after_stop": sum(
            event["time_s"] >= result["evaluated_steps"] * 0.04 - 1e-8
            for event in events
        ),
        "trigger_loads": triggers,
        "unmatched_trigger_samples": sum(t is None for t in triggers),
        "evidence_binding": binding,
        "terminal_load_N": tail_peak,
        "sampled_tail_gap_mm": verified["sampled_tail_gap_mm"],
        "terminal_support_error": support_error,
        **status,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, nargs="+", default=list(range(10)))
    p.add_argument(
        "--names", nargs="+", choices=["plan", "counter"], default=["plan", "counter"]
    )
    p.add_argument(
        "--cloth",
        choices=["sewn_guard", "sewn_recovery", "sewn_strain", "sewn_panel"],
        default="sewn_recovery",
    )
    p.add_argument(
        "--plans",
        type=Path,
        default=PLANS,
        help="Read <episode>/<name>.csv or <name>.csv",
    )
    p.add_argument("--out", type=Path, default=Path("artifacts/random-fold"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--collect",
        action="store_true",
        help="Re-score and verify existing trajectories",
    )
    args = p.parse_args()
    if len(set(args.episodes)) != len(args.episodes) or len(set(args.names)) != len(
        args.names
    ):
        p.error("Duplicate episodes or plans are not independent")
    jobs = [(i, name, args) for i in args.episodes for name in args.names]
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(trial, jobs))
    summary = {
        name: summarize([r for r in rows if r["plan"] == name]) for name in args.names
    }
    write(
        args.out / args.cloth / "random.json",
        {
            "task": TASK,
            "revision": REV,
            "upstream": UPSTREAM,
            "summary": summary,
            "rows": rows,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
