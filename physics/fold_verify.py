"""Additional evidence for a fold, separate from the upstream trigger score."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.adult import RANDOMIZED, SIZED
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter, evaluate
from physics.fold_metrics import FoldMetrics
from physics.hem_clearance import triangle_gap_m
from physics.sewn_audit import audit

# Local diagnostics for the small shirt on the fixed horizontal table.
# They are not part of the RoboDojo criteria.
HOLD_S = 0.40
ROBOT_N = 0.01
SUPPORT_TOL = 0.15
DRIFT_MM = 5.0
SPEED_M_S = 0.02


def check_series(data, frames, dt):
    stride = round(0.04 / dt)
    n = frames * stride
    for key in FoldMetrics.channels:
        vals = data[key]
        if vals.shape != (n,) or not np.isfinite(vals).all():
            raise ValueError(f"Bad contact channel {key}")
        if key.endswith("_N") and vals.min() < -1e-8:
            raise ValueError(f"Negative normal load {key}")
    if not np.allclose(data["time_s"], np.arange(n) * dt, atol=1e-7, rtol=0):
        raise ValueError("Expected a continuous audit from reset")
    return stride


def decide(record):
    """A stable release cannot clear an earlier mesh failure."""
    reasons = []
    if not record["upstream_success"]:
        reasons.append("upstream_failed")
    if record["observed_s"] < HOLD_S - 1e-7:
        reasons.append("short_observation")
    if record["failed_geometry_steps"]:
        reasons.append("lost_geometry")
    if record["gate_failed_steps"]:
        reasons.append("gripper_or_home")
    if record["robot_peak_N"] > ROBOT_N:
        reasons.append("robot_support")
    if record["worst_support_error"] > SUPPORT_TOL:
        reasons.append("table_support")
    if record["com_drift_mm"] > DRIFT_MM or record["peak_com_speed_m_s"] > SPEED_M_S:
        reasons.append("moving")
    physical = []
    if record["crossing_steps"]:
        physical.append("cloth_crossing")
    if record["arm_contact"]:
        physical.append("arm_contact")
    if record["min_vertex_above_table_mm"] < 0:
        physical.append("below_table")
    return {
        "release_pass": not reasons,
        "release_failures": reasons,
        "mesh_and_contact_pass": not physical,
        "physical_failures": physical,
        "verified_success": not (reasons or physical),
    }


def clearance_bound(m, d, arm_geoms):
    """Lower bound in metres from arm collision boxes to the shirt, including shell radii.

    Each rotated local AABB is enclosed in a world AABB. A zero gap is
    inconclusive because two bounding boxes can overlap without contact.
    """
    bounds = m.geom_aabb[arm_geoms]
    rotation = d.geom_xmat[arm_geoms].reshape(-1, 3, 3)
    center = d.geom_xpos[arm_geoms] + np.einsum("ijk,ik->ij", rotation, bounds[:, :3])
    extents = np.einsum("ijk,ik->ij", np.abs(rotation), bounds[:, 3:])
    vertices = d.flexvert_xpos
    delta = np.maximum(center - vertices.max(0), vertices.min(0) - center)
    gap = np.maximum(0, delta - extents - m.flex_radius.max())
    return float(np.linalg.norm(gap, axis=1).min())


def verify(folder):
    return verify_evidence(folder)[0]


def verify_evidence(folder):
    """Return verification, mesh audit and score recomputed from raw evidence."""
    folder = Path(folder)
    source = folder / "trace.npz"
    metrics = folder / "metrics.npz"
    with np.load(source, allow_pickle=False) as tr:
        if (
            "metrics_sha256" in tr
            and str(tr["metrics_sha256"])
            != hashlib.sha256(metrics.read_bytes()).hexdigest()
        ):
            raise ValueError("Contact channels do not match trace")
        variant = str(tr["cloth"])
        hardware_control = bool(tr.get("hardware_control", False))
        if variant not in (
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            raise ValueError("Expected a dual-panel trace")
        qpos, qvel, ctrl = (tr[k] for k in ("qpos", "qvel", "ctrl"))
    n = len(qpos)
    if n < 1 or n > 500:
        raise ValueError("Expected 1 to 500 steps")
    # Never trust the score or pre-computed collision counts in a sidecar JSON.
    report = evaluate(source)
    first = report["evaluated_steps"] - 1
    mesh = audit(source)
    with (
        np.load(metrics, allow_pickle=False) as raw,
        RoboDojo(
            report["task"],
            physics="reference",
            cloth=variant,
            hardware_control=hardware_control,
        ) as e,
    ):
        e.reset(report["episode"])
        m, d = e.model, e.data
        adapter = Adapter(e)
        dt = float(m.opt.timestep)
        series = {k: raw[k] for k in FoldMetrics.channels}
        stride = check_series(series, n, dt)
        # Include the last integration sample of the trigger itself.
        interval = slice((first + 1) * stride - 1, None)
        load = sum(
            series[part + "_N"]
            for part in ("left_fingers", "right_fingers", "left_wrist", "right_wrist")
        )
        peak = float(load[interval].max())
        ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
        masses = m.body_mass[ids]
        weight = float(masses.sum() * -m.opt.gravity[2])
        table = series["table_N"].reshape(n, stride)
        support = table[first + 1 :].mean(axis=1)
        if not len(support):
            support = table[first:, -1]
        worst = float(np.abs(support / weight - 1).max())
        centers = []
        speeds = []
        failed = []
        gates = []
        robot = np.array(
            [m.body(i).name.startswith(("left_", "right_")) for i in m.geom_bodyid]
            + [False]
        )
        tail = max(0, n - 1 - round(HOLD_S / 0.04))
        arm_geoms = np.flatnonzero(
            robot[:-1] & ((m.geom_contype | m.geom_conaffinity) != 0)
        )
        whole_gap = gap = np.inf
        link_peaks = {}
        # Recompute all arm/garment contacts, including links outside the pad and wrist channels.
        for i in range(min(first, tail), n):
            d.qpos[:], d.qvel[:], d.ctrl[:] = qpos[i], qvel[i], ctrl[i]
            d.time = (i + 1) * 0.04
            mj.mj_forward(m, d)
            c = d.contact
            active = (
                (c.efc_address >= 0)
                & (c.flex >= 0).any(axis=1)
                & robot[c.geom.max(axis=1)]
            )
            if i >= tail:
                bound = clearance_bound(m, d, arm_geoms)
                whole_gap = min(whole_gap, bound)
                if variant in RANDOMIZED:
                    bound = max(bound, triangle_gap_m(m, d, arm_geoms))
                    # The wrist channels miss sleeves resting against a fixed base.
                    links = m.geom_bodyid[c.geom[active].max(axis=1)]
                    forces = d.efc_force[c.efc_address[active]]
                    for link in np.unique(links):
                        name = m.body(link).name
                        link_peaks[name] = max(
                            link_peaks.get(name, 0.0),
                            float(forces[links == link].sum()),
                        )
                gap = min(gap, bound)
            if i < first:
                continue
            adapter.update()
            if not all(item["passed"] for item in adapter.diagnostics().values()):
                failed.append(i + 1)
            if not all(
                adapter.reward_manager.check_once(c, 0)
                for c in (*adapter.gate, *adapter.homes)
            ):
                gates.append(i + 1)
            peak = max(peak, float(d.efc_force[c.efc_address[active]].sum()))
            centers.append(
                np.average(d.flexvert_xpos[: len(ids)], weights=masses, axis=0)
            )
            vel = d.qvel[m.body_dofadr[ids, None] + np.arange(3)]
            speeds.append(np.linalg.norm(np.average(vel, weights=masses, axis=0)))
        drift = np.linalg.norm(np.asarray(centers) - centers[0], axis=1).max()
        record = {
            "cloth": variant,
            "upstream_score": report["score"],
            "upstream_success": report["success"],
            "trigger_or_stop_step": first + 1,
            "frames": n,
            "observed_s": (n - first - 1) * 0.04,
            "failed_geometry_steps": failed,
            "gate_failed_steps": gates,
            "robot_peak_N": peak,
            **(
                {
                    "whole_shirt_gap_mm": whole_gap * 1000,
                    "sampled_tail_link_peak_N": link_peaks,
                }
                if variant in RANDOMIZED
                else {}
            ),
            "sampled_tail_gap_mm": gap * 1000,
            "worst_support_error": worst,
            "com_drift_mm": float(drift * 1000),
            "peak_com_speed_m_s": float(max(speeds)),
            "crossing_steps": (
                np.flatnonzero(mesh["strict_crossings_per_frame"]) + 1
            ).tolist(),
            "arm_contact": bool(np.any(series["inter_arm_contact"])),
            "min_vertex_above_table_mm": float(series["min_z_mm"].min()),
            "final_state_sha256": hashlib.sha256(qpos[-1].tobytes()).hexdigest(),
        }
        return {**record, **decide(record)}, mesh, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(verify(args.folder), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n")
    print(result)
