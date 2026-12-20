"""Paired, seeded adult jersey experiments with separate fold and release denominators."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from emb.adult import RANDOMIZED, REFERENCE, pattern
from examples.dual_fold import replay
from physics.adult_report import check
from physics.fold_verify import HOLD_S, ROBOT_N, SUPPORT_TOL
from physics.random_fold import write
from physics.sewn_audit import edges_of

BASELINE = "adult_fine_220"


def evidence(folder, plan, mode, seed):
    row = check(folder, plan)
    if row["cloth"] != mode or row["episode"] != seed:
        raise ValueError("Unexpected profile or pose")
    write(folder / "size.json", row)
    verification = json.loads((folder / "verification.json").read_text())
    with np.load(folder / "trace.npz", allow_pickle=False) as tr:
        points, triangles, *_ = pattern(mode, seed)
        # Count snapshots, not the 2 kHz geometry peak already in size.json.
        edges = edges_of(triangles)
        frames = tr["qpos"][:, 16:].reshape(-1, len(points), 3) + points

        def length(p):
            return np.linalg.norm(
                p[..., edges[:, 0], :] - p[..., edges[:, 1], :], axis=-1
            )

        stretch = length(frames) / length(points) - 1
        peak = stretch.max(axis=1)
        if abs(peak.max() - row["max_extension_at_25hz"]) > 1e-6:
            raise ValueError("Inconsistent 25 Hz geometry")
    hem = row["carry_finger_loads"]["hem"]
    both_up = hem["paired_height_mm"] >= 100
    clear = bool(
        not row["physical_failures"]
        and not row["guard_held"]
        and row["steps"] * 0.04 >= HOLD_S
        and row["terminal_load_N"] <= ROBOT_N
        and row["terminal_support_error"] <= SUPPORT_TOL
        and row["sampled_tail_gap_mm"] > 0
    )
    # Count any renewed hand support after a claimed clearance. Keep it
    # separate from the existing terminal hold verifier for comparability.
    cleared = [e["cleared_s"] for e in row["events"] if "cleared_s" in e]
    reload_peak = None
    if cleared:
        with np.load(folder / "metrics.npz", allow_pickle=False) as data:
            signal = sum(
                data[k + "_N"]
                for k in ("left_fingers", "right_fingers", "left_wrist", "right_wrist")
            )
            reload_peak = float(signal[data["time_s"] >= min(cleared)].max(initial=0))
    active = row["active_recovery_verified"]
    if active and not clear:
        raise ValueError("Impossible recovery record")
    return {
        **row,
        "final_shape": json.loads((folder / "judge.json").read_text())["metrics"][
            "final"
        ],
        "crossing_steps": verification["crossing_steps"],
        "sampled_tail_link_peak_N": verification["sampled_tail_link_peak_N"],
        "whole_shirt_gap_mm": verification["whole_shirt_gap_mm"],
        "coarse_only_active_verified": bool(
            both_up and active and verification["whole_shirt_gap_mm"] > 0
        ),
        "observed_after_stop_s": verification["observed_s"],
        "min_vertex_above_table_mm": verification["min_vertex_above_table_mm"],
        "peak_extension_pct": 100 * row["integration_strain"]["max_extension"],
        "frames_above_25pct_25hz": int((peak > 0.25).sum()),
        "frames_above_30pct_25hz": int((peak > 0.30).sum()),
        "p99_per_frame_peak_pct_25hz": float(np.percentile(peak, 99) * 100),
        "lifted_both_sides": bool(both_up),
        "lift_and_clear": bool(both_up and clear),
        "lift_and_active_recovery": bool(both_up and active),
        "post_clear_peak_N": reload_peak,
        "no_recontact": bool(
            both_up and active and reload_peak is not None and reload_peak <= ROBOT_N
        ),
    }


def summarize(rows):
    """Do not pool a centered design case or unrelated interventions with random trials."""
    groups = {}
    pairs = {}
    for row in rows:
        mode, seed, plan = row["cloth"], row["episode"], row["plan"]
        if seed <= 0:
            raise ValueError("Expected only positive random seeds")
        identity = (row["initial_vertices_sha256"], row["actions_sha256"])
        if pairs.setdefault((seed, plan), identity) != identity:
            raise ValueError("Paired poses or actions differ")
        group = groups.setdefault((mode, plan), {})
        if seed in group:
            raise ValueError("Duplicate trial")
        group[seed] = row
    if not groups or len({tuple(sorted(g)) for g in groups.values()}) != 1:
        raise ValueError("Different or absent seed sets")
    result = {}
    for (mode, plan), group in groups.items():
        trials = list(group.values())
        if len({x["initial_vertices_sha256"] for x in trials}) != len(trials):
            raise ValueError("Repeated pose")

        def count(key, trials=trials):
            return sum(bool(x[key]) for x in trials)

        peaks = [x["peak_extension_pct"] for x in trials]
        result.setdefault(mode, {})[plan] = {
            "trials": len(trials),
            **(
                {
                    "reward_pass": count("success"),
                    "score_100": sum(t["score"] == 100 for t in trials),
                    "verified_full_score": sum(
                        t["score"] == 100 and t["verified_success"] for t in trials
                    ),
                    "verified_fold": count("verified_success"),
                }
                if plan == "fold"
                else {}
            ),
            "lifted_both_sides": count("lifted_both_sides"),
            "lift_and_clear": count("lift_and_clear"),
            "triggered": count("guard_triggered"),
            "active_attempted": count("active_attempted"),
            "coarse_only_active_verified": count("coarse_only_active_verified"),
            "active_verified": count("lift_and_active_recovery"),
            "active_without_recontact": count("no_recontact"),
            "active_aborted": count("active_aborted"),
            "guard_held": count("guard_held"),
            "median_peak_pct": float(np.median(peaks)),
            "worst_peak_pct": max(peaks),
            "physical_failures": count("physical_failures"),
            "trials_over_30pct": sum(x > 30 for x in peaks),
            "max_inter_arm_ms": max(x["inter_arm_ms"] for x in trials),
        }
    return result


def trial(job):
    root, mode, seed, name, collect = job
    folder = root / mode / str(seed) / name
    plan = root / "plans" / str(seed) / (name + ".csv")
    if not collect:
        replay(plan, folder, mode, audit=True, episode=seed, measure_strain=True)
    return evidence(folder, plan, mode, seed)


def main():
    from examples.adult_fold import write_plans

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/jersey/v2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(7)))
    parser.add_argument(
        "--modes", nargs="+", choices=RANDOMIZED, default=[BASELINE, REFERENCE]
    )
    parser.add_argument(
        "--plans",
        nargs="+",
        choices=["fold", "lift", "stress"],
        default=["fold", "lift"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Revalidate existing traces without rerunning dynamics",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (
        any(len(set(v)) != len(v) for v in (args.seeds, args.modes, args.plans))
        or min(args.seeds) < 0
        or args.workers < 1
    ):
        parser.error("Supply distinct seeds, modes and plans and at least one worker")
    jobs = []
    for seed in args.seeds:
        if not args.collect:
            write_plans(args.root / "plans" / str(seed), seed)
        for name in args.plans:
            for mode in args.modes:
                jobs.append((args.root, mode, seed, name, args.collect))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial, jobs))
    randomized = [r for r in rows if r["episode"] > 0]
    result = {"random": summarize(randomized) if randomized else {}, "trials": rows}
    write(args.out or args.root / "results.json", result)
    print(json.dumps(result["random"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
