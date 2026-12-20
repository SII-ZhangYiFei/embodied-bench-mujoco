"""Validate paired loss replays and separate physical, controller and outcome evidence."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from physics.libero_force_report import (
    LIMITS,
    ROOT,
    read,
    stats,
)
from physics.libero_force_report import summary as force_summary
from physics.libero_loss import MODES, OMIT


def symptom(row):
    """Observable goal and motion differences, not inferred root causes."""
    baseline = row["baseline"]
    guard = row["guarded"]
    if guard["first"] is not None:
        return "transient_success"
    if any(f.startswith(("open:", "close:")) for f in guard["failed"]):
        return "drawer_predicate"
    if baseline["max_rise_mm"] < 20:
        return "planar_transfer"
    if guard["max_rise_mm"] < baseline["max_rise_mm"] / 2:
        return "reduced_lift"
    return "unmet_placement"


def summarize(rows, paired, *, components=False):
    modes = OMIT if components else MODES
    expected = {
        k
        for k, r in paired.items()
        if r["baseline"]["final"] and not r["guarded"]["final"]
    }
    if not rows or set(rows) != expected:
        raise ValueError("Expected all and only the lost episodes")
    outcomes = {}
    for k, r in rows.items():
        src = paired[k]
        if any(r[t] != src[t] for t in ("steps", "action_sha256", "accepted")):
            raise ValueError(f"Changed demo metadata: {k}")
        for mode in modes:
            a = r[mode]
            if (
                a["start"] != src["baseline"]["start"]
                or a["rejected"]
                or a["samples"] != 25 * r["steps"]
            ):
                raise ValueError(f"Incomplete or mismatched replay: {k}/{mode}")
            if mode in ("baseline", "guarded") and any(
                src[mode][f] != a[f] for f in ("first", "final", "peaks", "above")
            ):
                raise ValueError(f"Archive mismatch: {k}/{mode}")
            if components:
                skipped = {
                    "without_approach": ("approaches",),
                    "without_pressure": ("brakes", "unloads"),
                    "without_joint": ("joint_brakes",),
                }[mode]
                if any(a["guard"][f] for f in skipped):
                    raise ValueError(f"Unexpected intervention: {k}/{mode}")
                if (
                    mode == "without_joint"
                    and not src["guarded"]["guard"]["joint_brakes"]
                    and any(a[f] != v for f, v in src["guarded"].items())
                ):
                    raise ValueError(f"Unexpected change without joint brake: {k}")
            if bool(a["failed"]) == a["final"]:
                raise ValueError(f"Goal mismatch: {k}/{mode}")
            for name, limit in LIMITS.items():
                p = a["peaks"][name]
                if not (
                    0 <= p["value"] < float("inf")
                    and 0 < p["sample"] <= a["samples"]
                    and 0 <= a["above"][name] <= a["samples"]
                    and bool(a["above"][name]) == (p["value"] > limit)
                ):
                    raise ValueError(f"Invalid contact peak: {k}/{mode}/{name}")
    for mode in modes:
        data = [r[mode] for r in rows.values()]
        outcomes[mode] = {
            "first": sum(x["first"] is not None for x in data),
            "final": sum(x["final"] for x in data),
            "final_without_excursion": sum(
                x["final"] and not any(x["above"].values()) for x in data
            ),
            "any_excursion": sum(any(x["above"].values()) for x in data),
            "above": {name: sum(x["above"][name] > 0 for x in data) for name in LIMITS},
            "samples": sum(x["samples"] for x in data),
        }
    if components:
        return {
            "episodes": len(rows),
            "outcomes": outcomes,
            "restored_without_approach_and_separately_without_pressure": sum(
                r["without_approach"]["final"] and r["without_pressure"]["final"]
                for r in rows.values()
            ),
            "none_restored": sum(
                not any(r[m]["final"] for m in OMIT) for r in rows.values()
            ),
            "original_joint_braking": sum(
                paired[k]["guarded"]["guard"]["joint_brakes"] > 0 for k in rows
            ),
        }
    return {
        "episodes": len(rows),
        "unique_actions": len({r["action_sha256"] for r in rows.values()}),
        "outcomes": outcomes,
        "strict_start_accepted": sum(r["accepted"] for r in rows.values()),
        "hand_precedes_object_5mm": sum(
            r["hand"]["first_5mm"] is not None
            and r["hand"]["first_5mm"] < r["object"]["first_5mm"]
            for r in rows.values()
            if r["object"] and r["object"]["first_5mm"] is not None
        ),
        "lost_bilateral_contact_at_boundaries": sum(
            bool(r["baseline"].get("two_finger_count"))
            and not r["guarded"]["two_finger_count"]
            for r in rows.values()
        ),
        "by_family": {
            family: {
                "losses": len(cases),
                **{
                    mode: sum(r[mode]["final"] for r in cases)
                    for mode in ("contact_only", "control_only")
                },
            }
            for family in ("libero", "pro", "plus")
            if (cases := [r for k, r in rows.items() if k[0].startswith(family + "_")])
        },
        "isolated_success_contact_control": dict(
            Counter(
                "".join(
                    str(int(r[m]["final"])) for m in ("contact_only", "control_only")
                )
                for r in rows.values()
            )
        ),
        "symptoms": dict(Counter(map(symptom, rows.values()))),
        "hand_peak_displacement_median_mm": float(
            np.median([r["hand"]["peak_mm"] for r in rows.values()])
        ),
        "object_count": sum(bool(r["object"]) for r in rows.values()),
        "object_final_displacement_median_mm": float(
            np.median([r["object"]["final_mm"] for r in rows.values() if r["object"]])
        ),
        "first_approach_by_first_intervention": sum(
            (x := r["guarded"]["first_intervention"]).get("approaches")
            == min(x.values(), default=-1)
            for r in rows.values()
        ),
    }


def light_summary(rows, paired):
    """Pair all three modes; do not promote a favorable retry into a first attempt."""
    if rows.keys() != paired.keys():
        raise ValueError("Incomplete light-grasp comparison")
    scopes = {r["scope"] for r in rows.values()}
    if len(scopes) != 1 or not scopes <= {"close", "ungated"}:
        raise ValueError("Mixed or invalid light-grasp scope")
    scope = scopes.pop()
    baseline_light = {}
    for k, r in rows.items():
        old = paired[k]
        if any(r[t] != old[t] for t in ("steps", "action_sha256", "accepted")):
            raise ValueError(f"Changed light-grasp demo metadata: {k}")
        trial = r["light_grasp"]
        guard = trial["guard"].copy()
        count = guard.pop("light_grasp_relaxations")
        if count < 0 or (not count and dict(trial, guard=guard) != old["guarded"]):
            raise ValueError(f"Unexpected divergence without intervention: {k}")
        baseline_light[k] = dict(r, baseline=old["baseline"], guarded=trial)

    measures = force_summary(baseline_light)
    for group, result in measures.items():
        ids = [k for k in rows if group == "all" or k[0].startswith(group + "_")]
        result["scope"] = scope
        result["light_grasp"] = result.pop("guarded")
        result["guarded"] = stats([paired[k] for k in ids])["guarded"]
        result["relaxation_episodes"] = sum(
            rows[k]["light_grasp"]["guard"]["light_grasp_relaxations"] > 0 for k in ids
        )
        result["original_losses_with_relaxation"] = sum(
            paired[k]["baseline"]["final"]
            and not paired[k]["guarded"]["final"]
            and rows[k]["light_grasp"]["guard"]["light_grasp_relaxations"] > 0
            for k in ids
        )
        result["runtime_rejection_changed"] = sum(
            rows[k]["light_grasp"]["rejected"] != paired[k]["guarded"]["rejected"]
            for k in ids
        )
        result["gained_vs_baseline"] = result.pop("gained")
        result["lost_vs_baseline"] = result.pop("lost")
        # Preserve separately scored variants while identifying repeated inputs.
        result["unique_actions"] = len({rows[k]["action_sha256"] for k in ids})
        transitions = Counter()
        changes = []
        for k in sorted(ids):
            b = paired[k]["baseline"]["final"]
            g = paired[k]["guarded"]["final"]
            light = rows[k]["light_grasp"]["final"]
            transitions[f"{int(b)}{int(g)}{int(light)}"] += 1
            if g != light:
                changes.append(
                    {
                        "key": list(k),
                        "baseline": b,
                        "guarded": g,
                        "light_grasp": light,
                        "action_sha256": rows[k]["action_sha256"],
                    }
                )
        result["final_transition_baseline_guard_light"] = dict(transitions)
        result["changed_vs_guard"] = changes
        result["gained_vs_guard"] = transitions["001"] + transitions["101"]
        result["lost_vs_guard"] = transitions["010"] + transitions["110"]
        result["recovered_original_losses"] = transitions["101"]
    return measures


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument(
        "--components", action="store_true", help="Validate one-at-a-time ablations"
    )
    profiles.add_argument(
        "--light-grasp",
        action="store_true",
        help="Validate all low-load finger approach transfers",
    )
    args = p.parse_args()
    rows = read(args.reports)
    paired = read([ROOT / "force/replay.jsonl.gz"])
    if args.light_grasp:
        summary = light_summary(rows, paired)
        name = report = summary["all"]["scope"]
    elif args.components:
        summary = summarize(rows, paired, components=True)
        name, report = "components", "components"
    else:
        summary = summarize(rows, paired)
        name, report = "loss", "summary"
        for r in rows.values():
            r["symptom"] = symptom(r)
    args.out.mkdir(exist_ok=True, parents=True)
    raw = "".join(json.dumps(rows[k], allow_nan=False) + "\n" for k in sorted(rows))
    (args.out / f"{name}.jsonl.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
    (args.out / f"{report}.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
