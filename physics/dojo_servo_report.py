"""Validate and summarize X5A paired calibration runs without exporting actions."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np


def comparison(b, h, fields):
    return {
        "trials": len(b),
        "steps_per_control": sum(r["frames"] for r in b),
        "both": sum(p["success"] and q["success"] for p, q in zip(b, h, strict=True)),
        "only_previous": sum(
            p["success"] and not q["success"] for p, q in zip(b, h, strict=True)
        ),
        "only_hardware": sum(
            q["success"] and not p["success"] for p, q in zip(b, h, strict=True)
        ),
        **{
            label: {
                "success": sum(x["success"] for x in group),
                **(
                    {
                        "misses": dict(
                            sorted(
                                Counter(k for x in group for k in x["misses"]).items()
                            )
                        )
                    }
                    if "misses" in group[0]
                    else {}
                ),
                "trials_with_warnings": sum(bool(x["warnings"]) for x in group),
                **{
                    f: dict(
                        zip(
                            ("median", "p95", "max"),
                            np.percentile(
                                [x[f] for x in group], [50, 95, 100]
                            ).tolist(),
                            strict=True,
                        )
                    )
                    for f in fields
                },
            }
            for label, group in (("previous", b), ("hardware", h))
        },
    }


def aligned(rows):
    grouped = {}
    checks = {}
    for row in rows:
        i = row["episode"]
        identity = (row["command_sha256"], row["frames"], row["task"])
        if checks.setdefault(i, identity) != identity:
            raise ValueError("Mismatched source")
        group = grouped.setdefault((row["task"], row["physics"], row["control"]), {})
        if i in group:
            raise ValueError("Duplicate episode")
        group[i] = row
    results = {}
    for task in sorted({k[0] for k in grouped}):
        pool = {r["episode"] for r in rows if r["task"] == task}
        results[task] = {}
        for phy in ("baseline", "reference"):
            b = grouped.get((task, phy, phy), {})
            h = grouped.get((task, phy, "hardware"), {})
            if b.keys() != pool or h.keys() != pool:
                raise ValueError("Unpaired sample")
            results[task][phy] = comparison(
                [b[i] for i in sorted(pool)],
                [h[i] for i in sorted(pool)],
                ("arm_rmse_rad", "grip_rmse_frac", "depth_mm", "peak_normal_N"),
            )
    if not rows or len(rows) != 4 * len(checks):
        raise ValueError("Unexpected groups")
    return results


def fixed(rows, previous):
    records = {
        x["episode"]: x
        for x in previous
        if x["physics"] == "baseline" and x.get("control", "baseline") == "baseline"
    }
    b, h = [], []
    for row in rows:
        old = records[row["episode"]]
        if (
            row.get("control", "hardware") != "hardware"
            or old.get("source_sha256", old.get("sha256")) != row["sha256"]
            or any(row[f] != old[f] for f in ("steps", "layout_sha256", "task"))
        ):
            raise ValueError("Layout or source mismatch")
        for g, r in [(b, old), (h, row)]:
            g.append(
                dict(
                    r,
                    frames=r["steps"],
                    success=r["success_final"],
                    depth_mm=1000 * r["max_depth_m"],
                )
            )
    if len({r["task"] for r in h}) != 34 or len(h) != 34:
        raise ValueError("Incomplete stress run")
    result = comparison(b, h, ("arm_rmse_rad", "grip_rmse_frac", "depth_mm"))
    for name, group in [("previous", b), ("hardware", h)]:
        result[name]["support_failed"] = [
            r["task"] for r in group if r["support_failed"]
        ]
    return result


def jersey(folder, old, original):
    from .dojo_servo_jersey import overlap

    table = []
    for r in old:
        if (
            r["cloth"] != "adult_ref"
            or r["episode"] < 1
            or r["plan"] not in ("fold", "lift")
        ):
            continue
        seed, plan = r["episode"], r["plan"]
        if seed > 6 and plan == "fold":
            continue
        new = json.loads((folder / f"{seed}-{plan}.log").read_text())
        if not new.get("hardware_control"):
            raise ValueError("Wrong hardware trial")
        if any(
            r[f] != new[f]
            for f in (
                "initial_vertices_sha256",
                "actions_sha256",
                "steps",
                "episode",
                "plan",
                "cloth",
            )
        ):
            raise ValueError("Garment trial mismatch")
        keys = [
            "success",
            "score",
            "verified_success",
            "physical_failures",
            "peak_extension_pct",
            "crossing_frames_25hz",
            "max_table_penetration_mm",
            "peak_N",
            "failed_criteria_at_stop",
            "release_failures",
            "lifted_both_sides",
            "lift_and_clear",
            "lift_and_active_recovery",
            "active_attempted",
            "active_aborted",
            "active_recovery_verified",
            "terminal_load_N",
            "guard_held",
            "sampled_tail_link_peak_N",
            "sampled_tail_gap_mm",
        ]
        table.append(
            {
                "seed": seed,
                "plan": plan,
                "steps": r["steps"],
                **{
                    name: {
                        **{k: t[k] for k in keys},
                        "paired_height_mm": t["carry_finger_loads"]["hem"][
                            "paired_height_mm"
                        ],
                    }
                    for name, t in [("previous", r), ("hardware", new)]
                },
            }
        )
        if plan == "fold":
            table[-1]["previous"]["overlap_25hz"] = overlap(
                original / "adult_ref" / str(seed) / plan, r, False
            )
            table[-1]["hardware"]["overlap_25hz"] = overlap(
                folder / str(seed) / plan, new, True
            )
    if len({(r["plan"], r["seed"]) for r in table}) != 18 or len(table) != 18:
        raise ValueError("Missing garment data")
    return table


def partner(previous, hardware):
    def key(r):
        return r["task"], r["physics"], r["shape"], r["case"], r["steps"]

    if len({key(r) for r in previous}) != 694 or len(previous) != 694:
        raise ValueError("Incomplete partner replay")
    summary = {}
    for r, s in zip(previous, hardware, strict=True):
        if key(r) != key(s) or r.get("hardware_control") or not s["hardware_control"]:
            raise ValueError("Unpaired support cases")
        bucket = (
            summary.setdefault(r["task"], {})
            .setdefault(r["physics"], {})
            .setdefault(r["shape"], Counter())
        )
        bucket.update(
            trials=1,
            steps=r["steps"],
            previous_pass=int(r["ok"]),
            hardware_pass=int(s["ok"]),
            new_pass=int(s["ok"] and not r["ok"]),
            lost_pass=int(r["ok"] and not s["ok"]),
            warnings=r["warnings"] + s["warnings"],
        )
    return summary


def fixture(previous, hardware):
    def key(r):
        return (
            r["effort_per_slide_N"],
            r["closed_slide_target_mm"],
            r["coupon_width_mm"],
            r["pad_friction"],
            r["samples"],
        )

    if (
        len({key(r) for r in previous["trials"]}) != 36
        or len(previous["trials"]) != 36
        or not hardware["hardware_control"]
    ):
        raise ValueError("Incomplete fixture sweep")
    summary = {}
    for r, s in zip(previous["trials"], hardware["trials"], strict=True):
        if key(r) != key(s):
            raise ValueError("Unpaired fixture cases")
        for mode, row in (("previous", r), ("hardware", s)):
            group = summary.setdefault(int(row["effort_per_slide_N"]), {}).setdefault(
                mode, Counter()
            )
            group.update(
                trials=1, held=int(row["held"]), released=int(row["released_on_floor"])
            )
            for f in (
                "peak_actuator_N",
                "peak_finger_normal_N",
                "peak_empty_hand_gap_speed_m_s",
            ):
                group[f] = max(group[f], row[f])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--jersey", action="store_true")
    p.add_argument("--kitchens", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--partner", action="store_true")
    p.add_argument("--original-dir", type=Path)
    a = p.parse_args()

    def rows(filename):
        return list(map(json.loads, (a.folder / filename).read_text().splitlines()))

    out = {"aligned": aligned(rows("x5demos.jsonl"))}
    if a.partner:
        out["support_arm"] = partner(
            rows("x5peer-baseline.jsonl"), rows("x5peer.jsonl")
        )
    if a.bench:
        out["step_response"] = json.loads((a.folder / "x5steps.json").read_text())
        out["load_fixture"] = fixture(
            json.loads((a.folder / "x5bench.json").read_text()),
            json.loads((a.folder / "x5bench--hardware-control.json").read_text()),
        )
    if a.fixed:
        if (a.folder / "x5original.jsonl").is_file():
            out["layout_0_stress"] = fixed(
                rows("x5fixed.jsonl"), rows("x5original.jsonl")
            )
        else:
            with gzip.open("docs/physics/dojo-demo/replays.jsonl.gz") as f:
                out["layout_0_stress"] = fixed(
                    rows("x5fixed.jsonl"), map(json.loads, f)
                )
    if a.jersey:
        old = []
        for src in ["results", "heldout"]:
            path = a.folder / f"{src}.json"
            if not path.exists():
                path = Path(f"docs/physics/fabric/jersey/{src}.json")
            old.extend(json.loads(path.read_text())["trials"])
        out["jersey"] = jersey(
            a.folder / "jersey", old, a.original_dir or a.folder / "original"
        )
        centered = [
            json.loads((a.folder / f"x5fold{suffix}.log").read_text())
            for suffix in ("", "--hardware")
        ]
        if (
            centered[0]["plan_sha256"] != centered[1]["plan_sha256"]
            or [x["hardware"] for x in centered] != [False, True]
            or any(x["steps"] != 481 for x in centered)
        ):
            raise ValueError("Unpaired center check")
        out["center_diagnostic"] = [
            {
                **{
                    k: r[k]
                    for k in (
                        "hardware",
                        "steps",
                        "success",
                        "score",
                        "peak_slider_N",
                        "depth_mm",
                        "warnings",
                    )
                },
                "max_extension": r["strain"]["max_extension"],
            }
            for r in centered
        ]
    if a.kitchens:
        out["kitchens"] = []
        for version in ("02", "365"):
            pair = [
                json.loads(
                    (a.folder / f"cp{version}{suffix}.log").read_text().splitlines()[-1]
                )
                for suffix in ("", "--hardware")
            ]
            if (
                [x["hardware"] for x in pair] != [False, True]
                or any(x["version"] != version for x in pair)
                or pair[0]["start_sha256"] != pair[1]["start_sha256"]
            ):
                raise ValueError("Kitchen reset mismatch")
            out["kitchens"].extend(pair)
    print(json.dumps(out, indent=2, allow_nan=False))
