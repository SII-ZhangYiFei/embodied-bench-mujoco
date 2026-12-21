"""Recheck paired fold motions, stage diagnostics and mapped online decisions."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb import cloth
from emb.dojo import RoboDojo
from examples.adult_fold import make_plan
from examples.dual_fold import read_plan
from examples.fold_transfer import PROFILES, transfer
from physics.dojo_servo_jersey import collect, overlap
from physics.fold_judge import Adapter
from physics.strict_dojo_fold import decisions

ALL = ("old", "hw", *PROFILES)


def stages(folder, seed, hardware):
    """Link marker motion and compressive contact histories at fixed plan times."""
    with (
        np.load(folder / "trace.npz", allow_pickle=False) as tr,
        np.load(folder / "metrics.npz", allow_pickle=False) as raw,
        RoboDojo(
            "fold_clothes",
            physics="reference",
            cloth="adult_ref",
            hardware_control=hardware,
        ) as env,
    ):
        env.reset(seed)
        adapter = Adapter(env)
        m, d = env.model, env.data
        q = tr["qpos"]
        judge = json.loads((folder / "judge.json").read_text())
        d.qpos[:] = q[judge["evaluated_steps"] - 1]
        mj.mj_kinematics(m, d)
        mj.mj_flex(m, d)
        if bool(cloth.folded(env)) != judge["local_folded"]:
            raise ValueError("Unmatched local fold decision")
        xy = d.flexvert_xpos[:, :2] @ env.axes
        offsets = {}
        for side, other in (("left", "right"), ("right", "left")):
            for mark, target in (
                ("sleeve", other + "_chest"),
                ("hem", side + "_shoulder"),
            ):
                label = side + "_" + mark
                offsets[label] = (
                    1000 * (xy[env.landmarks[label]] - xy[env.landmarks[target]])
                ).tolist()
        stop_home = bool(env.home())
        adapter.update()
        mapped = {
            k: float(v["value"])
            for k, v in adapter.diagnostics().items()
            if k.endswith("_m")
        }
        # Early lift, before cloth dragged by one side can raise the other.
        d.qpos[:] = q[354]
        mj.mj_kinematics(m, d)
        mj.mj_flex(m, d)
        hem = {
            side: float(
                1000
                * (d.flexvert_xpos[env.landmarks[side + "_hem"], 2] - env.touch.height)
            )
            for side in ("left", "right")
        }
        snapshots = {}
        for step in (75, 122, 135, 152, 168, 325, 342, 404, 481):
            d.qpos[:] = q[step - 1]
            mj.mj_kinematics(m, d)
            mj.mj_flex(m, d)
            adapter.update()
            snapshots[str(step)] = {
                "left_tip_mm": float(
                    1000 * (env.touch._tips(d)[0, 2] - env.touch.height)
                ),
                "left_sleeve_mm": float(
                    1000 * (adapter.position("left_sleeve")[2] - env.touch.height)
                ),
                "left_gap_mm": float(1000 * d.qpos[6:8].sum()),
            }
        # End of opening through the next grasp. Include wrist loads so
        # that a hook behind a spread pad cannot count as free release.
        labels = (("left", 132, 168), ("right", 245, 273))
        withdrawal = {}
        for side, start, end in labels:
            sl = slice(80 * start, 80 * end)
            load = raw[side + "_wrist_N"][sl] + raw[side + "_fingers_N"][sl]
            withdrawal[side] = {
                "peak_N": float(load.max()),
                "over_1N_ms": float((load > 1).sum() * 0.5),
            }
        metrics = {
            k: float(v["value"])
            for k, v in adapter.diagnostics().items()
            if k.endswith("_m")
        }
        return {
            "local_hem_heights_step355_mm": hem,
            "mapped_offsets_at_stop_m": mapped,
            "local_folded": judge["local_folded"],
            "local_home_at_stop": stop_home,
            "local_offsets_xy_at_stop_mm": offsets,
            "local_folded_final": bool(cloth.folded(env)),
            "final_highest_vertex_mm": float(
                1000 * (d.flexvert_xpos[:, 2].max() - env.touch.height)
            ),
            "snapshots": snapshots,
            "withdrawal": withdrawal,
            "final_offsets_m": metrics,
        }


def check(task):
    root, profile, seed = task
    hardware = profile != "old"
    folder = root / profile / str(seed) / "fold"
    plan = root / profile / "plans" / str(seed) / "fold.csv"
    generated = (
        transfer(seed, profile) if profile in PROFILES else make_plan("fold", seed)
    )
    for source, expected in zip(read_plan(plan), generated, strict=True):
        np.testing.assert_array_equal(source, expected)

    # Keep source traces read-only. The existing independent evidence
    # collector writes verification sidecars to its working directory.
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        for name in ("metrics.npz", "trace.npz", "strain.json", "judge.json"):
            (t / name).symlink_to((folder / name).resolve(strict=True))
        r = collect(plan, t, seed, hardware)
    judged, hw = decisions(folder / "trace.npz")
    if (
        hw != hardware
        or judged["score"] != r["score"]
        or judged["success"] != r["success"]
        or judged["evaluated_steps"] != r["stop_step"]
    ):
        raise ValueError("Unpaired online decision")
    return {
        "profile": profile,
        **{
            k: r[k]
            for k in (
                "episode",
                "hardware_control",
                "success",
                "score",
                "stop",
                "stop_step",
                "verified_success",
                "initial_vertices_sha256",
                "actions_sha256",
                "final_state_sha256",
                "steps",
                "samples",
                "mass_g",
                "per_slide_limit_N",
                "gsm",
                "events",
                "guard_held",
                "physical_failures",
                "release_failures",
                "failed_criteria_at_stop",
                "peak_N",
                "max_table_penetration_mm",
                "crossing_steps",
                "sampled_tail_gap_mm",
                "terminal_load_N",
                "terminal_support_error",
                "observed_after_stop_s",
                "paired_contact_during_carry",
                "lifted_both_sides",
                "peak_extension_pct",
            )
        },
        "hem_lift_mm": r["carry_finger_loads"]["hem"]["paired_height_mm"],
        "overlap_25hz": overlap(folder, r, hardware),
        **stages(folder, seed, hardware),
    }


def validate(rows):
    required = {(p, i) for p in ALL for i in range(1, 7)} | {
        ("lead", i) for i in range(7, 13)
    }
    if (
        len(rows) != len(required)
        or {(r["profile"], r["episode"]) for r in rows} != required
    ):
        raise ValueError("Incomplete panel")
    if len({r["initial_vertices_sha256"] for r in rows}) != 12:
        raise ValueError("Repeated starting layout")
    for i in range(1, 7):
        pair = [r for r in rows if r["episode"] == i]
        if (
            len({r["actions_sha256"] for r in pair}) != len(ALL) - 1
            or len({r["initial_vertices_sha256"] for r in pair}) != 1
            or len({r["actions_sha256"] for r in pair if r["profile"] in ("old", "hw")})
            != 1
        ):
            raise ValueError("Unpaired layout or reference plan")
    for r in rows:
        if (
            r["steps"] != 481
            or r["samples"] != 38480
            or r["gsm"] != 220
            or r["per_slide_limit_N"] != 4
            or r["hardware_control"] != (r["profile"] != "old")
            or r["verified_success"]
            and (not r["success"] or r["physical_failures"] or r["release_failures"])
        ):
            raise ValueError("Incorrect controller, duration or verification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", default=4, type=int)
    args = p.parse_args()
    jobs = [(args.root, profile, i) for profile in ALL for i in range(1, 7)]
    jobs.extend((args.root, "lead", i) for i in range(7, 13))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, jobs))
    validate(rows)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
