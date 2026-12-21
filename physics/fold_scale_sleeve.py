"""Audit two development-only sleeve interventions separately from the paired panel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from emb.dojo import RoboDojo
from examples.dual_fold import read_plan
from examples.fold_scale_sleeve import reach
from physics.dojo_servo_jersey import collect, overlap
from physics.fold_scale import housing_context
from physics.fold_scale_audit import fingers, strict
from physics.fold_transfer import stages
from physics.fold_wrist import scan
from physics.strict_dojo_fold import decisions


def audit(root, seed, base):
    plan = root / "sleeve" / "plans" / str(seed) / "fold.csv"
    folder = root / "sleeve" / str(seed) / "fold"
    for actual, expected in zip(read_plan(plan), reach(seed), strict=True):
        np.testing.assert_array_equal(actual, expected)
    with housing_context(), TemporaryDirectory() as temp:
        out = Path(temp)
        for name in ("metrics.npz", "trace.npz", "strain.json", "judge.json"):
            (out / name).symlink_to((folder / name).resolve(strict=True))
        r = collect(plan, out, seed, True)
        decision, hw = decisions(folder / "trace.npz")
        if (
            not hw
            or decision["success"] != r["success"]
            or decision["score"] != r["score"]
            or decision["evaluated_steps"] != r["stop_step"]
        ):
            raise ValueError("Changed online decision")
        fixed = (
            "initial_vertices_sha256",
            "hardware_control",
            "mass_g",
            "gsm",
            "per_slide_limit_N",
            "steps",
            "samples",
        )
        if (
            base["episode"] != seed
            or base["profile"] != "housing"
            or any(r[k] != base[k] for k in fixed)
            or r["actions_sha256"] == base["actions_sha256"]
            or r["final_state_sha256"] == base["final_state_sha256"]
        ):
            raise ValueError("Unpaired baseline")
        fields = (
            "episode",
            "actions_sha256",
            "final_state_sha256",
            "stop_step",
            "success",
            "score",
            "verified_success",
            "physical_failures",
            "release_failures",
            "peak_N",
            "crossing_steps",
            "failed_criteria_at_stop",
            "paired_contact_during_carry",
            "peak_extension_pct",
            *fixed,
        )
        data = {k: r[k] for k in fields}
        data.update(profile="sleeve", overlap_25hz=overlap(folder, r, True))
        for p in ["housing", "sleeve"]:
            s = stages(root / p / str(seed) / "fold", seed, True)
            data[p + "_offset_mm"] = (
                s["mapped_offsets_at_stop_m"]["left_sleeve_x_m"] * 1000
            )
            if p == "sleeve":
                data["local_folded"] = s["local_folded"]
                data["final_highest_vertex_mm"] = s["final_highest_vertex_mm"]
        with (
            RoboDojo(
                "fold_clothes",
                physics="reference",
                cloth="adult_ref",
                hardware_control=True,
            ) as e,
            np.load(folder / "trace.npz", allow_pickle=False) as tr,
        ):
            e.reset(seed)
            wrist, _ = scan(e.model, e.data, tr["qpos"])
            rows = wrist["inside_vertices"]
            data.update(
                fingers=fingers(e.model, e.data, tr["qpos"]),
                wrist_inside_frames=len({r["frame"] for r in rows}),
                wrist_max_mm=max((r["depth_mm"] for r in rows), default=0.0),
            )
        data["strict"] = strict(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    index = {
        r["episode"]: r
        for r in map(json.loads, args.report.read_text().splitlines())
        if r["profile"] == "housing"
    }
    for seed in (1, 6):
        print(
            json.dumps(audit(args.root, seed, index[seed]), allow_nan=False), flush=True
        )
