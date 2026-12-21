"""Compare the same 12 housing motions from two garment drop heights."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from emb.adult import pose
from emb.dojo import RoboDojo
from physics.fold_metrics import FoldMetrics
from physics.fold_near import capture
from physics.fold_scale import housing_context
from physics.fold_scale_audit import PAIRED, fingers, strict
from physics.fold_scale_settle import place_near_table
from physics.fold_wrist import scan

PROFILES = ("housing", "near")
SCALE = Path(__file__).resolve().parents[1] / "docs/physics/scale"


def indexed(file):
    rows = [json.loads(line) for line in (SCALE / file).read_text().splitlines()]
    index = {(r["profile"], r["episode"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate reference")
    return index


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_reset(e, folder, near):
    """Bind the actual translated state, not the nominal pattern used by the judge."""
    before = capture(e)
    dz = 0.0
    if near:
        dz = place_near_table(e)
        info = json.loads((folder / "near.json").read_text())
        if info["episode"] != e.episode or info["profile"] != "near":
            raise ValueError("Mismatched reset")
        for name in (
            "reset.npz",
            "trace.npz",
            "metrics.npz",
            "judge.json",
            "strain.json",
        ):
            if digest((folder / name).read_bytes()) != info["sha256"][name]:
                raise ValueError("Changed recording")
        with np.load(folder / "reset.npz", allow_pickle=False) as z:
            if z["episode"] != e.episode or z["dz_mm"] != dz:
                raise ValueError("Wrong recorded shift")
            for k, v in capture(e).items():
                np.testing.assert_array_equal(z[k], v)
            for k in ("ctrl", "qvel"):
                np.testing.assert_array_equal(z[k], before[k])
            expected = before["qpos"]
            expected[18::3] = dz / 1000
            np.testing.assert_allclose(z["qpos"], expected, rtol=0, atol=1e-15)
    return {
        "initial_vertices_sha256": digest(e.data.flexvert_xpos[:420].tobytes()),
        "initial_gap_mm": float(
            1000 * (e.data.flexvert_xpos[:420, 2].min() - e.touch.height)
            - 1000 * e.model.flex_radius[0]
        ),
        "dz_mm": dz,
    }


def opened_frame(q):
    """One-based first sample with all four slides open after the hem release starts."""
    hit = np.flatnonzero((q[404:, [6, 7, 14, 15]] >= 0.035).all(axis=1))
    return int(hit[0] + 405) if len(hit) else None


def loads(x, start):
    """2 kHz samples refer to integration starts, including the left endpoint."""
    sl = slice(start * 80, None)
    table = x["table_N"][sl]
    t = int(table.argmax())
    return {
        "samples": len(table),
        "peak_N": {
            k[:-2]: float(v[sl].max()) for k, v in x.items() if k.endswith("_N")
        },
        "table_peak_ms": float(x["time_s"][sl][t] * 1000),
        "table_over_10N_ms": float(np.sum(table > 10) * 0.5),
        "max_table_penetration_mm": float(x["table_penetration_mm"][sl].max()),
        "min_center_height_mm": float(x["min_z_mm"][sl].min()),
        "below_table_ms": float(np.sum(x["min_z_mm"][sl] < 0) * 0.5),
    }


def contact_scope(m, d, q, wrists, crossings, start):
    """25 Hz geometry, including the position at the start of the window."""
    rows = [r for r in wrists["inside_vertices"] if r["frame"] >= start]
    crossing = [i for i in crossings if i >= start]
    boxes = fingers(m, d, q[start - 1 :])
    for record in boxes.values():
        if "frame" in record:
            record["frame"] += start - 1
    return {
        "crossing_frames": len(crossing),
        "first_crossing": min(crossing, default=None),
        "last_crossing": max(crossing, default=None),
        "wrist_inside_frames": len({r["frame"] for r in rows}),
        "wrist_max_mm": max((r["depth_mm"] for r in rows), default=0.0),
        "wrist_hull_frames": {
            k: sum(i >= start for i in v)
            for k, v in wrists["hull_contact_frames"].items()
        },
        "fingers": boxes,
    }


def post_overlap(m, d, q, start):
    best = {"depth_mm": 0.0}
    for frame, state in enumerate(q[start - 1 :], start):
        d.qpos[:] = state
        mj.mj_fwdPosition(m, d)
        if not d.ncon:
            continue
        c = d.contact
        i = int(c.dist.argmin())
        depth = float(-1000 * c.dist[i])
        if depth > best["depth_mm"]:
            names = [
                m.body(int(m.geom_bodyid[g])).name if g >= 0 else f"flex{f}"
                for g, f in zip(c.geom[i], c.flex[i], strict=True)
            ]
            best = {"depth_mm": depth, "frame": frame, "pair": names}
    return best


def audit(job):
    from physics.fold_transfer import check

    root, profile, seed = job
    if seed not in PAIRED or profile not in PROFILES:
        raise ValueError("Unexpected layout or profile")
    folder = (root / profile / str(seed) / "fold").resolve(strict=True)
    with housing_context(), TemporaryDirectory() as td:
        # Reuse the prior judge and its exact check of the loft trajectory.
        view = Path(td) / "loft"
        view.mkdir()
        (view / "plans").symlink_to((root / "loft/plans").resolve(strict=True))
        (view / str(seed)).symlink_to(folder.parent)
        r = check((Path(td), "loft", seed))
        fields = (
            "episode",
            "hardware_control",
            "steps",
            "samples",
            "gsm",
            "mass_g",
            "per_slide_limit_N",
            "success",
            "score",
            "verified_success",
            "local_folded",
            "actions_sha256",
            "final_state_sha256",
            "guard_held",
            "stop_step",
            "physical_failures",
            "release_failures",
            "failed_criteria_at_stop",
            "mapped_offsets_at_stop_m",
            "paired_contact_during_carry",
            "lifted_both_sides",
            "peak_extension_pct",
            "overlap_25hz",
            "final_highest_vertex_mm",
            "terminal_load_N",
            "terminal_support_error",
            "sampled_tail_gap_mm",
        )
        shift, angle = pose(seed)
        data = {k: r[k] for k in fields}
        data.update(
            profile=profile,
            xy_mm=(shift * 1000).tolist(),
            yaw_deg=float(np.rad2deg(angle)),
        )
        with (
            RoboDojo(
                "fold_clothes",
                physics="reference",
                cloth="adult_ref",
                hardware_control=True,
            ) as e,
            np.load(folder / "trace.npz", allow_pickle=False) as tr,
            np.load(folder / "metrics.npz", allow_pickle=False) as metrics,
        ):
            e.reset(seed)
            data.update(check_reset(e, folder, profile == "near"))
            m, d = e.model, e.data
            q = tr["qpos"]
            x = {k: metrics[k] for k in FoldMetrics.channels}
            data["prefix_metrics_sha256"] = digest(
                b"".join(a[:240].tobytes() for a in x.values())
            )
            data["prefix_qpos_sha256"] = digest(q[2].tobytes())
            data.update(loads(x, 0))
            data["after_120ms"] = loads(x, 3)
            if (
                r["peak_N"] != data["peak_N"]
                or r["max_table_penetration_mm"] != data["max_table_penetration_mm"]
            ):
                raise ValueError("Peak mismatch")
            wrist, _ = scan(m, d, q)
            data.update(contact_scope(m, d, q, wrist, r["crossing_steps"], 1))
            frame = opened_frame(q)
            data.update(opened_frame=frame, after_open=None)
            if frame and frame < len(q):
                data["after_open"] = {
                    **loads(x, frame),
                    **contact_scope(m, d, q, wrist, r["crossing_steps"], frame),
                    "overlap_25hz": post_overlap(m, d, q, frame),
                }
            data["strict"] = strict(data)
    return data


def validate(rows):
    main = indexed("fold.jsonl")
    prefixes = indexed("fold-settle.jsonl")
    expected = {(p, i) for i in PAIRED for p in PROFILES}
    if (
        len(rows) != len(expected)
        or {(r["profile"], r["episode"]) for r in rows} != expected
    ):
        raise ValueError("Missing or repeated experiment")
    for k in ("initial_vertices_sha256", "final_state_sha256"):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError("Repeated state")
    for r in rows:
        seed = r["episode"]
        base = main["housing", seed]
        near = r["profile"] == "near"
        prefix = prefixes["near" if near else "loft", seed]
        fixed = (
            "episode",
            "actions_sha256",
            "hardware_control",
            "steps",
            "samples",
            "gsm",
            "mass_g",
            "per_slide_limit_N",
            "xy_mm",
            "yaw_deg",
        )
        if any(r[k] != base[k] for k in (fixed if near else base.keys())):
            raise ValueError("Changed housing reference or paired commands")
        if any(
            r[k] != prefix[k]
            for k in ("initial_vertices_sha256", "dz_mm", "initial_gap_mm")
        ) or (
            r["prefix_metrics_sha256"] != prefix["metrics_sha256"]
            or r["prefix_qpos_sha256"] != prefix["final_qpos_sha256"]
        ):
            raise ValueError("Reset does not reproduce the 120 ms probe")
        if (
            r["strict"] != strict(r)
            or r["verified_success"]
            and (
                not r["success"]
                or r["physical_failures"]
                or r["release_failures"]
                or r["crossing_frames"]
            )
        ):
            raise ValueError("Inconsistent fold decision")
        if r["after_120ms"]["samples"] != r["samples"] - 240:
            raise ValueError("Unexpected 120 ms window")
        tail = r["after_open"]
        start = r["opened_frame"]
        if start is None or start == r["steps"]:
            if tail is not None:
                raise ValueError("Unexpected post-opening samples")
            continue
        if (
            start < 405
            or tail["samples"] != r["samples"] - 80 * start
            or tail["crossing_frames"] > r["crossing_frames"]
        ):
            raise ValueError("Unexpected post-opening interval")
        for window in (r["after_120ms"], tail):
            if (
                any(v > r["peak_N"][k] for k, v in window["peak_N"].items())
                or window["max_table_penetration_mm"] > r["max_table_penetration_mm"]
            ):
                raise ValueError("Window peak exceeds full trajectory")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = [(args.root, k, seed) for seed in PAIRED for k in PROFILES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit, jobs))
    validate(rows)
    for row in rows:
        print(json.dumps(row, allow_nan=False))
