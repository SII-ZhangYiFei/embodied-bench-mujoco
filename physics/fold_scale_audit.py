"""Recompute X5 folding decisions, wrist penetration and finger box intersections.

The static check uses 25 Hz snapshots of the main cloth mid-surface. It does not
subtract the contact radius from measured penetration, or alter the simulator.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from emb.adult import pose
from emb.dojo import RoboDojo
from physics.fold_scale import housing_context
from physics.fold_wrist import scan

SEEN = tuple(range(1, 7))
FRESH = tuple(range(13, 33))
PAIRED = FRESH[:12]
GROUPS = {"loft": SEEN + FRESH, "housing": SEEN + PAIRED}


def triangle_box_depth(triangles, half):
    """Maximum depth of any point of each triangle inside a solid axis-aligned box.

    For p inside, depth = min(half - abs(p)). Shrink all six faces inward at the
    same rate t. The last intersecting box gives the deepest point. For each
    separating axis n, its projected radius decreases at rate ||n||_1. The
    complete set of axes stays constant during shrinking, giving an exact bound
    without a sampling grid. Return 0 for disjoint or just touching geometry.
    """
    triangles = np.asarray(triangles, dtype=float)
    half = np.asarray(half, dtype=float)
    if (
        triangles.ndim != 3
        or triangles.shape[1:] != (3, 3)
        or half.shape != (3,)
        or not np.all(np.isfinite(triangles))
        or not np.all(np.isfinite(half) & (half > 0))
    ):
        raise ValueError("Expected finite triangles and positive box half sizes")
    n = len(triangles)
    edges = np.roll(triangles, -1, axis=1) - triangles
    axes = np.concatenate(
        [
            np.broadcast_to(np.eye(3), (n, 3, 3)),
            np.cross(edges[:, 0], edges[:, 1])[:, None],
            np.cross(edges[:, :, None], np.eye(3)[None, None]).reshape(n, 9, 3),
        ],
        axis=1,
    )
    weight = np.abs(axes)
    norm = weight.sum(axis=2)
    projection = axes @ triangles.transpose(0, 2, 1)
    support = np.maximum(projection.min(2), -projection.max(2))
    clearance = weight @ half - support
    bound = np.divide(
        clearance, norm, out=np.full_like(clearance, np.inf), where=norm > 0
    )
    return np.clip(bound.min(1), 0, half.min())


def finger_boxes(m):
    roles = {}
    for side in ("left", "right"):
        for j in (7, 8):
            link = f"{side}_link{j}"
            ids = np.flatnonzero(
                (m.geom_bodyid == m.body(link).id)
                & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
            )
            if len(ids) != 3 or np.any(m.geom_type[ids] != mj.mjtGeom.mjGEOM_BOX):
                raise ValueError("Expected three finger boxes")
            (pad,) = ids[m.geom_priority[ids] == 2]
            core = m.geom(f"{side}_core{j}").id
            (base,) = [g for g in ids if g not in (core, pad)]
            # Exclude only the recessed backup, entirely inside the root.
            if not (
                np.all(m.geom_size[core] < m.geom_size[base])
                and np.array_equal(m.geom_pos[core], m.geom_pos[base])
                and np.array_equal(m.geom_quat[core], m.geom_quat[base])
            ):
                raise ValueError("Backing is not nested")
            roles[pad] = (link, "pad")
            roles[base] = (link, "base")
    return roles


def fingers(m, d, q):
    boxes = finger_boxes(m)
    gs = np.array(list(boxes))
    start = m.flex_elemdataadr[0]
    ids = m.flex_elem[start : start + 3 * m.flex_elemnum[0]].reshape(-1, 3)
    if (
        m.flex_dim[0] != 2
        or m.flex_vertnum[0] != 420
        or ids.min() < 0
        or ids.max() >= 420
    ):
        raise ValueError("Expected the adult shirt surface")
    lo = m.flex_vertadr[0]
    hits = {
        k: {
            "frames": 0,
            "over_1mm": 0,
            "over_5mm": 0,
            "peak_mm": 0.0,
            "vertex_peak_mm": 0.0,
        }
        for k in ("pad", "base")
    }
    for frame, state in enumerate(q, 1):
        d.qpos[:] = state
        mj.mj_kinematics(m, d)
        mj.mj_flex(m, d)
        points = d.flexvert_xpos[lo : lo + 420]
        # The boxes are rigidly attached. Use body transforms; no forward
        # dynamics are needed and geom_xpos may still refer to a previous frame.
        bs = m.geom_bodyid[gs]
        body = (points[None] - d.xpos[bs, None]) @ d.xmat[bs].reshape(-1, 3, 3)
        if frame == 1 and not np.allclose(
            m.geom_quat[gs], [1, 0, 0, 0], rtol=0, atol=1e-12
        ):
            raise ValueError("Expected link-aligned finger boxes")
        local = body - m.geom_pos[gs, None]
        best = dict.fromkeys(hits, 0.0)
        for p, g in zip(local, gs, strict=True):
            half = m.geom_size[g]
            if np.any((p.min(0) >= half) | (p.max(0) <= -half)):
                continue
            link, role = boxes[g]
            r = hits[role]
            vertex_depth = (half - np.abs(p)).min(1).max(initial=0.0)
            r["vertex_peak_mm"] = max(r["vertex_peak_mm"], float(1000 * vertex_depth))
            tris = p[ids]
            candidate = np.flatnonzero(
                ((tris.min(1) < half) & (tris.max(1) > -half)).all(1)
            )
            if not len(candidate):
                continue
            depth = triangle_box_depth(tris[candidate], half)
            i = depth.argmax()
            if depth[i] + 1e-10 < vertex_depth:
                raise ValueError("Triangle depth below vertex bound")
            mm = float(depth[i] * 1000)
            best[role] = max(best[role], mm)
            if mm > r["peak_mm"]:
                r.update(peak_mm=mm, frame=frame, element=int(candidate[i]), body=link)
        for role, value in best.items():
            hits[role]["frames"] += int(value > 1e-6)
            hits[role]["over_1mm"] += int(value > 1)
            hits[role]["over_5mm"] += int(value > 5)
    return hits


def audit(job):
    # Import lazily so saved reports can be checked without benchmark assets.
    from physics.fold_transfer import check

    root, profile, seed = job
    if profile not in GROUPS or seed not in GROUPS[profile]:
        raise ValueError("Outside the preregistered panel")
    folder = (root / profile / str(seed)).resolve(strict=True)
    ctx = housing_context() if profile == "housing" else nullcontext()
    with ctx, TemporaryDirectory() as td:
        # Both experiments use exactly the same loft commands. The existing
        # verifier validates their bytes against the original planner.
        view = Path(td) / "loft"
        view.mkdir()
        (view / "plans").symlink_to((root / "loft/plans").resolve(strict=True))
        (view / str(seed)).symlink_to(folder)
        r = check((Path(td), "loft", seed))
        with (
            RoboDojo(
                "fold_clothes",
                physics="reference",
                cloth="adult_ref",
                hardware_control=True,
            ) as e,
            np.load(folder / "fold/trace.npz", allow_pickle=False) as tr,
        ):
            e.reset(seed)
            m, d = e.model, e.data
            q = tr["qpos"]
            if (
                len(q) != 481
                or hashlib.sha256(q[-1].tobytes()).hexdigest()
                != r["final_state_sha256"]
            ):
                raise ValueError("Wrong trace")
            wrists, _ = scan(m, d, q)
            boxes = fingers(m, d, q)
    rows = wrists["inside_vertices"]
    shift, theta = pose(seed)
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
        "initial_vertices_sha256",
        "actions_sha256",
        "final_state_sha256",
        "guard_held",
        "stop_step",
        "physical_failures",
        "release_failures",
        "failed_criteria_at_stop",
        "peak_N",
        "paired_contact_during_carry",
        "lifted_both_sides",
        "peak_extension_pct",
        "overlap_25hz",
        "max_table_penetration_mm",
        "final_highest_vertex_mm",
    )
    result = {k: r[k] for k in fields}
    result.update(
        profile=profile,
        xy_mm=(shift * 1e3).tolist(),
        yaw_deg=float(np.rad2deg(theta)),
        fingers=boxes,
        wrist_inside_frames=len({row["frame"] for row in rows}),
        wrist_max_mm=max((row["depth_mm"] for row in rows), default=0.0),
        crossing_frames=len(r["crossing_steps"]),
    )
    result["strict"] = strict(result)
    return result


def strict(r):
    return bool(
        r["verified_success"]
        and r["local_folded"]
        and r["overlap_25hz"]["depth_mm"] <= 5
        and r["wrist_inside_frames"] == 0
    )


def validate(rows):
    index = {(r["profile"], r["episode"]): r for r in rows}
    required = {(k, i) for k, seeds in GROUPS.items() for i in seeds}
    if set(index) != required or len(index) != len(rows):
        raise ValueError("Missing or duplicate episodes")
    if len({r["initial_vertices_sha256"] for r in rows}) != len(GROUPS["loft"]):
        raise ValueError("Nonunique layout")
    if len({r["final_state_sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated final state, check for duplicated trajectories")
    for r in rows:
        base = index["loft", r["episode"]]
        shift, theta = pose(r["episode"])
        if not (
            np.allclose(shift * 1000, r["xy_mm"], atol=1e-10, rtol=0)
            and abs(np.rad2deg(theta) - r["yaw_deg"]) < 1e-10
        ):
            raise ValueError("Incorrect seeded pose")
        for k in (
            "initial_vertices_sha256",
            "actions_sha256",
            "xy_mm",
            "yaw_deg",
            "mass_g",
        ):
            if base[k] != r[k]:
                raise ValueError("Unpaired input")
        if (
            r["steps"] != 481
            or r["samples"] != 38480
            or r["gsm"] != 220
            or not r["hardware_control"]
            or r["per_slide_limit_N"] != 4
            or r["strict"] != strict(r)
            or set(r["fingers"]) != {"base", "pad"}
            or (
                r["verified_success"]
                and (
                    not r["success"]
                    or r["physical_failures"]
                    or r["release_failures"]
                    or r["crossing_frames"]
                )
            )
        ):
            raise ValueError("Unexpected settings or decision")
        for f in r["fingers"].values():
            if not (
                0 <= f["over_5mm"] <= f["over_1mm"] <= f["frames"] <= 481
                and 0 <= f["vertex_peak_mm"] <= f["peak_mm"] + 1e-7
            ):
                raise ValueError("Inconsistent box diagnostics")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    jobs = [(args.root, k, i) for k, seeds in GROUPS.items() for i in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit, jobs))
    validate(rows)
    for row in rows:
        print(json.dumps(row, allow_nan=False))
