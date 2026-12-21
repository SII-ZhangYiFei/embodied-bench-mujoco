"""Optional standalone X5 wrist collision experiment. Does not alter the standard scene."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from emb import dojo
from physics.dojo_servo_jersey import overlap, trial


def partition(triangles, axis, cuts):
    """All vertices of every clipped triangle, including points on both sides of each cut."""
    p = triangles.reshape(-1, 3)
    a = p
    b = np.roll(triangles, 1, axis=1).reshape(-1, 3)
    buffers = []
    for u in cuts:
        crosses = ((a[:, axis] < u) & (b[:, axis] > u)) | (
            (a[:, axis] > u) & (b[:, axis] < u)
        )
        x = a[crosses]
        d = b[crosses] - x
        buffers.append(x + d * ((u - x[:, axis]) / d[:, axis])[:, None])
    bounds = [-np.inf, *cuts, np.inf]
    buffers = [p[:0], *buffers, p[:0]]
    for i in range(len(bounds) - 1):
        mask = (p[:, axis] >= bounds[i]) & (p[:, axis] <= bounds[i + 1])
        yield np.unique(np.concatenate([p[mask], buffers[i], buffers[i + 1]]), axis=0)


def components(path):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "32dca4ededcf3215163207b9aea1046114ae59921555d1e068ee46fa6e53915e"
    ):
        raise ValueError("Expected the pinned link6.STL")
    raw = np.fromfile(path, dtype="(3,)<f4,(3,3)<f4,<u2", offset=84)
    tri = raw["f1"].astype(float)
    v, f = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    graph = coo_matrix(
        (np.ones(f.size), (f, np.roll(f.reshape(-1, 3), 1, axis=1).ravel())),
        shape=(len(v), len(v)),
    )
    n, label = connected_components(graph, directed=False)
    counts = np.bincount(label)
    if (
        len(tri) != 12874
        or n != 6
        or sorted(counts) != [394, 664, 791, 803, 1720, 1979]
    ):
        raise ValueError("Unexpected X5A wrist collision mesh")
    for k, count in enumerate(counts):
        sub = tri[label[f.reshape(-1, 3)[:, 0]] == k]
        # In link6 coordinates the carrier's outer rails are 5 mm and
        # end stops 12 mm from the midplane. Keep a 0.1 mm allowance.
        if count == 791:
            yield from partition(sub, 2, (-0.0121, -0.0051, 0.0051, 0.0121))
        # Split the bracket between the 12.5 mm nose and 17 mm lugs.
        elif count == 394:
            yield from partition(sub, 2, (-0.015, 0.015))
        else:
            yield v[label == k]


def decompose(xml):
    root = ET.fromstring(xml)
    src = root.find(".//mesh[@name='link6']")
    asset = root.find("asset")
    parts = list(components(Path(src.get("file"))))
    for i, vertices in enumerate(parts):
        ET.SubElement(
            asset,
            "mesh",
            name=f"wrist_piece_{i}",
            vertex=" ".join(map(str, vertices.ravel())),
            inertia="convex",
        )
    for side in ("left", "right"):
        body = root.find(f".//body[@name='{side}_link6']")
        g = body.find("./geom[@mesh='link6']")
        if body.find("inertial") is None:
            raise ValueError("Explicit inertials required")
        for i in range(len(parts)):
            ET.SubElement(
                body,
                "geom",
                **{**g.attrib, "mesh": f"wrist_piece_{i}", "rgba": "0 0 0 0"},
            )
        g.set("contype", "0")
        g.set("conaffinity", "0")
    return ET.tostring(root, encoding="unicode")


def split_scene(*args, **kwargs):
    from emb.x5 import scene

    xml, targets = scene(*args, **kwargs)
    return decompose(xml), targets


def wrist_contacts(env, positions):
    """Replay geometry only. Count each frame once even at a hull seam."""
    m, d = env.model, env.data
    wrists = {m.body(side + "_link6").id for side in ("left", "right")}
    depths = []
    peak = {}
    for frame, q in enumerate(positions, 1):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        best = 0.0
        c = d.contact
        for j in np.flatnonzero(
            (c.flex == 0).any(axis=1) & (c.geom.max(axis=1) >= 0) & (c.dist < 0)
        ):
            b = int(m.geom_bodyid[c.geom[j].max()])
            if b not in wrists:
                continue
            best = max(best, float(-1000 * c.dist[j]))
            if best > peak.get("depth_mm", 0):
                peak = {
                    "depth_mm": best,
                    "frame": frame,
                    "body": m.body(b).name,
                    "element": int(c.elem[j].max()),
                }
        depths.append(best)
    return {
        "peak": peak,
        "frames": len(depths),
        "over_5mm": sum(x > 5 for x in depths),
        "touching": sum(x > 0 for x in depths),
    }


def check_pair(old, new):
    """Both compiled models must have the same robot and garment parameters."""
    for attr in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "actuator_biasprm",
        "actuator_gainprm",
        "actuator_forcerange",
        "actuator_ctrlrange",
        "dof_damping",
        "flex_radius",
        "flex_friction",
        "flex_elem",
        "qpos0",
    ):
        np.testing.assert_array_equal(getattr(old, attr), getattr(new, attr))
    for side in ("left", "right"):
        i = old.body(side + "_link6").id
        before = np.flatnonzero(
            (old.geom_bodyid == i) & ((old.geom_contype | old.geom_conaffinity) != 0)
        )
        after = np.flatnonzero(
            (new.geom_bodyid == i) & ((new.geom_contype | new.geom_conaffinity) != 0)
        )
        if len(before) != 1 or len(after) != 12:
            raise ValueError("Unexpected wrist")
        for attr in (
            "geom_friction",
            "geom_contype",
            "geom_conaffinity",
            "geom_condim",
            "geom_solref",
            "geom_solimp",
            "geom_priority",
            "geom_margin",
            "geom_gap",
        ):
            np.testing.assert_array_equal(
                getattr(new, attr)[after],
                np.repeat(getattr(old, attr)[before], len(after), axis=0),
            )


def measure(folder, episode, *, counterfactual=False):
    """A counterfactual uses both models at identical snapshots of an original rollout."""
    from contextlib import ExitStack

    from examples.fold_transfer import transfer

    def environment():
        return dojo.RoboDojo(
            "fold_clothes",
            physics="reference",
            cloth="adult_ref",
            hardware_control=True,
        )

    with np.load(folder / "trace.npz", allow_pickle=False) as tr:
        if (
            str(tr["task"]) != "fold_clothes"
            or int(tr["episode"]) != episode
            or not bool(tr["hardware_control"])
            or str(tr["cloth"]) != "adult_ref"
            or len(tr["qpos"]) != 481
        ):
            raise ValueError("Unexpected trace")
        phase, commands = transfer(episode, "lead")
        np.testing.assert_array_equal(tr["actions"], commands)
        np.testing.assert_array_equal(tr["stage"], phase)
        q = tr["qpos"]
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite state")
        if hashlib.sha256((folder / "metrics.npz").read_bytes()).hexdigest() != str(
            tr["metrics_sha256"]
        ):
            raise ValueError("Wrong wrist channels")
    with np.load(folder / "metrics.npz", allow_pickle=False) as data:
        load = np.maximum(data["left_wrist_N"], data["right_wrist_N"])
        if len(load) != 38480 or not np.isfinite(load).all():
            raise ValueError("Incomplete loads")
        result = {
            "episode": episode,
            "positions_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
            "final_state_sha256": hashlib.sha256(q[-1].tobytes()).hexdigest(),
            "peak_wrist_N": float(load.max()),
            "wrist_over_1N_ms": float(0.5 * (load > 1).sum()),
        }
    with ExitStack() as stack:
        if counterfactual:
            old = stack.enter_context(environment())
            old.reset(episode)
        stack.enter_context(patch.object(dojo, "scene", split_scene))
        new = stack.enter_context(environment())
        new.reset(episode)
        if counterfactual:
            check_pair(old.model, new.model)
            np.testing.assert_array_equal(old.data.qpos, new.data.qpos)
            result["single"] = wrist_contacts(old, q)
        result["pieces"] = wrist_contacts(new, q)
    return result


def summarize(row, folder):
    """Verify the independent online mapping before writing a compact result."""
    from physics.strict_dojo_fold import decisions

    with patch.object(dojo, "scene", split_scene):
        judged, hardware = decisions(folder / "trace.npz")
    if (
        not hardware
        or not row["hardware_control"]
        or row["score"] != judged["score"]
        or row["success"] != judged["success"]
        or row["stop_step"] != judged["evaluated_steps"]
    ):
        raise ValueError("Online judge mismatch")
    audit = measure(folder, row["episode"])
    if audit["final_state_sha256"] != row["final_state_sha256"]:
        raise ValueError("Different rollout")
    keys = (
        "actions_sha256",
        "initial_vertices_sha256",
        "hardware_control",
        "score",
        "success",
        "verified_success",
        "stop",
        "stop_step",
        "peak_extension_pct",
        "physical_failures",
        "release_failures",
        "mass_g",
        "gsm",
        "per_slide_limit_N",
        "steps",
        "samples",
        "max_table_penetration_mm",
        "overlap_25hz",
    )
    return {
        **audit,
        "local_folded": judged["local_folded"],
        **{k: row[k] for k in keys},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("episode", type=int)
    p.add_argument(
        "--geometry",
        action="store_true",
        help="Read old trace snapshots in OUTPUT; no simulation step or score",
    )
    args = p.parse_args()
    from examples.dual_fold import read_plan
    from examples.fold_transfer import transfer

    for actual, expected in zip(
        read_plan(args.plan), transfer(args.episode, "lead"), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    digest = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    if args.geometry:
        reference = json.loads((args.output / "judge.json").read_text())["replay"]
        if digest != reference["actions_sha256"]:
            raise ValueError("Different plan")
        row = measure(args.output, args.episode, counterfactual=True)
        if row["final_state_sha256"] != reference["final_state_sha256"]:
            raise ValueError("Different trajectory")
        row["actions_sha256"] = digest
    else:
        if (args.output / "trace.npz").exists():
            raise FileExistsError("Choose an unused output directory")
        # Isolated CLI process only. All upstream diagnostics use the same
        # per-process scene factory for the duration of the replay.
        with patch.object(dojo, "scene", split_scene):
            row = trial(args.plan, args.output, args.episode, True)
            row["overlap_25hz"] = overlap(args.output, row, True)
        row = summarize(row, args.output)
    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
