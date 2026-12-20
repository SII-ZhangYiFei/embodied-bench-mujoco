"""Check the standalone household assets without the robot or the process model."""

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np


def inspect_model(path, row):
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(path)
    m = mj.MjModel.from_xml_path(str(path))
    d = mj.MjData(m)
    if m.nkey:
        mj.mj_resetDataKeyframe(m, d, m.key("start").id)
    mj.mj_forward(m, d)
    ids = m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]
    start = d.xpos[ids].copy()
    bodies = []
    for idx in ids:
        b = m.body(idx)
        indices = np.flatnonzero(
            (m.geom_bodyid == idx) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
        )
        density = None
        if (
            len(indices) == 1
            and m.geom_type[indices[0]] == mj.mjtGeom.mjGEOM_BOX
            and m.body_subtreemass[idx] == m.body_mass[idx]
        ):
            density = round(
                float(m.body_mass[idx] / (8 * np.prod(m.geom_size[indices[0]]))), 3
            )
        bodies.append(
            {
                "name": b.name,
                "root_g": round(1000 * m.body_mass[idx], 5),
                "total_g": round(1000 * m.body_subtreemass[idx], 5),
                "rho_box": density,
                "mu": sorted(set(m.geom_friction[indices, 0].tolist())),
                "inertia": m.body_inertia[idx].tolist(),
            }
        )
    depths = [float(row["initial_mm"])]
    travel = np.zeros(len(ids))
    for _ in range(200):
        mj.mj_step(m, d, nstep=5)
        mj.mj_forward(m, d)
        depths.append(float(-1000 * d.contact.dist.min(initial=0.0)))
        travel = np.maximum(travel, np.linalg.norm(d.xpos[ids] - start, axis=1))
        if d.warning.number.any() or not np.isfinite(d.qacc).all():
            raise ValueError(path)
    for b, dist, delta in zip(bodies, travel, d.xpos[ids] - start, strict=True):
        b["peak_mm"] = round(1000 * dist, 4)
        b["end_z_mm"] = round(1000 * delta[2], 4)
    return {
        "task": row["task"],
        "profile": row["profile"],
        "sha256": row["sha256"],
        "duration_s": round(d.time, 5),
        "peak_depth_mm": round(max(depths), 4),
        "bodies": bodies,
    }


def inspect_pair(args):
    path, task, rows = args
    left, right = [
        inspect_model(path / r["profile"] / (task + ".xml"), r) for r in rows
    ]
    for a, b in zip(left["bodies"], right["bodies"], strict=True):
        if a["name"] != b["name"] or min(a["inertia"] + b["inertia"]) <= 0:
            raise ValueError(task)
        np.testing.assert_allclose(
            np.array(a["inertia"]) * b["root_g"],
            np.array(b["inertia"]) * a["root_g"],
            rtol=1e-5,
            atol=1e-14,
        )
    return left, right


def inspect(path, output, workers):
    data = [
        {
            r["task"]: r
            for r in map(
                json.loads, (path / p / "manifest.jsonl").read_text().splitlines()
            )
        }
        for p in ("baseline", "reference")
    ]
    if data[0].keys() != data[1].keys():
        raise ValueError("different tasks")
    jobs = [(path, t, [d[t] for d in data]) for t in sorted(data[0])]
    with (
        mp.get_context("spawn").Pool(workers) as pool,
        gzip.GzipFile(filename=str(output), mode="wb", mtime=0) as f,
    ):
        for pair in pool.imap(inspect_pair, jobs):
            for r in pair:
                f.write(
                    (
                        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n"
                    ).encode()
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    inspect(a.root, a.output, a.workers)
