"""Isolate the 120 ms reset transient before grasping in the adult X5 rollout."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo
from examples.fold_transfer import transfer
from physics.fold_metrics import FoldMetrics
from physics.fold_scale_audit import FRESH


def place_near_table(e):
    """Translate the garment at reset to leave a positive 1 µm collision gap."""
    m, d = e.model, e.data
    old = d.flexvert_xpos.copy()
    if (
        e.cloth != "adult_ref"
        or d.time != 0
        or m.nq != 16 + 3 * 420
        or np.any(d.qvel)
        or np.any(d.qpos[16:])
        or not np.array_equal(m.flex_vertnum, [420, 420])
        or not np.allclose(m.flex_radius, [0.0012, 0.0003])
    ):
        raise ValueError("Expected a reset adult_ref garment")
    gap = old[:420, 2].min() - e.touch.height - m.flex_radius[0]
    dz = 1e-6 - gap
    d.qpos[18::3] = dz
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.flexvert_xpos, old + [0, 0, dz], atol=1e-12, rtol=0)
    return float(dz * 1000)


def probe(job):
    seed, near, root = job
    _, commands = transfer(seed, "loft")
    with RoboDojo(
        "fold_clothes", physics="reference", cloth="adult_ref", hardware_control=True
    ) as e:
        e.reset(seed)
        dz = place_near_table(e) if near else 0.0
        m, d = e.model, e.data
        metrics = FoldMetrics(e)
        e.observer = metrics.sample
        initial = hashlib.sha256(d.flexvert_xpos[:420].tobytes()).hexdigest()
        for command in commands[:3]:
            e.step(command)
            if (
                d.warning.number.any()
                or d.xfrc_applied.any()
                or d.qfrc_applied.any()
                or not np.isfinite(d.qpos).all()
            ):
                raise ValueError("Unexpected force or unstable dynamics")
        x = dict(zip(metrics.channels, map(np.array, zip(*metrics.rows)), strict=True))
        if len(x["time_s"]) != 240 or m.opt.timestep != 0.0005:
            raise ValueError("Expected 120 ms at 2 kHz")
        if not near and root is not None:
            with np.load(
                root / "loft" / str(seed) / "fold/metrics.npz", allow_pickle=False
            ) as f:
                for k, v in x.items():
                    np.testing.assert_array_equal(f[k][: len(v)], v)
            with np.load(
                root / "loft" / str(seed) / "fold/trace.npz", allow_pickle=False
            ) as tr:
                np.testing.assert_array_equal(tr["qpos"][2], d.qpos)
        load = x["table_N"]
        t = load.argmax()
        return {
            "episode": seed,
            "profile": "near" if near else "loft",
            "dz_mm": dz,
            "initial_vertices_sha256": initial,
            "metrics_sha256": hashlib.sha256(
                b"".join(x[k].tobytes() for k in FoldMetrics.channels)
            ).hexdigest(),
            "final_qpos_sha256": hashlib.sha256(d.qpos.tobytes()).hexdigest(),
            "initial_gap_mm": float(x["min_z_mm"][0] - 1000 * m.flex_radius[0]),
            "min_center_height_mm": float(x["min_z_mm"].min()),
            "max_overlap_mm": float(x["table_penetration_mm"].max()),
            "table_peak_N": float(load[t]),
            "peak_ms": float(1000 * x["time_s"][t]),
            "over_10N_ms": float((load > 10).sum() * 0.5),
            "final_20ms_N": float(load[-40:].mean()),
            "weight_N": float(e.touch.weight),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        help="Compare all original substeps with the full loft recordings",
    )
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    jobs = [(seed, near, args.root) for seed in FRESH for near in (False, True)]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(probe, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)
