"""Run in fresh processes with different PYTHONHASHSEED values."""

import hashlib
import json
import random

import numpy as np

from emb.libero import Libero
from physics.fair_libero import rng_fingerprint
from physics.libero_demo import pose_hash


def capture(draws, benchmark):
    with Libero("libero_spatial", 3, benchmark=benchmark) as e:
        e.reset(0)
        for _ in range(draws):
            random.random()
        np.random.uniform(size=draws)
        after = rng_fingerprint()
        e.step(e.neutral)
        obs = e.reset(1)
        img = e.render("agentview", size=256)
        return (
            pose_hash(e),
            e.model.body_pos.copy(),
            img,
            obs["object-state"].copy(),
            e.data.qpos.copy(),
            after == rng_fingerprint(),
        )


def probe(benchmark):
    a = capture(0, benchmark)
    for draws in (0, 512):
        b = capture(draws, benchmark)
        yield {
            "benchmark": benchmark,
            "draws": draws,
            "hash": b[0],
            "img_hash": hashlib.sha256(b[2].tobytes()).hexdigest(),
            "max_shift_mm": float(np.linalg.norm(a[1] - b[1], axis=1).max() * 1000),
            "pixel_diff_pct": float(100 * np.any(a[2] != b[2], axis=2).mean()),
            "obs_max": float(np.abs(a[3] - b[3]).max()),
            "qpos_max": float(np.abs(a[4] - b[4]).max()),
            "caller_preserved": b[5],
        }


if __name__ == "__main__":
    for mode in (False, True):
        for row in probe(mode):
            print(json.dumps(row, allow_nan=False))
