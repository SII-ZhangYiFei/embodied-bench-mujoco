"""Validate all released picking_up_trash initial states and a synthetic goal."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.behavior import TASK, Behavior


def run(profile):
    with Behavior(TASK, physics=profile) as e:
        m, d = e.model, e.data
        drift = []
        for i in sorted(e.paths):
            e.reset(i)
            initial = np.stack([d.body(n).xpos.copy() for n in e.items])
            if any(e.inside(n) for n in e.cans):
                raise ValueError(("initial containment", i))
            for _ in range(10):
                _, _, ok, _, _ = e.step(e.neutral)
                if ok or not np.isfinite(d.qpos).all() or d.warning.number.any():
                    raise ValueError((i, d.warning.number))
            delta = np.stack([d.body(n).xpos for n in e.items]) - initial
            drift.append(float(np.max(np.linalg.norm(delta, axis=1)) * 1000))
            if i == 0:
                for cam in e.cameras:
                    assert np.ptp(e.render(cam, 96)) > 1
        e.reset(0)
        for i, n in enumerate(e.cans):
            a = i * 2 * np.pi / 3
            d.joint(n).qpos[:3] = d.body(e.bin).xpos + np.array(
                [0.055 * np.cos(a), 0.055 * np.sin(a), 0]
            )
            d.joint(n).qpos[3:] = [1, 0, 0, 0]
            mj.mj_forward(m, d)
            assert sum(e.inside(name) for name in e.cans) == i + 1
        e.reset(0)
        start = d.qpos.copy()
        for _ in range(10):
            e.step(np.r_[0.5, np.zeros(24)])
        dx = float(d.qpos[0] - start[0])
        assert dx > 0
        return {
            "profile": profile,
            "layouts": len(drift),
            "steps": 10,
            "max_drift_mm": max(drift),
            "median_drift_mm": float(np.median(drift)),
            "drift_over_5mm": sum(x > 5 for x in drift),
            "synthetic_inside_counts": [1, 2, 3],
            "base_displacement_m": dx,
        }


if __name__ == "__main__":
    results = [run(p) for p in ("baseline", "reference")]
    Path("docs/physics/behavior.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)
