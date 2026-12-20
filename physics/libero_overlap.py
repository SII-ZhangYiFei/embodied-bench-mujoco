"""Measure dish overlap in the permitted sampling boxes at fixed, table-supported z."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.libero import Libero
from emb.libero_regions import regions


def probe():
    with Libero("pro_goal_07", 1, repair_clearance=True) as e:
        e.reset(0)
        m, d = e.model, e.data
        boxes = regions(e)
        (a, aa), (b, bb) = [
            next(v for k, v in boxes.items() if k.startswith("on:" + n + ":"))
            for n in ("akita_black_bowl_1", "plate_1")
        ]
        delta_low, delta_high = aa[0, 0] - bb[0, 1], aa[0, 1] - bb[0, 0]
        roots = m.body_rootid[m.geom_bodyid]
        i, j = m.jnt_qposadr[m.body_jntadr[[a, b]]]
        original = d.qpos.copy()
        # All pair distances depend only on relative XY, orientation and z.
        # For each feasible relative displacement build a legal absolute pair.
        depths = []
        for x in np.linspace(delta_low[0], delta_high[0], 41):
            for y in np.linspace(delta_low[1], delta_high[1], 41):
                delta = np.array([x, y])
                lo = np.maximum(aa[0, 0], bb[0, 0] + delta)
                hi = np.minimum(aa[0, 1], bb[0, 1] + delta)
                if np.any(lo > hi + 1e-12):
                    raise ValueError("empty intersection")
                d.qpos[i : i + 2] = (lo + hi) / 2
                d.qpos[j : j + 2] = d.qpos[i : i + 2] - delta
                mj.mj_fwdPosition(m, d)
                depths.append(
                    max(
                        (
                            -1000 * c.dist
                            for c in d.contact
                            if c.efc_address >= 0 and set(roots[c.geom]) == {a, b}
                        ),
                        default=0.0,
                    )
                )
        d.qpos[:] = original
        mj.mj_forward(m, d)
        return {
            "suite": "pro_goal_07",
            "task": 1,
            "episode": 0,
            "lower_mm": np.round(delta_low * 1000, 6).tolist(),
            "upper_mm": np.round(delta_high * 1000, 6).tolist(),
            "grid": 41,
            "count": len(depths),
            "over_5mm": sum(bool(v > 5) for v in depths),
            "min_mm": round(float(min(depths)), 5),
            "max_mm": round(float(max(depths)), 5),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(probe(), indent=2) + "\n")
