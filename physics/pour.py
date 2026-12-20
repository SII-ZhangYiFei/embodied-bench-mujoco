"""Prescribed inversion over a cup. Assess discharge, capture and lost mass."""

import json

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo


def test(mode, radius=0.007):
    with RoboDojo("pour_liquid_into_cup", physics=mode, parcel_radius=radius) as e:
        e.reset()
        s = e.pours[0]
        ids = s["ids"]
        m, d = e.model, e.data
        for _ in range(10):
            e.step(e.neutral)
        j = d.joint("bottle")
        before = (d.xpos[ids] - d.body("bottle").xpos).copy()
        cup = d.body("cup")
        pivot = cup.xpos + cup.xmat.reshape(3, 3) @ [s["x"], 0, s["z1"]]
        # Rotate bottle and contents together, centered 25 mm above the rim.
        pose = np.r_[pivot + [0, 0, 0.183], 0, 1, 0, 0]
        desired = pose[:3] + before * [1, -1, -1]
        for i, p in zip(ids, desired, strict=True):
            a = m.jnt_qposadr[m.body_jntadr[i]]
            b = m.jnt_dofadr[m.body_jntadr[i]]
            d.qpos[a : a + 3] = p - m.body_pos[i]
            d.qvel[b : b + 3] = 0
        for i in range(2000):
            j.qpos[:] = pose
            j.qvel[:] = 0
            mj.mj_step(m, d)
            if i % 40 == 39:
                e.evaluate()
        pts = (d.xpos[ids] - cup.xpos) @ cup.xmat.reshape(3, 3)
        pts[:, 0] -= s["x"]
        captured = (
            (np.linalg.norm(pts[:, :2], axis=1) < s["r"])
            & (pts[:, 2] < s["z1"])
            & (pts[:, 2] > s["z0"])
        )
        retained = (d.xpos[ids, 2] > pivot[2] + 0.025) & (
            np.linalg.norm(d.xpos[ids, :2] - pose[:2], axis=1) < 0.04
        )
        assert not d.warning.number.any() and not (retained & captured).any()
        return {
            "mode": mode,
            "radius_mm": radius * 1000,
            "grams": float(m.body_mass[ids].sum() * 1000),
            "parcels": len(ids),
            "retained": int(retained.sum()),
            "captured": int(captured.sum()),
            "outside": int((~retained & ~captured).sum()),
            "cup_up": float(cup.xmat[-1]),
        }


if __name__ == "__main__":
    print(
        json.dumps(
            [
                test(p, r)
                for r in (0.007, 0.006, 0.005, 0.004)
                for p in ("baseline", "reference")
            ],
            indent=2,
        )
    )
