"""Inspect source landmarks and test independent motion of the two panels."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from emb import cloth, cotton
from emb.assets import layout, layout_count
from emb.dojo import RoboDojo
from emb.dojo_assets import folder

from .fold_judge import project
from .sewn_audit import topology


def inspect_layouts(mode="sewn"):
    summary = []
    for task in ("fold_clothes", "fold_clothes_random"):
        for i in range(layout_count(task)):
            description = json.loads(layout(task, i).read_text())
            o = description["Garment"]["Top_Long"][0]
            f = folder("Garment", o)
            p, t, _, axes = cloth.pattern(description, mode)
            front = t[: len(t) // 2]
            markers = cloth.markers(f)
            distances = []
            for key, xy in markers.items():
                if key.rsplit("_", 1)[-1] not in ("sleeve", "chest", "hem", "shoulder"):
                    continue
                goal = xy * o["scale"][:2] @ axes.T + o["default_pos"][:2]
                k, w = project(p[front, :2], goal)
                distances.append(np.linalg.norm(goal - w @ p[front[k], :2]) * 1000)
            summary.append(
                dict(
                    task=task,
                    episode=i,
                    asset=f.name,
                    **topology(p, t),
                    mass_g=float(cotton.masses(p, t, layers=1).sum() * 1000),
                    landmark_count=len(distances),
                    max_offset_mm=max(distances),
                    reversed_shoulders=bool(
                        markers["left_shoulder"][0] >= markers["right_shoulder"][0]
                    ),
                )
            )
    return summary


def pull(mode="sewn"):
    """Bench test only: distributed upward force over a patch of the front panel."""
    with RoboDojo("fold_clothes", physics="reference", cloth=mode) as env:
        env.reset(0)
        m, d = env.model, env.data
        front, back = np.split(m.flex_elem[: 3 * m.flex_elemnum[0]].reshape(-1, 3), 2)
        v = d.flexvert_xpos[: m.flex_vertnum[0]]
        f, b = (np.unique(layer) for layer in (front, back))
        center = np.mean(
            v[
                [
                    env.landmarks[k + part]
                    for part in ("_chest", "_hem")
                    for k in ("left", "right")
                ],
                :2,
            ],
            axis=0,
        )
        ids = f[np.argsort(np.linalg.norm(v[f, :2] - center, axis=1))[:5]]
        partners = b[np.linalg.norm(v[ids, None, :2] - v[b, :2], axis=2).argmin(axis=1)]
        assert not np.intersect1d(ids, partners).size
        assert np.allclose(v[ids, :2], v[partners, :2])
        result = []
        for seconds, force in [(0.16, 0.0), (0.16, 0.035), (0.48, 0.0)]:
            d.xfrc_applied[m.flex_vertbodyid[ids], 2] = force / len(ids)
            mj.mj_step(m, d, nstep=round(seconds / m.opt.timestep))
            mj.mj_forward(m, d)
            if d.warning.number.any() or not np.isfinite(v).all():
                raise RuntimeError("Unstable panel test")
            contacts = d.contact
            mask = (contacts.flex >= 0).all(axis=1) & (contacts.efc_address >= 0)
            normal = d.efc_force[contacts.efc_address[mask]].sum()
            result.append(
                {
                    "time_s": round(d.time, 4),
                    "pull_N": force,
                    "front_above_table_mm": float(1000 * (v[ids, 2].mean() - 0.765)),
                    "back_above_table_mm": float(
                        1000 * (v[partners, 2].mean() - 0.765)
                    ),
                    "separation_mm": float(1000 * (v[ids, 2] - v[partners, 2]).mean()),
                    "self_contact_N": float(normal),
                }
            )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cloth",
        choices=("sewn", "sewn_contact", "sewn_guard", "sewn_recovery"),
        default="sewn",
    )
    args = parser.parse_args()
    report = {
        "cloth": args.cloth,
        "panel_probe": pull(args.cloth),
        "layouts": inspect_layouts(args.cloth),
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
