"""Offline joint-space PD diagnostics. No robot communication or gain updates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.dojo import RoboDojo

FIELDS = (
    "run_id",
    "t_s",
    "joint",
    "q_cmd_rad",
    "dq_cmd_rad_s",
    "q_rad",
    "dq_rad_s",
    "tau_cmd_Nm",
    "tau_bias_Nm",
)


def identify(rows, holdout):
    by_joint = defaultdict(list)
    last = {}
    for r in rows:
        key = (r["joint"], r["run_id"])
        t = float(r["t_s"])
        if not np.isfinite(t) or t <= last.get(key, -np.inf):
            raise ValueError(("nonmonotonic time", key))
        last[key] = t
        if r.get("saturated", "0") == "1":
            continue
        pos = float(r["q_cmd_rad"]) - float(r["q_rad"])
        vel = float(r["dq_cmd_rad_s"]) - float(r["dq_rad_s"])
        tau = float(r["tau_cmd_Nm"]) - float(r["tau_bias_Nm"])
        by_joint[key[0]].append((key[1] == holdout, pos, vel, tau))
    if not by_joint:
        raise ValueError("no usable samples")
    output = {}
    for joint, values in sorted(by_joint.items()):
        a = np.asarray(values)
        if not np.all(np.isfinite(a)):
            raise ValueError(joint)
        mask = a[:, 0] == 1
        if mask.sum() < 3 or (~mask).sum() < 3:
            raise ValueError("need train and validation runs for " + joint)
        x, y = a[:, 1:3], a[:, 3]
        scale = np.linalg.norm(x[~mask], axis=0)
        if min(scale) == 0 or np.linalg.cond(x[~mask] / scale) > 1e4:
            raise ValueError("insufficient excitation " + joint)
        gains = np.linalg.lstsq(x[~mask], y[~mask], rcond=None)[0]
        residual = x @ gains - y
        output[joint] = {
            "kp_Nm_rad": float(gains[0]),
            "kd_Nm_s_rad": float(gains[1]),
            "train": int((~mask).sum()),
            "holdout": int(mask.sum()),
            "holdout_rmse_Nm": float(np.sqrt(np.mean(residual[mask] ** 2))),
            "holdout_peak_Nm": float(max(abs(residual[mask]))),
        }
    return output


def simulate(mode):
    """Read pre-integration joint states and corresponding actuator outputs."""
    with RoboDojo("stack_blocks", physics=mode) as e:
        for label, freq in [("train", 1.5), ("validation", 2.3)]:
            e.reset()
            m, d = e.model, e.data
            for _ in range(500):
                t = d.time
                d.ctrl[:6] = 0.012 * (1 - np.cos(2 * np.pi * t * freq))
                mj.mj_forward(m, d)
                for j in range(6):
                    yield dict(
                        zip(
                            FIELDS,
                            (
                                label,
                                t,
                                m.actuator(j).name,
                                d.ctrl[j],
                                0,
                                d.qpos[j],
                                d.qvel[j],
                                d.actuator_force[j],
                                0,
                            ),
                            strict=True,
                        ),
                        saturated=str(
                            int(abs(d.actuator_force[j]) >= m.actuator_forcerange[j, 1])
                        ),
                    )
                mj.mj_step(m, d)
                if d.warning.number.any():
                    raise ValueError("solver warning")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path)
    p.add_argument("--holdout", default="validation")
    a = p.parse_args()
    if a.csv:
        with a.csv.open(newline="") as f:
            result = identify(csv.DictReader(f), a.holdout)
    else:
        result = {
            m: identify(simulate(m), "validation") for m in ("baseline", "reference")
        }
    print(json.dumps(result, indent=2))
