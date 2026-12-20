"""Inspect cloth support at the scoring trigger and the end of a sewn replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from emb.adult import SIZED
from emb.dojo import RoboDojo
from physics.fold_judge import Adapter


def inspect(folder):
    report = json.loads((folder / "judge.json").read_text())
    trace = folder / "trace.npz"
    if report["cloth"] not in (
        "sewn",
        "sewn_contact",
        "sewn_guard",
        "sewn_recovery",
        "sewn_strain",
        "sewn_panel",
        *SIZED,
    ) or report["task"] not in ("fold_clothes", "fold_clothes_random"):
        raise ValueError("Expected a sewn shirt folding task")
    with (
        RoboDojo(report["task"], physics="reference", cloth=report["cloth"]) as env,
        np.load(trace) as tr,
        np.load(folder / "metrics.npz") as audit,
    ):
        env.reset(report["episode"])
        adapter = Adapter(env)
        m, d = env.model, env.data
        table = m.geom("table").id
        surface = d.geom_xpos[table, 2] + m.geom_size[table, 2]
        ids = m.flex_vertbodyid[: m.flex_vertnum[0]]
        masses = m.body_mass[ids]
        times = tr["time"]
        measured = audit["time_s"]
        if not np.allclose(measured[79::80] + m.opt.timestep, times, rtol=0, atol=1e-7):
            raise ValueError("Mismatched 2 kHz audit and 25 Hz trace")
        result = {}
        for key, step in [("judged", report["evaluated_steps"]), ("last", len(times))]:
            geometry, _ = adapter.snapshot(trace, step - 1)
            heights = (d.flexvert_xpos[: len(ids), 2] - surface) * 1000
            idx = step * 80 - 1
            result[key] = {
                "step": step,
                "time_s": float(times[step - 1]),
                "max_height_mm": float(heights.max()),
                "mass_fraction_above_50mm": float(
                    masses[heights > 50].sum() / masses.sum()
                ),
                "failed": [
                    name for name, check in geometry.items() if not check["passed"]
                ],
                "last_substep_N": {
                    name: float(audit[name + "_N"][idx])
                    for name in [
                        "table",
                        "left_fingers",
                        "right_fingers",
                        "left_wrist",
                        "right_wrist",
                    ]
                },
            }
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps(inspect(args.folder), indent=2, allow_nan=False))
