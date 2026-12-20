"""Run and physically verify paired adult garment plans on X5 servo settings."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from examples.dual_fold import replay
from physics.jersey import evidence


def overlap(folder, expected, hardware):
    """Largest geometric overlap at 25 Hz, including arm contacts outside the table audit."""
    import hashlib

    import mujoco as mj

    from emb.dojo import RoboDojo

    with np.load(folder / "trace.npz", allow_pickle=False) as tr:
        qpos = tr["qpos"]
        if (
            bool(tr.get("hardware_control", False)) != hardware
            or int(tr["episode"]) != expected["episode"]
            or hashlib.sha256(qpos[-1].tobytes()).hexdigest()
            != expected["final_state_sha256"]
        ):
            raise ValueError("Garment contact trace mismatch")
    with RoboDojo(
        "fold_clothes",
        physics="reference",
        cloth="adult_ref",
        hardware_control=hardware,
    ) as e:
        e.reset(expected["episode"])
        m, d = e.model, e.data
        result = {"depth_mm": 0.0}
        for i, q in enumerate(qpos):
            d.qpos[:] = q
            mj.mj_fwdPosition(m, d)
            if not d.ncon:
                continue
            c = d.contact
            j = int(c.dist.argmin())
            depth = float(-1000 * c.dist[j])
            if depth > result["depth_mm"]:
                names = [
                    m.body(int(m.geom_bodyid[g])).name if g >= 0 else f"flex{f}"
                    for g, f in zip(c.geom[j], c.flex[j], strict=True)
                ]
                result = {"depth_mm": depth, "frame": i + 1, "pair": names}
        return result


def collect(plan, directory, seed, hardware):
    report = json.loads((directory / "judge.json").read_text())
    with np.load(directory / "trace.npz", allow_pickle=False) as tr:
        if (
            bool(tr.get("hardware_control", False)) != hardware
            or bool(report["replay"].get("hardware_control", False)) != hardware
        ):
            raise ValueError("Wrong controller in trace or report")
    return {
        **evidence(directory, plan, "adult_ref", seed),
        "hardware_control": hardware,
    }


def trial(plan, directory, seed, hardware=True):
    replay(
        plan,
        directory,
        "adult_ref",
        audit=True,
        episode=seed,
        measure_strain=True,
        hardware_control=hardware,
    )
    return collect(plan, directory, seed, hardware)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--collect", action="store_true")
    a = p.parse_args()
    if a.collect:
        print(
            json.dumps(
                collect(a.plan, a.directory, a.seed, not a.reference), allow_nan=False
            )
        )
        raise SystemExit(0)
    print(
        json.dumps(trial(a.plan, a.directory, a.seed, not a.reference), allow_nan=False)
    )
