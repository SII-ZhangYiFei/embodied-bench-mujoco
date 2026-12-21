"""Replay housing commands from a 1 µm table gap, leaving all scoring code intact."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from emb.dojo import RoboDojo
from examples import dual_fold
from examples.fold_transfer import transfer
from physics.fold_scale import housing_context
from physics.fold_scale_audit import PAIRED
from physics.fold_scale_settle import place_near_table


def capture(e):
    d = e.data
    return {
        "qpos": d.qpos.copy(),
        "qvel": d.qvel.copy(),
        "ctrl": d.ctrl.copy(),
        "vertices": d.flexvert_xpos.copy(),
    }


def replay(root, seed):
    plan = root / "loft" / "plans" / str(seed) / "fold.csv"
    folder = root / "near" / str(seed) / "fold"
    for actual, expected in zip(
        dual_fold.read_plan(plan), transfer(seed, "loft"), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    folder.mkdir(exist_ok=False, parents=True)

    class NearReplay(RoboDojo):
        def reset(self, episode=0):
            super().reset(episode)
            if self.episode != seed or not self.hardware_control:
                raise ValueError("Expected the selected hardware-reference layout")
            dz = place_near_table(self)
            np.savez(folder / "reset.npz", episode=seed, dz_mm=dz, **capture(self))
            return self.observe()

    # Only the trajectory generator starts lower. All trace readers keep
    # their usual model origin, since each qpos already includes the shift.
    with housing_context(), patch.object(dual_fold, "RoboDojo", NearReplay):
        result = dual_fold.replay(
            plan,
            folder,
            cloth="adult_ref",
            audit=True,
            episode=seed,
            measure_strain=True,
            hardware_control=True,
        )
    summary = {
        "profile": "near",
        "episode": seed,
        "replay": result["replay"],
        "sha256": {
            name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in (
                "reset.npz",
                "trace.npz",
                "metrics.npz",
                "judge.json",
                "strain.json",
            )
        },
    }
    (folder / "near.json").write_text(json.dumps(summary, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int, choices=PAIRED)
    args = p.parse_args()
    print(json.dumps(replay(args.root, args.seed), allow_nan=False))
