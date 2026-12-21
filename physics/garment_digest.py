"""Fingerprint recorded garment dynamics and 2 kHz contact histories without exporting the assets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "docs/physics/protocol"


def fingerprint(table, keys):
    digest = hashlib.sha256()
    for k in sorted(keys):
        x = table[k]
        if x.dtype.kind in "fc" and not np.isfinite(x).all():
            raise ValueError(f"Non-finite {k}")
        digest.update(json.dumps([k, x.dtype.str, x.shape]).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def record(folder, row):
    with (
        np.load(folder / "trace.npz", allow_pickle=False) as trace,
        np.load(folder / "metrics.npz", allow_pickle=False) as history,
    ):
        if (
            int(trace["episode"]) != row["episode"]
            or str(trace["cloth"]) != "adult_ref"
            or bool(trace.get("hardware_control", False)) != row["hardware"]
            or len(trace["time"]) != row["steps"]
            or len(history["time_s"]) != 80 * row["steps"]
            or hashlib.sha256(trace["qpos"][-1].tobytes()).hexdigest()
            != row["final_state_sha256"]
        ):
            raise ValueError(f"Unexpected recorded run at {folder}")
        return {
            "episode": row["episode"],
            "plan": row["plan"],
            "hardware": row["hardware"],
            "steps": row["steps"],
            "samples": len(history["time_s"]),
            "dynamics_sha256": fingerprint(
                trace,
                ["actions", "ctrl", "qpos", "qvel", "time", "contacts", "arm_contact"],
            ),
            "measurements_sha256": fingerprint(history, history.files),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("hardware", type=Path)
    args = p.parse_args()
    for row in map(json.loads, (DATA / "dojo-fold.jsonl").read_text().splitlines()):
        root = args.hardware if row["hardware"] else args.previous
        folder = root / str(row["episode"]) / row["plan"]
        print(json.dumps(record(folder, row)), flush=True)
