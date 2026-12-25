"""Export body pairs, individual peak timings and durations for flagged Pro traces."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from physics.pro_replay import connect, read
from physics.pro_results import HERE, pack
from physics.scale_panel import MODELS
from physics.scale_results import trace_hash

PEAKS = {
    "pair_resultant_N": ("force_pair", 4, 500.0),
    "point_normal_N": ("point_pair", 5, 500.0),
    "depth_mm": ("depth_pair", 3, 5.0),
}


def flagged(values):
    return any(values[idx] > threshold for _, idx, threshold in PEAKS.values())


def incident(row, model, values):
    if not flagged(values) or pack(row) != values:
        raise ValueError("Inconsistent contact record")
    result = {
        "model": model,
        **{
            k: row[k]
            for k in ("suite", "task", "episode", "status", "steps", "actions_sha256")
        },
    }
    for metric, (pair, idx, threshold) in PEAKS.items():
        over = row["over_samples"][metric]
        sample = row["peak_samples"].get(metric)
        if type(over) is not int or not 0 <= over <= 25 * values[1]:
            raise ValueError("Invalid exposure")
        if metric == "depth_mm" and values[2] >= values[3]:
            # An entry measurement has no associated integration sample.
            sample = None
        elif bool(over) != (values[idx] > threshold):
            raise ValueError("Inconsistent peak")
        if sample is not None and not 1 <= sample <= 25 * values[1]:
            raise ValueError("Invalid sample")
        result[metric] = {
            "value": values[idx],
            "sample": sample,
            "pair": row[pair] if sample else None,
            "over_samples": over,
        }
    return result


def export(root, table):
    groups = {
        (g["model"], g["suite"], g["task"]): g
        for g in map(json.loads, table.read_text().splitlines())
    }
    for model in MODELS:
        with closing(connect(root, model)) as db:
            read(db, model)
            for m, s, t in sorted(k for k in groups if k[0] == model):
                rows = [
                    json.loads(r)
                    for (r,) in db.execute(
                        "SELECT record FROM results WHERE suite=? AND task=? ORDER BY episode",
                        (s, t),
                    )
                ]
                g = groups.pop((m, s, t))
                if len(rows) != 50 or trace_hash(rows) != g["trace_sha256"]:
                    raise ValueError("Different source records")
                for r, v in zip(rows, g["episodes"], strict=True):
                    if flagged(v):
                        yield incident(r, m, v)
    if groups:
        raise ValueError("Unexpected model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--table", type=Path, default=HERE / "results.jsonl")
    args = p.parse_args()
    for r in export(args.root, args.table):
        print(json.dumps(r, separators=(",", ":"), allow_nan=False))
