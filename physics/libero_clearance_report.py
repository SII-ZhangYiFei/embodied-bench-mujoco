"""Pair clearance rollouts with the historical support-only audit."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .libero_clearance import jobs


def key(r):
    return tuple(r[k] for k in ("suite", "task", "model", "pose", "profile", "episode"))


def collect(paths):
    rows = {}
    for path in paths:
        with path.open() as f:
            for r in map(json.loads, f):
                k = key(r)
                if k in rows:
                    raise ValueError(f"Duplicate entry {k}")
                rows[k] = r
    return rows


def generate(root, out):
    families = ["libero", "pro", "plus"]
    expected = {
        (*task, ep): depth
        for fam in families
        for *task, cases in jobs(fam)
        for ep, depth in cases.items()
    }
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    records = []
    for mode in ["support", "clearance"]:
        data = collect([root / f"{fam}-{mode}.jsonl" for fam in families])
        if data.keys() != expected.keys():
            raise ValueError("Missing or extra trials")
        for k, row in sorted(data.items()):
            if row["historical_mm"] != expected[k] or (
                mode == "support" and abs(row["reset_mm"] - expected[k]) > 1e-5
            ):
                raise ValueError(f"Inconsistent support audit at {k}")
            if (
                mode == "clearance"
                and row["profile"] == "baseline"
                and row["corrections"]
                != data[(*k[:4], "reference", k[-1])]["corrections"]
            ):
                raise ValueError(f"Profile-dependent placement at {k}")
            records.append(
                json.dumps(
                    {"mode": mode, **row}, separators=(",", ":"), allow_nan=False
                )
            )
        summary[mode] = {}
        for profile in ["baseline", "reference"]:
            rows = [row for row in data.values() if row["profile"] == profile]
            drift = [r["drift_mm"] for r in rows]
            summary[mode][profile] = {
                "count": len(rows),
                "reset_over_5mm": sum(r["reset_mm"] > 5 for r in rows),
                "ten_steps_over_5mm": sum(r["peak_mm"] > 5 for r in rows),
                "max_control_depth_mm": max(r["peak_mm"] for r in rows),
                "drift_over_100mm": sum(d > 100 for d in drift),
                "drift_median_p95_max_mm": np.round(
                    np.percentile(drift, [50, 95, 100]), 6
                ).tolist(),
                "warnings": sum(r["warning"] for r in rows),
                "successes": sum(r["success"] for r in rows),
                "arm_adjustments": sum(
                    bool(r.get("corrections", {}).get("arm_rad")) for r in rows
                ),
                "rejected": sum(
                    r.get("corrections", {}).get("rejected", False) for r in rows
                ),
            }
    (out / "clearance.jsonl.gz").write_bytes(
        gzip.compress(("\n".join(records) + "\n").encode(), mtime=0)
    )
    (out / "clearance.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    generate(args.root, args.out)
