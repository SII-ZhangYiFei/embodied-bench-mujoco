"""Validate full and paired coverage before publishing the support audit."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .libero_support import PROFILES, jobs

FAMILIES = ("libero", "pro", "plus")


def summarize(files, output):
    expected = {
        (suite, index, pose, profile): set(map(str, episodes))
        for family in FAMILIES
        for suite, index, variants in jobs(family)
        for pose, episodes in variants.items()
        for profile in PROFILES
    }
    rows = {}
    values = defaultdict(list)
    for path in files:
        with path.open() as f:
            for row in map(json.loads, f):
                key = tuple(row[k] for k in ("suite", "model", "pose", "profile"))
                if (
                    key not in expected
                    or key in rows
                    or set(row["checks"]) != expected[key]
                ):
                    raise ValueError(f"unexpected, duplicate or incomplete group {key}")
                rows[key] = row
                values[key[0].split("_")[0], key[-1]].extend(row["checks"].values())
    if len(expected) != len(rows):
        raise ValueError(f"{len(expected) - len(rows)} groups missing")
    for (suite, index, pose, profile), row in rows.items():
        if profile != "baseline":
            continue
        alt = rows[suite, index, pose, "reference"]["checks"]
        for ep, a in row["checks"].items():
            b = alt[ep]
            if a[:2] + a[4:] != b[:2] + b[4:]:
                raise ValueError(("geometry changed", suite, index, pose, ep))
    report = {}
    for k, observations in sorted(values.items()):
        arr = np.asarray([o[:4] for o in observations])
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite contact")
        report.setdefault(k[0], {})[k[1]] = {
            "audited": len(observations),
            "moved": sum(bool(o[4]) for o in observations),
            "residual": sum(o[5] for o in observations),
            "max_lift_mm": max(max(o[4].values(), default=0) for o in observations),
            "median_depth_mm": np.median(arr[:, :2], axis=0).tolist(),
            "p95_depth_mm": np.percentile(arr[:, :2], 95, axis=0).tolist(),
            "max_depth_mm": np.max(arr[:, :2], axis=0).tolist(),
            "median_normal_at_deepest_N": np.median(arr[:, 2:], axis=0).tolist(),
            "p95_normal_at_deepest_N": np.percentile(arr[:, 2:], 95, axis=0).tolist(),
        }
    output.mkdir(exist_ok=True, parents=True)
    (output / "support.json").write_text(json.dumps(report, indent=2) + "\n")
    raw = "".join(
        json.dumps(rows[k], separators=(",", ":"), sort_keys=True) + "\n"
        for k in sorted(rows)
    )
    (output / "support.jsonl.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/libero-support"))
    a = p.parse_args()
    summarize(a.files, a.out)
