"""Validate shard coverage, keep the latest successful record per key, and archive."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from emb.variants import catalogue


def records(paths):
    for path in paths:
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def write(path, rows):
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def summarize(sweeps, initial, out):
    groups = catalogue("plus")
    tasks = {(k, i): t for k, v in groups.items() for i, t in enumerate(v)}
    expected = {(k, i, p) for k, i in tasks for p in ("baseline", "reference")}
    runs = {}
    for r in records(sweeps):
        key = r["suite"], r["index"], r["profile"]
        if key not in expected or (r["episode"], r["size"], r["steps"]) != (0, 64, 2):
            raise ValueError(key)
        if r["ok"]:
            if r["category"] != tasks[key[:2]].category:
                raise ValueError(key)
            runs[key] = r
    if set(runs) != expected:
        raise ValueError(f"Missing {len(expected - runs.keys())} smoke checks")
    starts = {}
    covered = set()
    for row in records(initial):
        k = row["suite"]
        ident = k, row["representative"], row["pose"]
        if ident in starts and starts[ident] != row:
            raise ValueError("inconsistent duplicate")
        starts[ident] = row
    for (k, rep, _), row in starts.items():
        for idx in row["task_indices"]:
            key = k, idx
            if key in covered or tasks[key].init != tasks[k, rep].init:
                raise ValueError(key)
            if any(
                runs[k, idx, p]["states"] != row["restored"]
                for p in ("baseline", "reference")
            ):
                raise ValueError(key)
            covered.add(key)
    if covered != tasks.keys():
        raise ValueError(f"Missing {len(tasks.keys() - covered)} initial checks")
    out.mkdir(parents=True, exist_ok=True)
    write(out / "plus.jsonl.gz", [runs[k] for k in sorted(runs)])
    write(out / "initial-plus.jsonl.gz", [starts[k] for k in sorted(starts)])
    report = {
        "unique_state_files": len({t.init for t in tasks.values()}),
        "file_pose_groups": len(starts),
        "states_checked": sum(x["restored"] for x in starts.values()),
        "over_5mm": sum(len(x["over_5mm"]) for x in starts.values()),
        "profiles": {},
    }
    for p in ("baseline", "reference"):
        subset = [r for (k, i, mode), r in runs.items() if p == mode]
        report["profiles"][p] = {
            "checks": len(subset),
            "terminal_over_5mm": Counter(
                r["category"] for r in subset if r["penetration_mm"] > 5
            ),
            "neutral_success": sum(r["success"] for r in subset),
            "retained": Counter(n for r in subset for n in r["retained"]),
        }
    (out / "plus-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweeps", nargs="+", type=Path, required=True)
    p.add_argument("--initial", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    print(summarize(**vars(p.parse_args())))
