"""Diagnostic search only: an alternate recorded XML for missing task positives."""

import argparse
import gzip
import json
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

from emb.libero_split import split
from physics.fair_libero import replay, replay_jobs


def history(path):
    groups = defaultdict(list)
    splits = defaultdict(set)
    with gzip.open(path, "rt") as f:
        for row in map(json.loads, f):
            if row["profile"] != "baseline":
                continue
            suite, index = row["suite"], row["index"]
            groups[suite, index].append(row)
            part = split(suite, index)
            if part == "unverified":
                raise ValueError("Unmapped source")
            for k in ("action_sha256", "state_sha256", "model_sha256"):
                splits[k, row[k]].add(part)
    if any(len(v) > 1 for v in splits.values()):
        raise ValueError("Exact demo, initial state or model hash shared across splits")
    if len(groups) != 130 or any(
        sorted(t["episode"] for t in rows) != list(range(50))
        for rows in groups.values()
    ):
        raise ValueError("Missing 50-episode source history")
    return groups


def keys(path):
    if path:
        groups = history(path)
        return {
            key: min(
                r["episode"]
                for r in rows
                if r["episode"] > 0 and r["final_success"] and not r["initial_success"]
            )
            for key, rows in groups.items()
        }
    # Public recheck requires only the selected recordings.
    data = Path("docs/physics/protocol/libero-witness.jsonl")
    return {
        (r["suite"], r["task"]): r["episode"]
        for r in map(json.loads, data.read_text().splitlines())
    }


def jobs(cache, path):
    episodes = keys(path)
    for suite, task, _, src, pair in replay_jobs("libero", cache):
        if all(r["final"] for r in pair.values()):
            continue
        ep = episodes[suite, task]
        yield (suite, task, ep, src.with_name(f"{ep}.npz"), None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tasks = list(jobs(args.cache, args.history))
    with get_context("spawn").Pool(args.workers) as pool:
        for batch in pool.imap(replay, tasks):
            for row in batch:
                print(json.dumps(row, allow_nan=False), flush=True)
