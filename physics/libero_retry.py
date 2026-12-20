"""Retry failed gripper approaches from the same repaired layout."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from emb.libero import Libero

from .libero_reach import approach


def trial(rows):
    row = rows[0]
    with Libero(
        row["suite"], row["task"], physics=row["profile"], repair_clearance=True
    ) as e:
        for r in rows:
            r["retry"] = []
            for item in r["approaches"]:
                if not item["clean"]:
                    e.reset(r["episode"])
                    r["retry"].append(approach(e, item["target"], retry=True))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--resume", type=Path, nargs="*", default=[])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    done = set()
    for file in a.resume:
        for r in map(json.loads, file.read_text().splitlines()):
            done.add((r["suite"], r["task"], r["profile"], r["episode"]))
    grouped = {}
    for r in map(json.loads, a.source.read_text().splitlines()):
        key = r["suite"], r["task"], r["profile"]
        if (*key, r["episode"]) not in done:
            if all(x["clean"] for x in r["approaches"]):
                r["retry"] = []
                print(json.dumps(r, separators=(",", ":")), flush=True)
            else:
                grouped.setdefault(key, []).append(r)
    jobs = [g[i : i + 10] for g in grouped.values() for i in range(0, len(g), 10)]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=12) as pool:
        for rows in pool.imap_unordered(trial, jobs):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), flush=True)
