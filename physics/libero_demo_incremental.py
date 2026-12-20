"""Select newly available complete HDF5s for a preemptible replay batch."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .libero_demo import task_map
from .libero_demo_fetch import destination, manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--limit", type=int, default=8)
    a = p.parse_args()
    done = defaultdict(set)
    for log in (a.cache / "logs").glob("*.jsonl"):
        with log.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    continue
                r = json.loads(line)
                done[r["suite"], r["index"]].add((r["episode"], r["profile"]))
    tasks = task_map("libero")
    groups = defaultdict(list)
    for row in manifest(a.cache):
        (pair,) = tasks[row["path"]]
        if destination(a.cache, row, 49).exists() and len(done[pair]) < 100:
            groups[pair[0]].append(pair)
    count = 0
    while any(groups.values()):
        for group in groups.values():
            if group:
                suite, index = group.pop(0)
                print(f"{suite}:{index}")
                count += 1
                if count >= a.limit:
                    return


if __name__ == "__main__":
    main()
