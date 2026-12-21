"""Replay all screened-out repaired MW test episodes with pair attribution."""

import json

from emb.mw_panel import DATA, run
from emb.scorecard import read


def residuals():
    for row in read(DATA / "mw-repaired.jsonl"):
        if row["depth_mm"] <= 5 and max(row["point_N"], row["pair_N"]) <= 500:
            continue
        job = (row["task"], row["seed"], "upstream", "state", "test", "repaired")
        fresh = run(job, details=True)
        contacts = fresh.pop("contacts")
        if fresh != row:
            raise RuntimeError(f"Replay changed for {job}")
        yield {**fresh, "contacts": contacts}


if __name__ == "__main__":
    for row in residuals():
        print(json.dumps(row, allow_nan=False), flush=True)
