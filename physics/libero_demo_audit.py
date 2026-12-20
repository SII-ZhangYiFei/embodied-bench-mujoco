"""Independently reconstruct target states to check material/control pairing."""

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from emb.libero import Libero

from .libero_demo import pose_hash, restore
from .libero_demo_report import paired


def audit(job):
    from .libero_demo import release_models

    try:
        return reconstruct(job)
    finally:
        release_models()


def reconstruct(job):
    cache, pair = job
    a, b = pair
    path = cache / "traces" / a["source_path"] / f"{a['episode']}.npz"
    with np.load(path, allow_pickle=False) as f:
        source = f["states"][0]
        xml = f["model"].item()
        for k, raw in (
            ("model", xml.encode()),
            ("state", source.tobytes()),
            ("action", f["actions"].tobytes()),
        ):
            if hashlib.sha256(raw).hexdigest() != a[f"{k}_sha256"]:
                raise ValueError(f"{k} source changed: {path}")
    output = {k: a[k] for k in ("suite", "index", "episode", "origin")}
    digests = []
    for row in (a, b):
        with Libero(row["suite"], row["index"], physics=row["profile"]) as e:
            depth = restore(e, xml, source.copy(), a["episode"])
            if round(depth, 5) != row["initial_mm"] or e.origin != row["origin"]:
                raise ValueError(f"inconsistent restore {output}")
            digests.append(pose_hash(e))
    if "restored_sha256" in a and a["restored_sha256"] != digests[0]:
        raise ValueError(f"archived target pose changed {output}")
    if digests[0] != digests[1]:
        raise ValueError(f"target pose mismatch {output}")
    output["restored_sha256"] = digests[0]
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("episodes", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--family", choices=["libero", "plus", "pro"], required=True)
    a = p.parse_args()
    with gzip.open(a.episodes, "rt") as f:
        jobs = [
            (a.cache, pair)
            for pair in paired(map(json.loads, f))
            if pair[0]["suite"].split("_")[0] == a.family
        ]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=24) as pool:
        for row in pool.imap_unordered(audit, jobs):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
