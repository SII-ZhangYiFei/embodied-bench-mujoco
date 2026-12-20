"""Repeat every failed original LIBERO replay with lift and finger contact probes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .factorial import Libero, replay
from .factorial_report import load, symptom
from .libero_demo import release_models
from .libero_demo_report import paired


def key(r):
    return r["suite"], r["index"], r["episode"], r["profile"]


def job(args):
    cache, records = args
    first = records[0]
    out = []
    try:
        with Libero(
            first["suite"],
            first["index"],
            physics=first["profile"],
            control=first["profile"],
        ) as env:
            for r in records:
                ep = r["episode"]
                with np.load(
                    cache / "traces" / r["source_path"] / f"{ep}.npz",
                    allow_pickle=False,
                ) as f:
                    t = dict(f)
                for k, b in (
                    ("action", t["actions"].tobytes()),
                    ("model", t["model"].item().encode()),
                    ("state", t["states"][0].tobytes()),
                ):
                    if hashlib.sha256(b).hexdigest() != r[k + "_sha256"]:
                        raise ValueError((k, key(r)))
                x = replay(env, t, ep)
                if any(
                    x[k] != r[k]
                    for k in [
                        "n",
                        "steps",
                        "first_success",
                        "initial_success",
                        "final_success",
                    ]
                ):
                    raise ValueError(("replay differs", key(r)))
                out.append(
                    {
                        **{
                            k: r[k]
                            for k in [
                                "suite",
                                "index",
                                "episode",
                                "profile",
                                "action_sha256",
                                "other_succeeded",
                            ]
                        },
                        **x,
                        "symptom": symptom(x),
                    }
                )
    finally:
        release_models()
    return out


def failed(archive):
    for a, b in paired(load(archive)):
        if a["suite"].startswith("libero_"):
            for r, other in ((a, b), (b, a)):
                if r["final_success"] is False:
                    yield dict(**r, other_succeeded=other["final_success"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    grouped = defaultdict(list)
    done = {key(r) for r in load(a.out)} if a.out.exists() else set()
    for r in failed(a.archive):
        if key(r) not in done:
            grouped[r["suite"], r["index"], r["profile"]].append(r)
    jobs = [
        (a.cache, g[i : i + 3]) for g in grouped.values() for i in range(0, len(g), 3)
    ]
    random.Random(0).shuffle(jobs)
    with (
        mp.get_context("spawn").Pool(a.workers, maxtasksperchild=15) as pool,
        a.out.open("a") as f,
    ):
        for rows in pool.imap_unordered(job, jobs):
            for r in rows:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
    print(
        Counter((r["profile"], r["other_succeeded"], r["symptom"]) for r in load(a.out))
    )


if __name__ == "__main__":
    main()
