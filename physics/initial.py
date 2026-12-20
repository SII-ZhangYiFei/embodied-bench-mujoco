"""Restore release states and check overlap before any action. No random replacement."""

import argparse
import json
import multiprocessing as mp

import numpy as np

from emb.diagnostics import deepest, resolve_support
from emb.libero import Libero, suites
from emb.variants import catalogue


def inspect(job):
    suite, index = job
    with Libero(suite, index) as e:
        e.reset(0)
        states = e.states
        if states is None:
            return {"suite": suite, "task": index, "restored": 0, "generated": True}
        failures = []
        corrected = []
        worst = {}
        for i, x in enumerate(states):
            if i:
                state = x.copy()
                if e.cfg:
                    from emb.pro import initialize

                    state = initialize(e, state)
                e.env.set_init_state(state)
            arr = e.env.get_sim_state()
            if not e.cfg:
                np.testing.assert_allclose(arr, x, rtol=0, atol=1e-10)
            if not np.all(np.isfinite(arr)):
                raise ValueError((suite, index, i))
            c = deepest(e)
            if c.get("depth_mm", 0) > 5:
                failures.append(i)
                if suite.startswith("libero_"):
                    _, lifts = resolve_support(e)
                    if lifts and deepest(e).get("depth_mm", 0) <= 5:
                        corrected.append(i)
            if c.get("depth_mm", 0) > worst.get("depth_mm", 0):
                worst = {**c, "episode": i}
        return {
            "suite": suite,
            "task": index,
            "restored": len(states),
            "over_5mm": failures,
            "resolved_by_support": corrected,
            "worst": worst,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["libero", "pro"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    groups = suites() if a.family == "libero" else catalogue("pro")
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=40) as pool:
        for r in pool.imap_unordered(
            inspect, [(k, i) for k, v in groups.items() for i in range(len(v))]
        ):
            print(json.dumps(r), flush=True)
