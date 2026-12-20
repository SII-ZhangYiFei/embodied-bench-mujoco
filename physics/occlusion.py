"""Verify all released PRO 05 offsets without moving any physical target."""

import gc
import json
from multiprocessing import get_context

import numpy as np

from emb.libero import Libero
from emb.pro import address, initialize
from emb.variants import catalogue


def check(job):
    gc.collect()
    suite, idx = job
    with Libero(suite, idx) as e:
        e.reset()
        name = e.cfg["object_placement"]["targets"][0] + "_main"
        adr, _ = address(e.model, name)
        records = []
        for x in e.states:
            e.repair_occlusion = False
            a = initialize(e, x.copy())
            e.repair_occlusion = True
            b = initialize(e, x.copy())
            delta = b - a
            delta[1 + adr : 3 + adr] = 0
            np.testing.assert_array_equal(delta, 0)
            e.env.set_init_state(b)
            records.append(e.occlusion)
        return {
            "suite": suite,
            "index": idx,
            "states": len(records),
            "adjusted": [i for i, x in enumerate(records) if x["adjustment_m"] > 0],
            "not_clear": [i for i, x in enumerate(records) if not x["avoids_centers"]],
            "short_separation": [
                i for i, x in enumerate(records) if not x["between_separation_ok"]
            ],
            "max_adjustment_m": max(x["adjustment_m"] for x in records),
        }


if __name__ == "__main__":
    with get_context("spawn").Pool(2) as pool:
        for row in pool.imap_unordered(
            check,
            [
                (g, i)
                for g, t in catalogue("pro").items()
                if g.endswith("_05")
                for i in range(len(t))
            ],
        ):
            print(json.dumps(row), flush=True)
