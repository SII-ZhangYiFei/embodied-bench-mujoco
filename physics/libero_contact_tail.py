"""Localize deepest active contact during the three worst transfers per family."""

import argparse
import json
from pathlib import Path

import numpy as np

from emb.diagnostics import deepest
from emb.libero import Libero


def replay(r, cache, cap=None):
    with Libero(r["suite"], r["task"], repair_clearance=True) as e:
        if cap is not None:
            tau = e.model.geom_solref[:, 0]
            tau[tau > cap] = cap
        e.reset(r["episode"])
        with np.load(
            cache / "traces" / r["source"] / f"{r['episode']}.npz", allow_pickle=False
        ) as trace:
            actions = trace["actions"]
        peak = {"depth_mm": 0}
        first = None
        for a in actions:
            _, _, success, _, _ = e.step(a)
            if e.data.warning.number.any() or not np.isfinite(e.data.qacc).all():
                raise RuntimeError("solver warning")
            item = deepest(e)
            if item.get("depth_mm", 0) > peak["depth_mm"]:
                peak = item
            if first is None and item.get("depth_mm", 0) > 5:
                first = e.steps
        if cap is None and round(peak["depth_mm"], 4) != r["peak_mm"]:
            raise ValueError("Replay peak mismatch")
        return {
            "suite": r["suite"],
            "task": r["task"],
            "episode": r["episode"],
            "arm": r["arm"],
            "first_over_5": first,
            "peak": peak,
            "cap_s": cap,
            "dt_s": e.model.opt.timestep,
            "steps": e.steps,
            "final": success,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("records", type=Path)
    args = p.parse_args()
    data = sorted(
        map(json.loads, args.records.read_text().splitlines()),
        key=lambda x: (-x["peak_mm"], x["suite"], x["task"], x["episode"]),
    )
    for item in data[:3]:
        for cap in (None, 0.005):
            print(
                json.dumps(replay(item, args.cache, cap), separators=(",", ":")),
                flush=True,
            )
