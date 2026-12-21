"""Replay the four published action sets on the same v2 starts, without rescoring the policies."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_shell import configure
from physics.libero_demo import pose_hash
from physics.panda_retract import WristAudit
from physics.vision_revision import DATA


def jobs(root):
    for file in ("libero-impedance", "openpi-impedance"):
        for r in map(json.loads, (DATA / (file + ".jsonl")).read_text().splitlines()):
            if not r["progressive"]:
                src = (
                    r["policy"].split("_")[0] + "-support"
                    if "policy" in r
                    else "smolvla-" + ("support" if r["episode"] < 3 else "v1")
                )
                yield r, root / src


def replay(item):
    r, folder = item
    s, t, p, h = r["suite"], r["task"], r["episode"], r["hardware"]
    i = r["source_episode"]
    a = np.load(folder / f"{s}-{t}-{i}-{int(h)}.npy", allow_pickle=False)
    if hashlib.sha256(a.tobytes()).hexdigest() != r["actions_sha256"]:
        raise ValueError("Unexpected commands")
    with Libero(s, t, benchmark=True, support_v2=True, hardware_control=h) as e:
        e.reset(p)
        if pose_hash(e) != r["initial_sha256"] or e.env.check_success():
            raise ValueError("Changed start")
        counts = configure(e.model)
        guard = WristAudit(e)
        guard.install(e.env.robots[0].controller)
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for cmd in a:
                _, _, ok, trunc, _ = e.step(cmd)
                if ok or trunc:
                    break
        if audit.samples != 25 * e.steps or e.steps <= 10:
            raise ValueError("Incomplete or passive episode")
        return {
            **{
                k: r[k]
                for k in (
                    "suite",
                    "task",
                    "episode",
                    "hardware",
                    "initial_sha256",
                    "actions_sha256",
                )
            },
            "source": folder.name,
            "previous": {
                k: r[k] for k in ("success", "steps", "peak_depth_mm", "pair_N")
            },
            "current": {
                "success": ok,
                "steps": e.steps,
                "peak_depth_mm": audit.peak_depth_mm(),
                "pair_N": audit.peaks["pair_resultant_N"]["value"],
            },
            "guarded": sum(g < 1 for _, g in guard.goals),
            **counts,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actions", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for row in pool.imap(replay, jobs(args.actions)):
            print(json.dumps(row, allow_nan=False), flush=True)
