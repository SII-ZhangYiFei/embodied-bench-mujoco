"""Run both predicates on each identical R1 state, verify old trace digests."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb.contact_audit import ContactAudit
from examples.house_trash import cylinder_inside, make_env


def run(job):
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Remove -O.")
    root, row = job
    mode = row["mode"]
    profile = row["load"]
    path = root / ("old" if mode in ("previous", "transfer") else "r1") / profile
    a = np.load(path / "actions.npy", allow_pickle=False)
    assert hashlib.sha256(a.tobytes()).hexdigest() == row["action_sha256"]
    with make_env(
        profile,
        hardware_control=mode in ("transfer", "hardware_close", "half_ms"),
        benchmark=True,
    ) as e:
        e.reset()
        if mode == "half_ms":
            e.model.opt.timestep = 0.0005
        mj.mj_forward(e.model, e.data)
        positions = [e.data.qpos.copy()]
        audit = ContactAudit(e.model, e.data)
        first = None
        with audit.observe():
            for act in a:
                _, _, done, trunc, info = e.step(act)
                if done and first is None:
                    first = e.steps
                positions.append(e.data.qpos.copy())
                if trunc:
                    raise RuntimeError("Budget exceeded")
        digest = hashlib.sha256(np.array(positions).tobytes()).hexdigest()
        assert digest == row["positions_sha256"], (mode, profile, digest)
        assert info["legacy_success"] == all(row["inside"])
        assert [cylinder_inside(e, n) for n in e.trash_goal.names] == row["contained"]
        assert audit.samples == row["substeps"]
        return {
            "load": profile,
            "mode": mode,
            "actions": len(a),
            "positions_sha256": digest,
            "legacy": info["legacy_success"],
            "contained": info["cylinders_inside"],
            "hold_steps": info["released_inside_steps"],
            "first_step": first,
            "strict": bool(done),
            "overlap_mm": audit.peak_depth_mm(),
            "warnings": int(e.data.warning.number.sum()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    rows = json.loads(Path("docs/physics/calibration/r1.json").read_text())["house"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run, [(args.root, r) for r in rows]):
            print(json.dumps(r, allow_nan=False), flush=True)
