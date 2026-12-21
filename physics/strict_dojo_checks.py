"""Control comparison on a real layout and paired short no-op probes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from emb.assets import TASKS
from emb.contact_audit import ContactAudit
from emb.dojo import RoboDojo
from emb.dojo_judge import HOLD_FRAMES
from emb.dojo_judge import TASKS as VALIDATED


def neutral(case):
    task, hw, strict = case
    with RoboDojo(task, hardware_control=hw, benchmark=strict) as e:
        runs = []
        for _ in range(2):
            e.reset(0)
            h = hashlib.sha256()
            h.update(e.data.qpos.tobytes())
            first = None
            for i in range(1, 21):
                info = e.step(e.neutral)[-1]
                if info["success"] and first is None:
                    first = i
                h.update(e.data.qpos.tobytes())
            runs.append(
                (
                    h.hexdigest(),
                    first,
                    float(info["score"]),
                    int(e.data.warning.number.sum()),
                )
            )
        return {
            "task": task,
            "hardware": hw,
            "benchmark": strict,
            "repeat_equal": runs[0] == runs[1],
            "first": first,
            "score": runs[0][2],
            "warnings": runs[0][-1],
            "qpos_sha256": runs[0][0],
        }


def witness(case):
    path, phy, hw = case
    a = np.load(path, allow_pickle=False)
    with RoboDojo(
        "stack_blocks", physics=phy, hardware_control=hw, benchmark=True
    ) as e:
        e.reset(0)
        if len(a) + HOLD_FRAMES > e.horizon:
            raise ValueError("Original plan leaves insufficient hold time")
        first = None
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for i, u in enumerate([*a, *([a[-1]] * HOLD_FRAMES)], 1):
                info = e.step(u)[-1]
                if info["legacy_success"] and first is None:
                    first = i
                if info["success"]:
                    break
        return {
            "physics": phy,
            "hardware": hw,
            "task": e.task,
            "episode": 0,
            "steps": e.steps,
            "action_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "command_count": len(a),
            "max_hold": HOLD_FRAMES,
            "legacy_first": first,
            "success": info["success"],
            "support_frames": info["stable_frames"],
            "integration_contacts": audit.summary(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cases = [
        (name, h, g)
        for g in (False, True)
        for name in (VALIDATED if g else TASKS)
        for h in (False, True)
    ]
    controls = [
        (a.plan, phy, h) for phy in ("baseline", "reference") for h in (False, True)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        tests = {
            "positive": list(pool.map(witness, controls)),
            "neutral": list(pool.map(neutral, cases)),
        }
    print(json.dumps(tests, allow_nan=False, indent=2))
