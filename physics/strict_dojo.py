"""Replay matched first-frame poses and actions under both X5 protocols."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from emb.contact_audit import ContactAudit
from emb.dojo import RoboDojo
from emb.dojo_judge import HOLD_FRAMES

from .dojo_demo import read
from .dojo_demo_cross import methods, object_resets, setup
from .dojo_demo_extra_run import eligible
from .dojo_servo import job as original


@lru_cache(maxsize=4)
def environment(task, physics, hardware):
    return RoboDojo(task, physics=physics, hardware_control=hardware, benchmark=True)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def run(args):
    root, rec = args
    baseline = original(args)
    _, actions = read(root, rec["episode"])
    task, template, poses = object_resets(rec, next(methods(rec))[0])
    conditions = {}
    result = []
    for source in baseline:
        phy = source["physics"]
        hw = source["control"] == "hardware"
        e = environment(task, phy, hw)
        setup(e, template, poses)
        m, d = e.model, e.data
        scene = digest(
            m.body_pos,
            m.body_quat,
            m.jnt_range,
            m.body_mass,
            m.geom_friction,
            d.qpos,
            d.qvel,
        )
        if (
            scene != conditions.setdefault(phy, scene)
            or digest(actions) != source["command_sha256"]
        ):
            raise ValueError("Changed physical setup or actions")
        if len(actions) > e.horizon:
            raise ValueError("Over budget demonstration")
        audit = ContactAudit(m, d)
        first = None
        with audit.observe():
            for i, a in enumerate(actions, 1):
                info = e.step(a)[-1]
                if info["success"] and first is None:
                    first = i
            end = dict(info)
            peaks = {k: r["value"] for k, r in audit.peaks.items()}
            # Explicit secondary protocol. Still counts against the task budget.
            extra = min(HOLD_FRAMES, e.horizon - len(actions))
            first_with_hold = first
            for i in range(1, extra + 1):
                info = e.step(actions[-1])[-1]
                if info["success"] and first_with_hold is None:
                    first_with_hold = len(actions) + i
        if d.warning.number.any():
            raise RuntimeError("solver warning")
        result.append(
            {
                "task": task,
                "episode": rec["episode"],
                "physics": phy,
                "control": source["control"],
                "frames": len(actions),
                "layout_index": template,
                "scene_sha256": scene,
                "command_sha256": digest(actions),
                "original_final": source["success"],
                "original_ever": source["any"],
                "original_depth_mm": source["depth_mm"],
                "original_peak_N": source["peak_normal_N"],
                "pose_final": end["legacy_success"],
                "strict_final": end["success"],
                "strict_first": first,
                "status": end["support"],
                "hold_frames": end["stable_frames"],
                "depth_mm": peaks.get("depth_mm", 0),
                "peak_N": peaks.get("point_normal_N", 0),
                "pair_peak_N": peaks.get("pair_resultant_N", 0),
                "samples_with_hold": audit.samples,
                "depth_with_hold_mm": audit.peak_depth_mm(),
                "pair_with_hold_N": audit.peaks.get("pair_resultant_N", {}).get(
                    "value", 0
                ),
                "first_with_hold": first_with_hold,
                "extra_frames": extra,
                "after_dwell": info["success"],
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("estimates", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    records = [
        (a.root, r)
        for r in map(json.loads, a.estimates.read_text().splitlines())
        if eligible(r)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for rows in pool.map(run, records):
            for row in rows:
                print(json.dumps(row, allow_nan=False), flush=True)
