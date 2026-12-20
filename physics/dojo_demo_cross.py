"""Diagnostic 2x2 factorial replays. Estimated object resets are not benchmark layouts."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from emb.dojo import RoboDojo, angle

from .dojo_demo import CACHE, PROFILES, path, read, replay, require, sha, vector
from .dojo_demo_poses import PUSH, STACK, TABLE

TEMPLATES = {30: 2, 35: 0, 40: 8}


def methods(rec):
    if rec.get("rgb_only"):
        yield "independent_rgb", rec["skip_reason"]
    elif rec["episode"] in STACK:
        yield "grasp_fk", None
        ok = all(
            c["coverage"] >= 0.5 and c["edge"] >= 35 and c["offset_mm"] <= 8
            for c in rec["checks"]
        )
        yield "local_rgb", None if ok else "insufficient_top_face_evidence"
    elif rec["episode"] in PUSH:
        missing = [k for k in ("t", "target_t") if not rec[k] or rec[k]["iou"] < 0.75]
        yield "first_rgb", ("low_iou_" + "_".join(missing)) if missing else None
    else:
        raise ValueError("unknown estimate")


def object_resets(rec, method):
    if rec["episode"] in STACK:
        side = rec["size_mm"]
        xyz = (
            [p[:2] for p in rec["fk_mm"]]
            if method == "grasp_fk"
            else [c["top_xy_mm"] for c in rec["checks"]]
        )
        return (
            "stack_blocks",
            TEMPLATES[side],
            {
                f"block_{k}": np.r_[
                    np.array([x, y, TABLE + side / 2]) * 0.001, [1, 0, 0, 0]
                ]
                for k, (x, y) in enumerate(xyz)
            },
        )
    poses = {}
    for name, z in [("t", TABLE + 7.5), ("target_t", TABLE)]:
        t = rec[name]
        q = t["yaw_rad"] / 2
        poses[name] = np.r_[
            np.array([t["x_mm"], t["y_mm"], z]) * 0.001, [np.cos(q), 0, 0, np.sin(q)]
        ]
    return "push_T", 0, poses


@lru_cache(maxsize=4)
def get_env(task, p, c):
    return RoboDojo(task, physics=p, control=c)


def setup(env, template, poses):
    env.reset(template)
    for name, target in poses.items():
        body = env.model.body(name)
        # Only the reset constants change. The model keeps all joints and contacts.
        if name == "target_t":
            body.pos[:] = target[:3]
            body.quat[:] = target[3:]
        else:
            j = env.model.joint(name)
            require(j.type[0] == mujoco.mjtJoint.mjJNT_FREE, "expected free joint")
            start = j.qposadr[0]
            env.model.qpos0[start : start + 7] = target
            if name.startswith("block"):
                group = env.targets[name]["group"]
                side = (30, 35, 40)[int(group[-1])]
                require(TEMPLATES[side] == template, "block size")
    mujoco.mj_setConst(env.model, mujoco.MjData(env.model))
    env.reset(template)
    for name, target in poses.items():
        require(
            np.allclose(env.pose(name), target, rtol=0, atol=1e-8),
            name + " reset mismatch",
        )


def monitor(env, obs, j, r):
    objects = obs["objects"]
    for name in r["peak_lift_m"]:
        r["peak_lift_m"][name] = max(
            r["peak_lift_m"][name], float(objects[name][2] - env.initial[name][2])
        )
    if env.data.ncon:
        pair = env.model.geom_bodyid[env.data.contact.geom]
        touched = np.any(env.model.geom_priority[env.data.contact.geom] == 1, axis=1)
        for name in r["pad_contact_frames"]:
            if np.any(touched & np.any(pair == env.model.body(name).id, axis=1)):
                r["pad_contact_frames"][name] += 1


def run(job):
    root, rec = job
    i = rec["episode"]
    state, a = read(root, i)
    digest = sha(path(root, i))
    require(digest == rec.get("source_sha256", digest), "source checksum")
    rows = []
    for method, skip in methods(rec):
        if skip:
            rows.append({"episode": i, "method": method, "skipped": skip})
            continue
        task, template, poses = object_resets(rec, method)
        for p, c in itertools.product(PROFILES, repeat=2):
            env = get_env(task, p, c)
            objects = [k for k in poses if k != "target_t"]
            r = {
                "episode": i,
                "task": task,
                "physics": p,
                "control": c,
                "method": method,
                "mujoco": mujoco.__version__,
                "source_sha256": digest,
                "peak_lift_m": dict.fromkeys(objects, 0.0),
                "pad_contact_frames": dict.fromkeys(objects, 0),
            }
            try:
                setup(env, template, poses)
                replay(env, state, a, r, template=template, monitor=monitor)
                r["template"] = r.pop("layout")
                r["template_sha256"] = r.pop("layout_sha256")
                r["object_final"] = {k: vector(env.pose(k)) for k in objects}
                if task == "push_T":
                    r["angle_error_deg"] = float(
                        angle(env.pose("t")[3:], poses["target_t"][3:])
                    )
            except Exception as exc:  # noqa: BLE001 - retain exceptions per trajectory in batch logs
                r.update(error=repr(exc))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--estimates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    require(1 <= args.workers <= 18, "worker range")
    entries = list(map(json.loads, args.estimates.read_text().splitlines()))
    with (
        args.output.open("x") as out,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for rows in pool.map(run, ((args.root, r) for r in entries)):
            for r in rows:
                print(
                    json.dumps(r, allow_nan=False, separators=(",", ":")),
                    file=out,
                    flush=True,
                )
                if "error" in r:
                    print(r["episode"], r["error"])


if __name__ == "__main__":
    main()
