"""Audit all generated tasks. Store missing predicates separately from failed resets."""

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from emb.bddl_scene import BDDLScene, names
from emb.behavior import problem
from emb.diagnostics import deepest


def check(job):
    task, profile, seed, steps, size, *flags = job
    row = {"task": task, "profile": profile, "seed": seed, "steps": steps, "size": size}
    hw = bool(len(flags) > 1 and flags[1])
    if hw:
        row["hardware_control"] = True
    try:
        with BDDLScene(
            task,
            physics=profile,
            extra_tools=bool(flags and flags[0]),
            hardware_control=hw,
        ) as e:
            e.reset(seed)
            info = e.outcome()[-1]
            row.update(
                scored=info["scored"],
                added_tools=info["added_tools"],
                initial=info["success"],
                goal_gaps=info["unsupported_goal"],
                init_gaps=info["unsupported_initial"],
                objects=len(e.specs) - len(e.process.inactive if e.process else ()),
                reset_sha256=hashlib.sha256(
                    e.data.qpos.tobytes()
                    + e.data.qvel.tobytes()
                    + e.data.xpos.tobytes()
                    + e.data.xquat.tobytes()
                ).hexdigest(),
            )
            bad = []
            row["initial_predicates_checked"] = 0
            for raw in problem(task)[":init"]:
                positive = raw[0] != "not"
                op, *args = raw if positive else raw[1]
                if op == "inroom" or op in e.init_gaps or args[0].startswith("agent."):
                    continue
                if op == "future" and args[0] not in e.specs and not e.process:
                    continue
                row["initial_predicates_checked"] += 1
                if bool(e.test(op, *args)) != positive:
                    bad.append(raw)
            row["process_model"] = bool(e.process)
            row["mismatch"] = bad
            peak = deepest(e)
            row["passive_success"] = False
            for _ in range(steps):
                info = e.step(e.neutral)[-1]
                row["passive_success"] |= bool(info["success"])
                c = deepest(e)
                if c.get("depth_mm", 0) > peak.get("depth_mm", 0):
                    peak = c
                if (
                    e.data.warning.number.any()
                    or not np.isfinite(
                        np.r_[e.data.qpos, e.data.qvel, e.data.qacc]
                    ).all()
                ):
                    raise ValueError("solver")
            row["terminal"] = info["success"]
            row["peak_mm"] = round(peak.get("depth_mm", 0), 4)
            if row["peak_mm"] > 5:
                row["pair"] = peak["bodies"]
            if size:
                for camera in e.cameras:
                    rgb = e.render(camera, size)
                    if np.ptp(rgb) == 0:
                        raise ValueError("blank " + camera)
            row["ok"] = True
    except Exception as exc:  # noqa: BLE001 - isolate failures in the sweep
        row.update(ok=False, error=str(exc)[:220])
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--hardware-control", action="store_true")
    p.add_argument("--extra-tools", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip complete trials at identical configuration in a previous invocation",
    )
    args = p.parse_args()
    if args.steps < 1 or args.size < 0:
        p.error("Require positive steps and non-negative camera size")
    args.path.parent.mkdir(exist_ok=True, parents=True)
    done = set()
    if args.resume and args.path.exists():
        for row in map(json.loads, args.path.read_text().splitlines()):
            if (
                row["size"] != args.size
                or row["steps"] != args.steps
                or row["seed"] != args.seed
                or row.get("extra_tools", False) != args.extra_tools
                or row.get("hardware_control", False) != args.hardware_control
            ):
                p.error("Cannot mix configurations")
            if row["ok"]:
                done.add((row["task"], row["profile"]))
    jobs = [
        (
            n,
            profile,
            args.seed,
            args.steps,
            args.size,
            args.extra_tools,
            args.hardware_control,
        )
        for n in args.tasks or names()
        for profile in ("baseline", "reference")
        if (n, profile) not in done
    ]
    with (
        mp.get_context("spawn").Pool(args.workers, maxtasksperchild=40) as pool,
        args.path.open("a" if args.resume else "x") as dest,
    ):
        for r in pool.imap(check, jobs):
            r["extra_tools"] = args.extra_tools
            print(json.dumps(r, sort_keys=True), file=dest, flush=True)
