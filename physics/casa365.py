"""Resume paired RoboCasa365 CPU dynamics checks, with separate task and contact outcomes."""

import argparse
import gc
import json
import signal
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.casa365 import Casa365, kitchens


def timeout(*args):
    raise TimeoutError("scene exceeded 180 seconds")


def check(job):
    task, physics, episode, steps, size, split, repair = job
    result = {
        "task": task,
        "physics": physics,
        "episode": episode,
        "steps": steps,
        "size": size,
        "split": split,
    }
    if repair:
        result["repair"] = True
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(180)
    try:
        with Casa365(task, physics=physics, split=split, repair=repair) as e:
            e.reset(episode)
            result["scene"] = [int(e.meta[k]) for k in ("layout_id", "style_id")]
            result["objects"] = [
                Path(c["info"]["mjcf_path"]).parent.name
                for c in e.meta["object_cfgs"]
                if c.get("info", {}).get("mjcf_path")
            ]
            result["masses"] = [
                [x["category"], round(x["baseline_g"], 3), round(x["reference_g"], 3)]
                for x in e.changes
                if x["basis"] != "retained"
            ]
            if repair:
                result.update(
                    repairs=e.repairs,
                    initial_hash=e.env.initial_pose_hash,
                    initial_depth_mm=e.env.initial_depth_mm,
                )
            d = e.data
            peak = 0.0
            for _ in range(steps):
                _, _, success, _, _ = e.step(e.neutral)
                if (
                    not np.isfinite(np.r_[d.qpos, d.qvel, d.qacc]).all()
                    or d.warning.number.any()
                ):
                    raise ValueError("state or solver warning")
                peak = max(peak, float(abs(d.qvel).max()))
            result.update(
                success=success,
                peak_speed=round(peak, 5),
                penetration_mm=round(
                    max([0.0] + [-1000 * c.dist for c in d.contact]), 4
                ),
            )
            if size:
                for name in e.cameras:
                    img = e.render(name, size)
                    if img.shape != (size, size, 3) or np.ptp(img) == 0:
                        raise ValueError("invalid camera " + name)
            result["ok"] = True
    except Exception as exc:  # noqa: BLE001 - isolate each upstream task
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:420])
    finally:
        signal.alarm(0)
        gc.collect()
    return result


def summarize(rows):
    """Use only the latest result for each task, profile and test configuration."""
    data = {}
    for r in rows:
        key = tuple(r[k] for k in ("task", "episode", "steps", "size", "split"))
        key += (r.get("repair", False),)
        data.setdefault(key, {})[r["physics"]] = r
    report = {}
    for profile in ("baseline", "reference"):
        trials = [pair[profile] for pair in data.values() if profile in pair]
        passed = [r for r in trials if r["ok"]]
        report[profile] = {
            "attempted": len(trials),
            "passed": len(passed),
            "over_5mm": sum(r["penetration_mm"] > 5 for r in passed),
            "pre_settle_checked": sum("initial_depth_mm" in r for r in passed),
            "pre_settle_over_5mm": sum(
                r.get("initial_depth_mm", 0) > 5 for r in passed
            ),
            "mass_changes": sum(len(r["masses"]) for r in passed),
            "failed_tasks": [r["task"] for r in trials if not r["ok"]],
        }
    pairs = [
        (pair["baseline"], pair["reference"])
        for pair in data.values()
        if all(pair.get(k, {}).get("ok") for k in ("baseline", "reference"))
    ]
    report["paired_count"] = len(pairs)
    report["different_scene_or_objects"] = sorted(
        r["task"]
        for r, s in pairs
        if r["scene"] != s["scene"] or r["objects"] != s["objects"]
    )
    if any(key[-1] for key in data):
        report["different_initial_states"] = [
            r["task"]
            for r, s in pairs
            if r.get("initial_hash") != s.get("initial_hash")
        ]
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--repair", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tasks", nargs="+")
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=["baseline", "reference"],
        default=["baseline", "reference"],
    )
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--split", choices=["all", "target", "pretrain"], default="all")
    p.add_argument(
        "--isolate",
        action="store_true",
        help="Start a fresh worker for each task and profile",
    )
    args = p.parse_args()
    if args.report_only:
        print(
            json.dumps(
                summarize(map(json.loads, args.output.read_text().splitlines())),
                indent=2,
            )
        )
        return
    if args.steps <= 0 or args.size < 0:
        p.error("expected positive steps and nonnegative image size")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.touch(exist_ok=True)
    seen = {
        (
            x["task"],
            x["physics"],
            x["episode"],
            x["steps"],
            x["size"],
            x["split"],
            x.get("repair", False),
        )
        for x in map(json.loads, args.output.read_text().splitlines())
        if x["ok"]
    }
    jobs = [
        (t, p, args.episode, args.steps, args.size, args.split, args.repair)
        for t in (args.tasks or kitchens())
        for p in args.profiles
    ]
    with (
        get_context("spawn").Pool(
            args.workers, maxtasksperchild=1 if args.isolate else 10
        ) as pool,
        args.output.open("a") as f,
    ):
        for result in pool.imap_unordered(
            check, [job for job in jobs if job not in seen]
        ):
            print(json.dumps(result), file=f, flush=True)
    print(
        json.dumps(
            summarize(map(json.loads, args.output.read_text().splitlines())), indent=2
        )
    )


if __name__ == "__main__":
    main()
