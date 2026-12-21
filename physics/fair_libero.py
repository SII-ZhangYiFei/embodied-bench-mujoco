"""Check deterministic resets and action-identical open-loop transfers."""

import argparse
import hashlib
import json
import random
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.libero import Libero
from emb.libero_rng import isolated, snapshot
from emb.variants import catalogue
from physics.libero_demo import pose_hash, release_models, restore, task_map
from physics.panda_control import Audit


def rng_fingerprint():
    py, (name, state, *tail) = snapshot()
    return hashlib.sha256(str((py, name, tail)).encode() + state.tobytes()).hexdigest()


def sample(env, ep):
    obs = env.reset(ep)
    start = pose_hash(env)
    pos = env.model.body_pos.copy()
    state = np.asarray(obs["object-state"]).copy()
    _, _, _, _, info = env.step(env.neutral)
    return start, pos, state, pose_hash(env), env.data.ncon, info["success"]


def resets(job):
    suite, task, benchmark = job
    random.seed(91)
    np.random.seed(91)
    before = rng_fingerprint()
    with Libero(suite, task, benchmark=benchmark) as e:
        ep = 1 if e.states is None or len(e.states) > 1 else 0
        first = sample(e, 0)
        constructor_preserved = before == rng_fingerprint()
        again = sample(e, 0)
        np.random.rand(512)
        for _ in range(512):
            random.random()
        before = rng_fingerprint()
        second = sample(e, ep)
        last = sample(e, 0)
    del e
    release_models()
    with Libero(suite, task, benchmark=benchmark) as e:
        fresh = sample(e, ep)
    preserved = constructor_preserved and before == rng_fingerprint()

    def equals(a, b):
        return bool(a[0] == b[0] and np.array_equal(a[2], b[2]) and a[3:] == b[3:])

    return {
        "suite": suite,
        "task": task,
        "benchmark": benchmark,
        "other_episode": ep,
        "start": first[0],
        "repeat": again[0],
        "max_shift_mm": float(np.linalg.norm(again[1] - first[1], axis=1).max() * 1000),
        "same_reset": equals(first, again),
        "same_after_other": equals(first, last),
        "same_as_fresh": equals(second, fresh),
        "caller_rng_preserved": preserved,
        "neutral_success": bool(first[5]),
    }


def variant_rows(family):
    if family == "libero":
        for group in ("goal", "spatial", "object", "10", "90"):
            for index in range(90 if group == "90" else 10):
                yield f"libero_{group}", index
    else:
        seen = set()
        for suite, entries in sorted(catalogue(family).items()):
            for index, item in enumerate(entries):
                group = (suite, item.category)
                if group not in seen:
                    seen.add(group)
                    yield suite, index


def replay_jobs(family, cache):
    # Resolve exactly the previously published episodes, including category
    # perturbations. A source trajectory may supply several variant rows.
    lookup = {
        (s, i): key
        for key, items in task_map(family, all_variants=True).items()
        for s, i in items
    }
    prior = Path("docs/physics/calibration/panda.jsonl")
    pairs = {}
    for row in map(json.loads, prior.read_text().splitlines()):
        if row.get("ablation") or row["suite"].split("_")[0] != family:
            continue
        key = (row["suite"], row["task"], row["episode"])
        label = row["hardware"]
        if label in pairs.setdefault(key, {}):
            raise ValueError("Duplicate record")
        pairs[key][label] = row
    if len(pairs) != (130 if family == "libero" else 80):
        raise ValueError("Missing calibration episodes")
    for (suite, task, episode), pair in pairs.items():
        if set(pair) != {False, True} or episode != 0:
            raise ValueError("Unexpected calibration pair")
        src = cache / "traces" / lookup[(suite, task)] / "0.npz"
        yield (suite, task, episode, src, pair)


def replay(job):
    suite, task, episode, src, pair = job
    result = []
    with np.load(src, allow_pickle=False) as demo:
        xml = demo["model"].item()
        initial = demo["states"][0]
        commands = demo["actions"]
    conditions = [(False, False), (True, False)]
    if pair is not None:
        conditions.append((False, True))
    for hardware, neutral in conditions:
        with Libero(suite, task, benchmark=True, hardware_control=hardware) as e:
            # One fresh environment per XML. Never mix source-state replay
            # with public online evaluation in a single instance.
            isolated(restore)(e, xml, initial, episode)
            start = pose_hash(e)
            original = pair[hardware] if pair is not None else None
            if original is not None and (
                start != original["start_hash"]
                or e.origin != original["origin"]
                or hashlib.sha256(commands.tobytes()).hexdigest()
                != original["action_hash"]
                or len(commands) != original["steps"]
            ):
                raise ValueError(f"Source mismatch {suite} {task}")
            actions = np.tile(e.neutral, (len(commands), 1)) if neutral else commands
            audit = Audit(e)
            first = None
            streak = 0
            with audit.observe():
                for action in actions:
                    _, _, _, _, info = e.step(action)
                    final = bool(info["success"])
                    if final and first is None:
                        first = e.steps
                    streak = streak + 1 if final else 0
            metrics = {"ever": first is not None, "final": final, **audit.report()}
            mismatch = (
                []
                if neutral or original is None
                else [k for k, v in metrics.items() if v != original[k]]
            )
            result.append(
                {
                    "suite": suite,
                    "task": task,
                    "episode": episode,
                    "hardware": hardware,
                    "neutral": neutral,
                    "origin": e.origin,
                    "start_hash": start,
                    "action_hash": hashlib.sha256(actions.tobytes()).hexdigest(),
                    "steps": len(actions),
                    "first_success_step": first,
                    "terminal_success_steps": streak,
                    "final_hash": pose_hash(e),
                    "warnings": int(e.data.warning.number.sum()),
                    "changed_metrics": mismatch,
                    "entry_depth_mm": audit.entry.get("depth_mm", 0.0),
                    "peak_depth_mm": audit.peak_depth_mm(),
                    "peak_pair": audit.peaks.get("pair_resultant_N", {}).get(
                        "pair", []
                    ),
                    "peak_sample": audit.peaks.get("pair_resultant_N", {}).get(
                        "sample"
                    ),
                    **metrics,
                }
            )
        del e
        release_models()
    if len({row["start_hash"] for row in result}) != 1:
        raise ValueError("Unpaired source")
    return result


def execute(job):
    try:
        return [resets(job)] if len(job) == 3 else replay(job)
    finally:
        release_models()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["libero", "pro", "plus"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay-cache", type=Path)
    args = p.parse_args()
    jobs = (
        list(replay_jobs(args.family, args.replay_cache))
        if args.replay_cache
        else [(s, i, b) for s, i in variant_rows(args.family) for b in (False, True)]
    )
    with get_context("spawn").Pool(args.workers) as pool:
        for batch in pool.imap(execute, jobs):
            for result in batch:
                print(json.dumps(result, allow_nan=False), flush=True)
