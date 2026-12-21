"""Replay a complete fixed-chunk RGB + proprioception panel and verify actions, observations and contact peaks."""

import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from emb.contact_audit import ContactAudit
from emb.libero import Libero
from emb.libero_split import source_id, split
from physics.libero_demo import pose_hash


def replay(item):
    r, root, m, chunk = item
    suite, task, ep, hardware = (r[k] for k in ("suite", "task", "episode", "hardware"))
    path = root / f"{suite}-{task}-{ep}-{int(hardware)}.npy"
    a = np.load(path, allow_pickle=False)
    assert hashlib.sha256(a.tobytes()).hexdigest() == r["actions_sha256"]
    assert np.all(np.abs(a) <= 1)
    assert a.shape == (r["steps"], 7)
    with Libero(
        suite,
        task,
        hardware_control=hardware,
        benchmark=True,
        support_v2=r["protocol"] == "libero-support-v2",
    ) as e:
        obs = e.reset(ep)
        assert not e.env.check_success()
        assert (r["source"], r["split"]) == (source_id(suite, task), split(suite, task))
        assert pose_hash(e) == r["initial_sha256"]
        if m and r["protocol"] == "libero-v1":
            assert r["initial_sha256"] == m["initial"]
        assert not r.get("passive", False) and (not m or not m["passive"])
        assert np.array_equal(a[:10], np.broadcast_to(e.neutral, (10, 7)))
        from emb.observations import packet

        views = hashlib.sha256()
        first = None
        audit = ContactAudit(e.model, e.data)
        with audit.observe():
            for i, c in enumerate(a, 1):
                if i >= 11 and (i - 11) % chunk == 0:
                    inputs = packet(e, obs, "rgb_proprio", reset=i == 11, seed=0)
                    assert set(inputs) == {
                        "reset",
                        "seed",
                        "instruction",
                        "robot0_eye_in_hand",
                        "agentview",
                        "proprio",
                    } and inputs["proprio"].shape == (8,)
                    for k, v in sorted(inputs.items()):
                        views.update(k.encode())
                        views.update(v.tobytes())
                obs, _, done, _trunc, info = e.step(c)
                if done:
                    assert i > 10 and info["success"] and i == r["steps"]
                    first = i
        assert r["queries"] == (len(a) - 11) // chunk + 1 and r["settling_steps"] == 10
        assert int(e.data.warning.number.sum()) == r["warnings"]
        assert first or len(a) == r["budget"] == 280
        assert views.hexdigest() == r["inputs_sha256"], (suite, task, hardware)
        assert (first is not None) == r["ever_success"] and first == r[
            "first_success_step"
        ]
        assert (
            audit.samples == r["samples"]
            and audit.peak_depth_mm() == r["peak_depth_mm"]
        )
        assert audit.peaks.get("pair_resultant_N", {}).get("value", 0) == r["pair_N"]
        return {
            k: r[k]
            for k in [
                "suite",
                "task",
                "hardware",
                "episode",
                "steps",
                "split",
                "ever_success",
                "peak_depth_mm",
                "pair_N",
                "warnings",
                "clipped_steps",
            ]
        }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Recheck completed fixed-chunk vision policy jobs using applied actions. Refuses passive resets."
    )
    p.add_argument(
        "paths", type=Path, nargs="+", help="Run directory or .err from runner"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--panel", choices=("test", "diagnostic", "both"), default="test")
    p.add_argument("--chunk", type=int, choices=range(1, 11), default=10)
    p.add_argument("--support-v2", action="store_true")
    args = p.parse_args()
    protocol = "libero-support-v2" if args.support_v2 else "libero-v1"
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Remove -O.")
    from emb.scorecard import REFERENCE, check, frozen, read, roster, summarize

    def key(r):
        return tuple(r[k] for k in ("suite", "task", "episode", "hardware"))

    oracle = {key(r): r for r in read(REFERENCE.with_name("libero-online.jsonl"))}
    jobs = []
    seen = {}
    for path in args.paths:
        root = Path(path.read_text().splitlines()[0]) if path.suffix == ".err" else path
        rows = list(map(json.loads, (root / "results.jsonl").read_text().splitlines()))
        assert len(rows) > 0 and len(rows) == len(set(map(key, rows)))
        dest = root / "manifest.json"
        if dest.exists():
            spec = json.loads(dest.read_text())
            assert {
                (spec["suite"], t, ep, hw)
                for t in spec["tasks"]
                for ep in spec["episodes"]
                for hw in spec["modes"]
            } == set(map(key, rows)), f"incomplete {dest}"
            for r in rows:
                assert all(
                    spec[k] == r[k]
                    for k in ("policy", "budget", "protocol", "track", "policy_seed")
                )
        for r in rows:
            check(r, protocol)
            assert r["track"] == "rgb_proprio"
            assert (
                seen.setdefault(key(r)[:3], r["initial_sha256"]) == r["initial_sha256"]
            )
            jobs.append((r, root, oracle.get(key(r)), args.chunk))
    ref = frozen(args.support_v2)
    panels = ("diagnostic", "test") if args.panel == "both" else (args.panel,)
    required = set().union(*(roster(panel) for panel in panels))
    if set(seen) != required:
        raise ValueError("Unexpected or missing episode")
    for panel in panels:
        subset = roster(panel)
        summarize(
            [r for r, *_ in jobs if key(r)[:3] in subset], panel, ref, protocol=protocol
        )
    with mp.get_context("spawn").Pool(args.workers) as p:
        for x in p.imap(replay, jobs):
            print(json.dumps(x), flush=True)
    print(f"Verified {len(jobs)} trajectories", file=sys.stderr)
