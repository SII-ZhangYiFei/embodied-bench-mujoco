"""Bounded, closed-loop benchmark rollouts. Use a trusted local worker via stdin/stdout."""

import argparse
import hashlib
import io
import json
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np

from .contact_audit import ContactAudit
from .libero import Libero
from .libero_split import indices, source_id, split
from .observations import TRACKS, packet


def send(worker, inputs, dim=7, max_chunk=10, timeout=180):
    # Bound both the write and the response (Linux main thread).
    def timed_out(*_):
        raise TimeoutError("Policy response deadline exceeded")

    previous = signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(timeout)
    try:
        return _exchange(worker, inputs, dim, max_chunk)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _exchange(worker, inputs, dim, max_chunk):
    buffer = io.BytesIO()
    np.savez(buffer, **inputs)
    worker.stdin.write(f"{buffer.tell()}\n".encode())
    worker.stdin.write(buffer.getbuffer())
    worker.stdin.flush()
    line = worker.stdout.readline(65537)
    if not line or len(line) > 65536 or not line.endswith(b"\n"):
        raise RuntimeError("Worker closed or sent invalid response")
    a = np.asarray(json.loads(line), dtype=float)
    if (
        a.ndim != 2
        or a.shape[1] != dim
        or not 1 <= len(a) <= max_chunk
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected 1-{max_chunk} finite {dim}D actions")
    return a


def trial(
    worker,
    suite,
    index,
    episode,
    hw,
    track,
    policy,
    root,
    budget=280,
    *,
    support_v2=False,
):
    from physics.libero_demo import pose_hash

    with Libero(
        suite, index, hardware_control=hw, benchmark=True, support_v2=support_v2
    ) as e:
        obs = e.reset(episode)
        passive = bool(e.env.check_success())
        start = pose_hash(e)
        audit = ContactAudit(e.model, e.data)
        actions = []
        n = 0
        first = None
        clipped = 0
        views = hashlib.sha256()
        from contextlib import nullcontext

        with audit.observe() if not passive else nullcontext():
            while not passive and len(actions) < budget:
                if not actions:
                    chunk = [e.neutral] * 10
                else:
                    inputs = packet(e, obs, track, reset=n == 0, seed=0)
                    for k, v in sorted(inputs.items()):
                        views.update(k.encode())
                        views.update(v.tobytes())
                    chunk = send(worker, inputs)
                    n += 1
                for a in chunk:
                    clipped += int(np.any(np.abs(a) > 1))
                    a = np.clip(a, -1, 1)
                    actions.append(a)
                    obs, _, done, trunc, info = e.step(a)
                    if info["success"] and n and first is None:
                        first = e.steps
                    if done or trunc or len(actions) == budget:
                        break
                if done or trunc:
                    break
        arr = np.array(actions, dtype="<f8").reshape((-1, 7))
        np.save(root / f"{suite}-{index}-{episode}-{int(hw)}.npy", arr)
        return {
            "suite": suite,
            "task": index,
            "episode": episode,
            "policy": policy,
            "track": track,
            "hardware": hw,
            "protocol": "libero-support-v2" if support_v2 else "libero-v1",
            "split": split(suite, index),
            "source": source_id(suite, index),
            "budget": budget,
            "steps": e.steps,
            "settling_steps": min(e.steps, 10),
            "queries": n,
            "clipped_steps": clipped,
            "initial_sha256": start,
            "inputs_sha256": views.hexdigest(),
            "actions_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
            "policy_seed": 0,
            "passive": passive or bool(info["success"] and not n),
            "ever_success": first is not None,
            "first_success_step": first,
            "samples": audit.samples,
            "peak_depth_mm": audit.peak_depth_mm(),
            "pair_N": audit.peaks.get("pair_resultant_N", {}).get("value", 0),
            "warnings": int(e.data.warning.number.sum()),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--tasks", type=int, nargs="+")
    p.add_argument("--episodes", type=int, nargs="+", default=[0])
    p.add_argument("--track", choices=TRACKS, required=True)
    p.add_argument("--partition", choices=["train", "validation", "test"])
    p.add_argument("--policy", required=True)
    p.add_argument("--support-v2", action="store_true")
    p.add_argument("--out", type=Path, default=Path("artifacts/policies"))
    p.add_argument(
        "--control", choices=("both", "baseline", "hardware"), default="both"
    )
    p.add_argument("worker", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.tasks is None:
        args.tasks = indices(args.suite)
        if not args.tasks:
            p.error("Unknown suite")
    worker = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
    if (
        not worker
        or min(args.episodes + args.tasks) < 0
        or len(set(args.tasks)) != len(args.tasks)
        or len(set(args.episodes)) != len(args.episodes)
    ):
        p.error("Supply unique nonnegative IDs and -- WORKER [ARGS]")
    if any(source_id(args.suite, i) is None for i in args.tasks):
        p.error("Task outside the frozen split")
    if args.partition:
        args.tasks = [i for i in args.tasks if split(args.suite, i) == args.partition]
        if not args.tasks:
            p.error("No tasks in this partition")
    root = args.out / uuid.uuid4().hex
    root.mkdir(parents=True)
    print(root, file=sys.stderr, flush=True)
    modes = [False, True] if args.control == "both" else [args.control == "hardware"]
    config = {
        "protocol": "libero-support-v2" if args.support_v2 else "libero-v1",
        "tasks": args.tasks,
        "suite": args.suite,
        "episodes": args.episodes,
        "policy": args.policy,
        "track": args.track,
        "policy_seed": 0,
        "modes": modes,
        "budget": 280,
    }
    (root / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    with (
        subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc,
        (root / "results.jsonl").open("x") as f,
    ):
        try:
            for ep in args.episodes:
                for task in args.tasks:
                    start = None
                    for hw in modes:
                        row = trial(
                            proc,
                            args.suite,
                            task,
                            ep,
                            hw,
                            args.track,
                            args.policy,
                            root,
                            support_v2=args.support_v2,
                        )
                        if start is not None and start != row["initial_sha256"]:
                            raise RuntimeError("Unpaired scene")
                        start = row["initial_sha256"]
                        record = json.dumps(row, allow_nan=False)
                        print(record, file=f, flush=True)
                        print(record, flush=True)
        finally:
            proc.stdin.close()
            if sys.exc_info()[0] is not None:
                proc.kill()
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise
        if code:
            raise RuntimeError("Worker failed")


if __name__ == "__main__":
    main()
