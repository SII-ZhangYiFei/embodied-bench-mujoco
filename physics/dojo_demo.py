"""Full 25 Hz replay of the official simulated X5 trajectories on fixed layout 0."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from emb import peer
from emb.assets import TASKS, layout
from emb.dojo import RoboDojo

REV = "7289160159f99f9a65d3dc56921b053e14676326"
SOURCE = (
    f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{REV}/data"
)
LEROBOT = SOURCE + "/RoboDojo_lerobot_v21_video"
CACHE = Path(".cache/dojo_demo")
NAMES = [f"{side}_joint_{i}" for side in ("left", "right") for i in range(7)]
ARMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]
PROFILES = ("baseline", "reference")


def require(test, reason):
    if not test:
        raise ValueError(reason)


@lru_cache
def metadata(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    require(manifest["sha"] == REV, "dataset revision")
    names = sorted(
        {
            row["rfilename"].split("/")[2]
            for row in manifest["siblings"]
            if row["rfilename"].startswith("data/RoboDojo/")
        }
    )
    info = json.loads((root / "info.json").read_bytes())
    require(
        info["fps"] == 25 and len(names) == 35 and len(set(names) & TASKS.keys()) == 34,
        "dataset variant",
    )
    for field in ["action", "observation.state"]:
        require(info["features"][field]["names"] == [NAMES], field + " ordering")
    tasks = {
        row["task_index"]: row["task"]
        for row in map(json.loads, (root / "tasks.jsonl").read_text().splitlines())
    }
    episodes = {
        row["episode_index"]: row
        for row in map(json.loads, (root / "episodes.jsonl").read_text().splitlines())
    }
    require(len(episodes) == 3500, "episode count")
    return names, tasks, episodes


def path(root, i):
    return root / f"episode_{i:06d}.parquet"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_stream(t, i, n):
    require(n > 1 and len(t) == n, "trajectory length")
    require(np.all(t["episode_index"].to_numpy() == i), "episode index")
    require(np.all(t["task_index"].to_numpy() == i // 100), "task index")
    require(np.array_equal(t["frame_index"].to_numpy(), np.arange(n)), "frame order")
    require(
        np.allclose(t["timestamp"].to_numpy(), np.arange(n) / 25, rtol=0, atol=1e-5),
        "timestamps",
    )
    obs, a = [
        np.array(t[k].to_pylist(), dtype=float) for k in ("observation.state", "action")
    ]
    for x in (obs, a):
        require(x.shape == (n, 14) and np.all(np.isfinite(x)), "robot vector")
    return obs, a


def read(root, i):
    import pyarrow.parquet as pq

    _names, tasks, episodes = metadata(root)
    require(episodes[i]["tasks"] == [tasks[i // 100]], "task description")
    return validate_stream(
        pq.read_table(path(root, i), use_threads=False), i, episodes[i]["length"]
    )


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def vector(x):
    return x.round(9).tolist()


def replay(env, state, a, r, *, template=0, monitor=None, restore_robot=False):
    initial = env.reset(template)["joint"]
    if restore_robot:
        # Only the first recorded joint positions are available. Keep the standard
        # home predicate, object reset and zero velocities. Set no subsequent state.
        require(env.steps == 0 and env.data.time == 0, "restore only at reset")
        r["neutral_state_max_abs"] = float(abs(initial - state[0]).max())
        x = state[0].reshape(2, 7)
        grip = x[:, 6] * 0.044
        env.data.qpos[:16] = env.data.ctrl[:16] = np.column_stack(
            [x[:, :6], grip, grip]
        ).ravel()
        mujoco.mj_forward(env.model, env.data)
        initial = env.observe()["joint"]
    steps = len(a)
    r.update(
        layout=template,
        layout_sha256=sha(layout(env.task, template)),
        horizon=env.horizon,
        source_frames=steps,
        peer=env.task in peer.TASKS,
        initial_state_max_abs=float(abs(initial - state[0]).max()),
        next_state_max_abs=float(abs(a[:-1] - state[1:]).max()),
        left_motion_rad=float(np.ptp(a[:, :6], axis=0).max()),
        right_motion_rad=float(np.ptp(a[:, 7:13], axis=0).max()),
        gripper_outside_0_1=int(((a[:, GRIP] < 0) | (a[:, GRIP] > 1)).sum()),
        action_first=vector(a[0]),
        action_last=vector(a[-1]),
        first_success=None,
        last_success=None,
        success_any=False,
        success_final=None,
        first_warning=None,
        steps=0,
        support_failed=False,
    )
    actual = np.empty_like(a)
    depth = 0.0
    for j, action in enumerate(a, 1):
        obs, _, success, _, info = env.step(action)
        actual[j - 1] = obs["joint"]
        if monitor is not None:
            monitor(env, obs, j, r)
        r["steps"] = j
        if info.get("support_failed"):
            r["support_failed"] = True
        if success:
            r["success_any"] = True
            if r["first_success"] is None:
                r["first_success"] = j
            r["last_success"] = j
        if r["first_warning"] is None and np.any(env.data.warning.number):
            r["first_warning"] = j
        if not (np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()):
            raise FloatingPointError(f"nonfinite at frame {j}")
        if env.data.ncon:
            depth = max(depth, -float(env.data.contact.dist.min()))
    err = actual - a
    warnings = {
        mujoco.mjtWarning(i).name: int(v)
        for i, v in enumerate(env.data.warning.number)
        if v
    }
    r.update(
        success_final=success,
        score=env.score,
        home=env.home(),
        warnings=warnings,
        max_depth_m=depth,
        elapsed_s=round(env.data.time, 6),
        actual_first=vector(actual[0]),
        actual_last=vector(actual[-1]),
        arm_rmse_rad=rms(err[:, ARMS]),
        arm_max_rad=float(abs(err[:, ARMS]).max()),
        grip_rmse_frac=rms(err[:, GRIP]),
        grip_max_frac=float(abs(err[:, GRIP]).max()),
        failure=None
        if success
        else ("support_failed" if r["support_failed"] else "terminal_false"),
    )
    if env.task == "push_T":
        r.update(
            lifted=env.lifted,
            xy_error_m=float(
                np.linalg.norm(env.pose("t")[:2] - env.pose("target_t")[:2])
            ),
        )
    if env.task == "stack_blocks":
        p = np.array([env.pose(f"block_{k}")[:3] for k in range(3)])
        r.update(
            max_xy_gap_m=float(
                np.max(
                    np.linalg.norm(np.diff(p[p[:, 2].argsort(), :2], axis=0), axis=1)
                )
            ),
            height_span_m=float(np.ptp(p[:, 2])),
        )
    return r


@lru_cache(maxsize=2)
def model(task, profile):
    return RoboDojo(task, physics=profile)


def run(job):
    root, i, *options = job
    restore_robot = bool(options and options[0])
    task = metadata(root)[0][i // 100]
    result = []
    try:
        state, a = read(root, i)
        digest = sha(path(root, i))
    except Exception as exc:  # noqa: BLE001 - retain exceptions per trajectory in batch logs
        return [
            {"task": task, "episode": i, "physics": p, "error": repr(exc)}
            for p in PROFILES
        ]
    for p in PROFILES:
        r = {
            "task": task,
            "episode": i,
            "physics": p,
            "source_sha256": digest,
            "mujoco": mujoco.__version__,
        }
        try:
            replay(model(task, p), state, a, r, restore_robot=restore_robot)
            json.dumps(r, allow_nan=False)
        except Exception as exc:  # noqa: BLE001 - retain exceptions per trajectory in batch logs
            r.update(error=repr(exc))
        result.append(r)
    return result


def worker_limit(requested):
    """Conservative upper bound for repeated dual-profile compilations on Linux."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                gib = int(line.split()[1]) / 2**20
                return min(requested, max(1, int((gib - 6) / 2.5)))
    return requested


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=CACHE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument(
        "--restore-offsets",
        action="store_true",
        help="separate replay for non-neutral initial states only, requires a source manifest",
    )
    ap.add_argument(
        "--sources", type=Path, help="sources.jsonl.gz from physics.dojo_demo_report"
    )
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--tasks", nargs="+", choices=sorted(TASKS))
    args = ap.parse_args()
    require(
        1 <= args.workers <= 18
        and 0 <= args.start < 100
        and 1 <= args.count <= 100 - args.start,
        "worker count or episode range",
    )
    names = metadata(args.root)[0]
    selection = set(args.tasks or set(names) & TASKS.keys())
    require(selection <= set(names), "no published episode")
    indices = [
        j * 100 + k
        for offset in range(args.start, args.start + args.count, 3)
        for j, task in enumerate(names)
        if task in selection
        for k in range(offset, min(offset + 3, args.start + args.count))
    ]
    # Schedule the slow ring and deformable-body simulations first to reduce
    # idle workers at the end. Pairing and the within-episode order are unchanged.
    hot = ("play_stacking_toy", "fold_clothes")
    indices.sort(
        key=lambda i: hot.index(names[i // 100]) if names[i // 100] in hot else len(hot)
    )
    if args.restore_offsets:
        import gzip

        require(args.sources is not None, "source manifest needed")
        with gzip.open(args.sources) as f:
            offsets = {
                r["episode"]
                for r in map(json.loads, f)
                if np.max(abs(np.asarray(r["initial_state"]) - RoboDojo.neutral)) > 1e-6
            }
        indices = [i for i in indices if i in offsets]
    workers = worker_limit(args.workers)
    if workers < args.workers:
        print(f"Reducing concurrency to {workers} for available RAM", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.output.open("x") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for rows in pool.map(
            run,
            ((args.root, i, args.restore_offsets) for i in indices),
            chunksize=3 if args.count % 3 == 0 else 1,
        ):
            for row in rows:
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")),
                    file=f,
                    flush=True,
                )
                if "error" in row:
                    print(row["episode"], row["physics"], row["error"], flush=True)


if __name__ == "__main__":
    main()
