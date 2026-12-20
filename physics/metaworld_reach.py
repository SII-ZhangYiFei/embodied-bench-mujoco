"""Search for reachability witnesses on timed-out states, independent of policy scores."""

import argparse
import hashlib
import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from emb.metaworld import make
from physics.integration_audit import Contacts

ROOT = Path(__file__).resolve().parents[1] / "docs/physics"
GAINS = (0.25, 0.5, 0.75, 1.25, 1.5, 2.0)


def pull_plug(obs, origin, step):
    """Approach above the plug, lower open jaws, squeeze, then pull outward."""
    target = origin.copy()
    target[0] += 0.005
    target[2] += 0.11 if step < 200 else 0.02
    if step >= 320:
        target[0] += min(0.12, (step - 320) * 0.001)
    return np.r_[np.clip(12 * (target - obs[:3]), -1, 1), -1.0 if step < 275 else 0.1]


def witnesses(rows):
    """Only count in-bounds trajectories in the new force-profile search."""
    return {
        (r["task"], r["episode"])
        for r in rows
        if r["success"]
        and (
            not r.get("force_control")
            or (
                max(r["peak_N"], r["pair_N"]) <= 500
                and max(r["peak_mm"], r["slide_mm"], r["hinge_deg"]) <= 5
            )
        )
    }


def probe(row, gain, bias=None):
    task, seed = row["task"], row["episode"]
    controlled = row.get("force_control", False)
    actions = hashlib.sha256()
    with make(task, repair=True, force_control=controlled) as e:
        obs = e.reset(seed)
        if hashlib.sha256(obs.tobytes()).hexdigest() != row[
            "initial_observation_sha256"
        ] or e.changes[0] != (row["changes"][0] if controlled else row["repair"]):
            raise ValueError(
                f"Unexpected initial state or configuration in {task} episode {seed}"
            )
        m, d = e.model, e.data

        audit = Contacts(m, d)
        e.env._step_mujoco_simulation = audit.advance
        origin = obs[4:7].copy()
        for step in range(e.horizon):
            if gain == "pull_plug":
                a = pull_plug(obs, origin, step)
            elif gain == "insert_waypoint" and step >= 105:
                # Carry above the opening before descent. Only the observable
                # palm and goal positions enter this secondary controller.
                target = obs[-3:] + np.array([0.0, 0.0, 0.12 if step < 175 else 0.055])
                a = np.r_[np.clip(15 * (target - obs[:3]), -1, 1), 0.65]
            else:
                a = e.scripted_action(obs).copy()
                if gain != "insert_waypoint":
                    a[:3] *= gain
                    if bias is not None:
                        a[:3] += bias
            actions.update(a.tobytes())
            obs, reward, done, truncated, info = e.step(a)
            if (
                d.warning.number.any()
                or e.env._did_see_sim_exception
                or not np.isfinite(np.r_[obs, reward, d.qpos, d.qvel, d.qacc]).all()
            ):
                raise RuntimeError((task, seed, e.steps))
            if done or truncated or info["success"]:
                break

        def peak(name):
            value = audit.peaks.get(name, {}).get("value", 0.0)
            return value if controlled else round(value, 4)

        return {
            "task": task,
            "episode": seed,
            "gain": gain,
            "bias": bias,
            "steps": e.steps,
            "success": info["success"],
            "peak_N": peak("N"),
            "peak_mm": peak("mm"),
            **(
                {
                    "force_control": True,
                    "pair_N": audit.contacts.peaks.get("pair_resultant_N", {}).get(
                        "value", 0.0
                    ),
                    "slide_mm": peak("slide_excess_mm"),
                    "hinge_deg": peak("hinge_excess_deg"),
                }
                if controlled
                else {}
            ),
            "actions_sha256": actions.hexdigest(),
        }


def failures(replays=None):
    if replays:
        for path in replays:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if not row["force_control"]:
                    raise ValueError("Expected force-control integration audit")
                if row["first"] is None:
                    yield row
        return

    for name in ("repair", "extra-repair"):
        for line in (ROOT / f"metaworld-{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if not row["success"]:
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--force-replays",
        nargs="+",
        type=Path,
        help="Probe all force-control timeouts in these integration audits",
    )
    args = parser.parse_args()
    missing = list(failures(args.force_replays))
    jobs = [(r, gain) for r in missing for gain in GAINS]
    jobs.extend(
        (r, "pull_plug")
        for r in missing
        if r.get("force_control") and r["task"] == "peg-unplug-side-v3"
    )
    jobs.extend(
        (r, "insert_waypoint")
        for r in missing
        if r.get("force_control") and r["task"] == "hand-insert-v3"
    )
    with get_context("spawn").Pool(args.workers) as pool:
        rows = pool.starmap(probe, jobs, chunksize=1)
        found = witnesses(rows)
        second = [
            (r, xyz)
            for r in missing
            if (r["task"], r["episode"]) not in found
            for xyz in product((0.25, 1.0, 2.0), repeat=3)
            if len(set(xyz)) > 1
        ]
        rows.extend(pool.starmap(probe, second, chunksize=1))
        found = witnesses(rows)
        third = [
            (r, 1.0, bias)
            for r in missing
            if (r["task"], r["episode"]) not in found
            for bias in product((-0.4, 0, 0.4), repeat=3)
            if any(bias)
        ]
        rows.extend(pool.starmap(probe, third, chunksize=1))
        # The last door case keeps slipping from the handle. Bias the pull along -X.
        found = witnesses(rows)
        doors = [
            (r, (1.0, y, z), (-x, 0.0, 0.0))
            for r in missing
            if r["task"] == "door-open-v3" and (r["task"], r["episode"]) not in found
            for y, z, x in product(
                (0.25, 1.0, 2.0), (0.25, 1.0, 2.0), (0.1, 0.25, 0.5, 0.75)
            )
        ]
        rows.extend(pool.starmap(probe, doors, chunksize=1))
        found = witnesses(rows)
        sticks = [
            (r, gain, (x, y, z))
            for r in missing
            if r.get("force_control")
            and r["task"] == "stick-pull-v3"
            and (r["task"], r["episode"]) not in found
            for gain, x, y, z in product(
                (0.75, 1.0), (-0.25, 0.25), (-0.12, 0.0, 0.12), (-0.15, 0.0, 0.15)
            )
        ]
        rows.extend(pool.starmap(probe, sticks, chunksize=1))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
