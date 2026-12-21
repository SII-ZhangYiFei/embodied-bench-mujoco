"""Task-balanced Meta-World regression panel. These are public local splits."""

import argparse
import hashlib
import json
import multiprocessing
import re
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np

from .contact_audit import ContactAudit
from .metaworld import make
from .observations import packet
from .policy_runner import send

DATA = Path(__file__).resolve().parents[1] / "docs/physics/protocol"
PROFILES = ("original", "hardware", "repaired")
REVISION = DATA.parent / "revision"
PANEL_PROFILES = (*PROFILES, "cushioned")
SCALE = DATA.parent / "scale"
SCALE_PROFILES = ("tabletop", "wood", "support")
RUN_PROFILES = (*PANEL_PROFILES, "fixture", *SCALE_PROFILES)
SEEDS = {
    "random20": tuple(range(151001, 151021)),
    "transfer": tuple(range(340001, 340005)),
    "train": tuple(range(18)),
    "validation": tuple(range(1301, 1307)),
    "test": tuple(range(270001, 270005)),
}


def tasks():
    rows = json.loads((DATA / "contacts-mw.json").read_text())["tasks"]
    if (
        len({r["task"] for r in rows}) != 50
        or len(rows) != 50
        or any(not r["profiles"]["original"]["ever"] for r in rows)
    ):
        raise ValueError("Incomplete reference witnesses")
    return sorted(r["task"] for r in rows)


def fingerprint(e, obs):
    start = hashlib.sha256()
    for x in (obs, e.data.qpos, e.data.qvel, e.model.body_pos, e.model.body_quat):
        start.update(x.tobytes())
    return start.hexdigest()


def run(job, worker=None, *, details=False):
    task, seed, policy, track, partition, profile = job
    with make(task, hardware_control=profile != "original") as e:
        obs = e.reset(seed)
        start = fingerprint(e, obs)
        if profile == "repaired":
            from .metaworld_repair import hardware_repair

            obs = hardware_repair(e, obs)
        elif profile == "cushioned":
            from .metaworld_cushion import configure

            obs = configure(e, obs)
        elif profile == "fixture":
            from .metaworld_cushion import configure_fixture

            obs = configure_fixture(e, obs)
        elif profile in SCALE_PROFILES:
            from .metaworld_support import configure

            obs = configure(e, obs, profile)
        rollout_start = fingerprint(e, obs)
        audit = ContactAudit(e.model, e.data)
        first = None
        rng = np.random.default_rng([20261221, tasks().index(task), seed])
        digest = hashlib.sha256()
        with audit.observe():
            for i in range(500):
                if worker is not None:
                    a = send(
                        worker,
                        packet(e, obs, track, reset=i == 0, seed=0),
                        dim=4,
                        max_chunk=1,
                    )[0]
                elif policy == "upstream":
                    a = e.scripted_action(obs)
                elif policy == "neutral":
                    a = e.neutral
                elif policy == "random":
                    a = rng.uniform(-1.0, 1.0, 4)
                else:
                    raise ValueError(policy)
                digest.update(np.asarray(a, dtype="<f8").tobytes())
                obs, r, term, trunc, info = e.step(a)
                if not np.isfinite(r) or e.env._did_see_sim_exception:
                    raise RuntimeError("Nonfinite rollout")
                if info["success"] and first is None:
                    first = i + 1
                if term or trunc:
                    break
        if e.steps != 500 or audit.samples != 2500:
            raise RuntimeError("Changed episode length")
        return {
            "task": task,
            "seed": seed,
            "policy": policy,
            "track": track,
            "protocol": "mw-v1",
            "split": partition,
            "profile": profile,
            "initial_sha256": start,
            "rollout_sha256": rollout_start,
            "steps": e.steps,
            "action_sha256": digest.hexdigest(),
            "first": first,
            "ever": first is not None,
            "final": bool(info["success"]),
            "samples": audit.samples,
            "depth_mm": audit.peak_depth_mm(),
            "pair_N": audit.peaks.get("pair_resultant_N", {}).get("value", 0),
            "point_N": audit.peaks.get("point_normal_N", {}).get("value", 0),
            "warnings": int(e.data.warning.number.sum()),
            **({"contacts": audit.summary()} if details else {}),
        }


def evaluate(rows, partition, reference=None, repaired=None):
    panel = tasks()
    expected = {(t, s) for t in panel for s in SEEDS[partition]}
    if len(rows) != len(expected) or {(r["task"], r["seed"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate result")
    if len({(r["policy"], r["track"], r["profile"]) for r in rows}) != 1:
        raise ValueError("Mixed tracks or policies")
    counts = {t: 0 for t in panel}
    for r in rows:
        first = r["first"]
        if (
            r["protocol"] != "mw-v1"
            or r["split"] != partition
            or r["profile"] not in RUN_PROFILES
            or (
                r["profile"] in ("original", "hardware")
                and r["initial_sha256"] != r["rollout_sha256"]
            )
            or r["track"] not in ("state", "rgb", "rgbd")
            or not isinstance(r["policy"], str)
            or not r["policy"].strip()
            or any(
                type(r[k]) is not int for k in ("seed", "steps", "samples", "warnings")
            )
            or not all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("initial_sha256", "action_sha256", "rollout_sha256")
            )
            or r["steps"] != 500
            or r["samples"] != 2500
            or r["ever"] is not (first is not None)
            or (first is not None and (type(first) is not int or not 1 <= first <= 500))
            or type(r["final"]) is not bool
            or (r["final"] and not r["ever"])
            or not all(
                np.isfinite(r[k]) and r[k] >= 0
                for k in ("pair_N", "depth_mm", "point_N", "warnings")
            )
        ):
            raise ValueError("Malformed result")
        if (
            reference is not None
            and r["initial_sha256"] != reference[r["task"], r["seed"]]
        ):
            raise ValueError("Unpaired reset")
        if (
            r["profile"] in ("repaired", "cushioned", "fixture", *SCALE_PROFILES)
            and repaired is not None
            and r["rollout_sha256"] != repaired[r["task"], r["seed"]]
        ):
            raise ValueError("Unpaired repair")
        counts[r["task"]] += int(r["ever"] and not r["warnings"])
    by_task = np.array(list(counts.values())) / len(SEEDS[partition])
    bootstrap = (
        np.random.default_rng(0).choice(by_task, (10000, len(by_task))).mean(axis=1)
    )
    return {
        "n": len(rows),
        "policy": rows[0]["policy"],
        "track": rows[0]["track"],
        "partition": partition,
        "profile": rows[0]["profile"],
        "ever": sum(counts.values()),
        "screened_ever": sum(
            r["ever"]
            and not r["warnings"]
            and r["depth_mm"] <= 5
            and max(r["point_N"], r["pair_N"]) <= 500
            for r in rows
        ),
        "final": sum(r["final"] for r in rows),
        "macro_ever": float(by_task.mean()),
        "task_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "over_5mm": sum(r["depth_mm"] > 5 for r in rows),
        "over_500N": sum(max(r["pair_N"], r["point_N"]) > 500 for r in rows),
        "warning_episodes": sum(bool(r["warnings"]) for r in rows),
        "success_count_per_task": counts,
    }


def references(partition, profile):
    """Match the common pre-treatment reset and the profile-specific start."""
    # Fixture compliance acts only after the same cushioned reset.
    if profile in ("fixture", *SCALE_PROFILES):
        profile = "cushioned"
    if partition == "random20":
        from .scorecard import read

        records = read(SCALE / "mw-random20.jsonl")
        baseline = [r for r in records if r["profile"] == "fixture"]
        frozen = {(r["task"], r["seed"]): r["initial_sha256"] for r in baseline}
        repaired = {(r["task"], r["seed"]): r["rollout_sha256"] for r in baseline}
        return frozen, repaired if profile == "cushioned" else None
    if partition not in ("test", "transfer"):
        return None, None
    if partition == "transfer":
        rows = list(
            map(json.loads, (REVISION / "mw-transfer.jsonl").read_text().splitlines())
        )
        base = [r for r in rows if r["profile"] == "original"]
        selected = [r for r in rows if r["profile"] == profile]
    else:
        base = list(map(json.loads, (DATA / "mw-test.jsonl").read_text().splitlines()))
        selected = base
        if profile in ("repaired", "cushioned"):
            folder = REVISION if profile == "cushioned" else DATA
            selected = list(
                map(
                    json.loads,
                    (folder / f"mw-{profile}.jsonl").read_text().splitlines(),
                )
            )
    frozen = {(r["task"], r["seed"]): r["initial_sha256"] for r in base}
    repaired = {(r["task"], r["seed"]): r["rollout_sha256"] for r in selected}
    return frozen, repaired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", default="upstream")
    p.add_argument("--split", choices=SEEDS, default="test")
    p.add_argument("--track", choices=["rgb", "rgbd", "state"], default="state")
    p.add_argument("--profile", choices=RUN_PROFILES, default="original")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("artifacts/mw-panel"))
    p.add_argument("worker", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
    builtin = args.policy in ("neutral", "random", "upstream")
    if builtin == bool(command) or (builtin and args.track != "state"):
        p.error(
            "Builtins use state. For external policies supply a new policy name and -- COMMAND"
        )
    jobs = [
        (t, s, args.policy, args.track, args.split, args.profile)
        for t in tasks()
        for s in SEEDS[args.split]
    ]
    dest = args.out / uuid.uuid4().hex
    dest.mkdir(parents=True)
    print(dest, file=sys.stderr, flush=True)
    rows = []

    def collect(results):
        with (dest / "episodes.jsonl").open("x") as f:
            for r in results:
                print(json.dumps(r, allow_nan=False), file=f, flush=True)
                rows.append(r)

    if builtin:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            collect(pool.imap(run, jobs))
    else:
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc:
            try:
                collect(run(job, proc) for job in jobs)
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("Policy failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
    frozen, repaired = references(args.split, args.profile)
    summary = evaluate(rows, args.split, frozen, repaired)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (dest / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
