"""Replay the fixed OpenPI panels with optional wrist approach damping. No inference."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from emb import scorecard
from emb.contact_audit import ContactAudit
from emb.libero import Libero
from physics.libero_demo import pose_hash
from physics.vision_revision import DATA, POLICIES


def scale(distance, previous):
    """Extrapolate one 50 ms command when closing. Do not anticipate separation."""
    if not np.isfinite((distance, previous)).all():
        raise ValueError("Nonfinite hand distance")
    gap = distance + min(0.0, distance - previous)
    if gap >= 0.030:
        return 1.0
    x = max(0.0, (gap - 0.010) / 0.020)
    return x * x * (3 - 2 * x)


def damp(controller, gain):
    """Shorten the existing OSC goal along linear and shortest rotational paths."""
    from scipy.spatial.transform import Rotation

    c = controller
    c.goal_pos = c.ee_pos + gain * (c.goal_pos - c.ee_pos)
    rot = Rotation.from_matrix(c.goal_ori @ c.ee_ori_mat.T).as_rotvec()
    c.goal_ori = Rotation.from_rotvec(rot * gain).as_matrix() @ c.ee_ori_mat


class WristAudit(ContactAudit):
    def __init__(self, env):
        super().__init__(env.model, env.data)
        if not np.isclose(self.dt, 0.002):
            raise ValueError("Expected 2 ms steps")
        self.arm = env.model.geom("robot0_link5_collision").id
        self.hand = env.model.geom("gripper0_hand_collision").id
        self.minimum = 0.2
        self.contacts = 0
        self.goals = []

    def gap(self):
        return mj.mj_geomDistance(self.model, self.data, self.arm, self.hand, 0.2, None)

    def install(self, c):
        upstream = c.set_goal

        def goal(*args, **kwargs):
            result = upstream(*args, **kwargs)
            dist = self.gap()
            gain = scale(dist, self.goals[-1][0] if self.goals else dist)
            self.goals.append((dist, gain))
            if gain < 1:
                damp(c, gain)
            return result

        c.set_goal = goal

    def sample(self):
        super().sample()
        gap = self.gap()
        if not np.isfinite(gap):
            raise ValueError("Nonfinite distance")
        self.minimum = min(self.minimum, gap)
        self.contacts += int(
            any(
                c.efc_address >= 0
                and (
                    (c.geom1 == self.arm and c.geom2 == self.hand)
                    or (c.geom2 == self.arm and c.geom1 == self.hand)
                )
                for c in self.data.contact
            )
        )


def commands(path, r):
    actions = np.load(path, allow_pickle=False)
    if (
        actions.dtype != np.dtype("<f8")
        or actions.shape != (r["steps"], 7)
        or not np.all(np.abs(actions) <= 1)
        or not np.all(actions[:10] == Libero.neutral)
        or hashlib.sha256(actions.tobytes()).hexdigest() != r["actions_sha256"]
    ):
        raise ValueError(f"Wrong applied commands for {path}")
    return actions


def replay(r, actions, guard):
    with Libero(
        r["suite"],
        r["task"],
        hardware_control=r["hardware"],
        benchmark=True,
        support_v2=True,
    ) as env:
        env.reset(r["episode"])
        if pose_hash(env) != r["initial_sha256"] or env.env.check_success():
            raise ValueError("Invalid or passive reset")
        audit = WristAudit(env)
        if guard:
            audit.install(env.env.robots[0].controller)
        with audit.observe():
            for a in actions:
                _, _, done, trunc, info = env.step(a)
                if done or trunc:
                    break
        if (
            audit.samples != env.steps * 25
            or (guard and len(audit.goals) != env.steps)
            or env.steps <= 10
            or env.data.warning.number.any()
        ):
            raise ValueError("Unexpected timing, passive success or solver warning")
        changed = [i for i, (_, g) in enumerate(audit.goals, 1) if g < 1]
        pair = audit.peaks["pair_resultant_N"]
        return {
            "steps": env.steps,
            "samples": audit.samples,
            "first_success_step": env.steps if info["success"] else None,
            "peak_depth_mm": audit.peak_depth_mm(),
            "pair_N": pair["value"],
            "peak_pair": pair["pair"],
            "peak_sample": pair["sample"],
            "force_exceed_samples": audit.exceed["pair_resultant_N"],
            "depth_exceed_samples": audit.exceed["depth_mm"],
            "min_wrist_mm": audit.minimum * 1000,
            "wrist_contact_samples": audit.contacts,
            "first_scaled": changed[0] if changed else None,
            "scaled_steps": len(changed),
            "zero_scale_steps": sum(1 for _, g in audit.goals if g == 0),
        }


def trial(job):
    r, path = job
    actions = commands(path, r)
    changed = replay(r, actions, True)
    # If the controller never changes a goal the two rollouts are identical.
    base = replay(r, actions, False) if changed["scaled_steps"] else changed
    if any(
        r[k] != base[k]
        for k in ("steps", "samples", "first_success_step", "peak_depth_mm", "pair_N")
    ):
        raise ValueError("Source rollout did not reproduce")
    return {
        **{
            k: r[k]
            for k in (
                "policy",
                "suite",
                "task",
                "episode",
                "hardware",
                "initial_sha256",
                "actions_sha256",
            )
        },
        "base": base,
        "damped": changed,
    }


def jobs(root):
    for model in ("pi0", "pi05"):
        part = f"{model}-support"
        rows = scorecard.read(DATA / (part + ".jsonl"))
        stats = scorecard.summarize(
            rows, "test", scorecard.frozen(True), protocol="libero-support-v2"
        )
        if stats["policy"] != POLICIES[model][0] or stats["track"] != "rgb_proprio":
            raise ValueError("Unexpected source policy or observations")
        for r in rows:
            name = "{}-{}-{}-{}.npy".format(
                r["suite"], r["task"], r["episode"], int(r["hardware"])
            )
            paths = list((root / part).rglob(name))
            if len(paths) != 1:
                raise ValueError(f"Expected one {part}/{name}")
            yield r, paths[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actions", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(trial, list(jobs(args.actions))):
            print(json.dumps(result, allow_nan=False), flush=True)
