"""Fetch policy timing study, using the same hardware profile throughout."""

import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from emb.contact_audit import ContactAudit
from emb.native_tasks import make
from examples.fetch import feedback

TASKS = ("FetchPush-v4", "FetchPickAndPlace-v4")
NATIVE = 50
EXTENDED = 150


def move(error, gripper):
    command = error * 19.0
    return np.r_[command / max(1, np.linalg.norm(command)), gripper]


class Policy:
    """Switch motion phases using only public task observations."""

    def __init__(self):
        self.stage = "approach"
        self.still = 0
        self.slide = None
        self.anchor = None
        self.overhead = None

    def pick(self, obs):
        state = obs["observation"]
        hand, block, fingers = state[:3], state[3:6], state[9:11]
        error = block - hand
        if self.anchor is None:
            self.anchor = block.copy()
        if self.stage == "approach":
            # Both slides must individually clear half the block width.
            if np.linalg.norm(error[:2]) < 0.004 and min(fingers) > 0.0265:
                self.stage = "lower"
            else:
                return move(error + [0, 0, 0.048], 1 if min(fingers) <= 0.0265 else 0)
        if self.stage == "lower":
            if np.linalg.norm(error + [0, 0, 0.006]) < 0.009:
                self.stage = "close"
                self.location = block + [0, 0, 0.006]
            else:
                return move(error + [0, 0, 0.006], 0)
        if self.stage == "close":
            # Confirm that neither finger is fully closed and both have
            # settled near the expected object width for two observations.
            if (
                self.slide is not None
                and max(fingers) < 0.026
                and min(fingers) > 0.020
                and max(abs(fingers - self.slide)) < 0.00025
            ):
                self.still += 1
            else:
                self.still = 0
            self.slide = fingers.copy()
            if self.still >= 2:
                self.stage = "lift"
            else:
                return move(self.location - hand, -1)
        if self.stage == "lift":
            if block[2] - self.anchor[2] > 0.012:
                self.stage = "transport"
            else:
                return move(self.anchor + [0, 0, 0.045] - hand, -1)
        # The target can be in mid-air. Keep gripping through the last step.
        return move(obs["desired_goal"] - block, -1)

    def push(self, obs):
        state = obs["observation"]
        hand, block = state[:3], state[3:6]
        direction = obs["desired_goal"] - block
        direction[2] = 0
        distance = np.linalg.norm(direction)
        direction /= distance + 1e-9
        target = block - 0.066 * direction
        if self.stage == "approach":
            # Rise over the block only when the straight path crosses it.
            path = target - hand
            if self.overhead is None:
                xy = path[:2]
                fraction = np.clip(
                    (block[:2] - hand[:2]) @ xy / max(xy @ xy, 1e-12), 0, 1
                )
                self.overhead = (
                    np.linalg.norm(hand[:2] + fraction * xy - block[:2]) < 0.059
                )
            if self.overhead and hand[2] - block[2] < 0.050:
                gap = max(0.0, np.linalg.norm(block[:2] - hand[:2]) - 0.067)
                path[:2] *= min(1.0, gap / max(np.linalg.norm(path[:2]), 1e-12))
                path[2] = 0.055 + block[2] - hand[2]
                return move(path, 0)
            if np.linalg.norm(path[:2]) < 0.006:
                self.stage = "lower"
            else:
                return move(path + [0, 0, 0.056 if self.overhead else 0.001], 0)
        if self.stage == "lower":
            if hand[2] - block[2] < 0.008:
                self.stage = "push"
            else:
                return move(target - hand + [0, 0, 0.001], 0)
        if distance < 0.041:
            self.stage = "stop"
        if self.stage == "stop":
            return move(np.array([0.0, 0.0, 0.53 - hand[2]]), 0)
        # Reposition if the block has slipped off the push axis.
        offset = block - hand
        gap = np.linalg.norm(offset[:2])
        if gap > 0.082 or (offset @ direction < 0.032 and gap > 0.038):
            self.stage = "approach"
            self.overhead = True
            return move(np.array([0, 0, 0.055]), 0)
        return move(0.027 * direction + [0, 0, block[2] + 0.001 - hand[2]], 0)


class StepAudit(ContactAudit):
    """Retain the worst active penetration within each control interval."""

    def __init__(self, model, data):
        super().__init__(model, data)
        block = model.body("object0").id
        self.finger_pairs = {
            tuple(sorted((block, model.body(f"robot0:{side}_gripper_finger_link").id)))
            for side in ("l", "r")
        }
        self.peak_motor_N = 0.0
        self.peak_speed_m_s = 0.0

    def sample(self):
        super().sample()
        if self.model.nu:
            self.peak_motor_N = max(
                self.peak_motor_N, float(np.max(np.abs(self.data.actuator_force)))
            )
            self.peak_speed_m_s = max(
                self.peak_speed_m_s, float(np.max(np.abs(self.data.actuator_velocity)))
            )

    def record(self, key, value, pair):
        if key == "pair_resultant_N" and pair in self.finger_pairs:
            super().record("finger_object_N", value, pair)
        if key == "depth_mm":
            self.depth = max(self.depth, value)
        super().record(key, value, pair)


def rollout(task, seed, horizon, adaptive, slow_push=False):
    from gymnasium.wrappers import TimeLimit

    with make("fetch", task, hardware_control=True) as env:
        if env.horizon != NATIVE or not isinstance(env.env, TimeLimit):
            raise RuntimeError("Unexpected Fetch horizon or wrapper")
        if horizon == EXTENDED:
            env.env = TimeLimit(env.env.env, max_episode_steps=horizon)
        elif horizon != NATIVE:
            raise ValueError(horizon)
        obs = env.reset(seed)
        initial = obs["achieved_goal"][2]
        dt = env.base.dt
        policy = Policy()
        command = policy.pick if task == TASKS[1] else policy.push
        audit = StepAudit(env.model, env.data)
        first = None
        lift = 0.0
        opening = 0.0
        stages = []
        depth = []
        digest = hashlib.sha256()
        start = perf_counter()
        with audit.observe():
            for k in range(horizon):
                if adaptive:
                    action = command(obs)
                    # Secondary diagnostic. Preserve the motor profile and
                    # reduce only the policy command in the push phase.
                    if slow_push and policy.stage == "push":
                        action[:3] *= min(
                            1.0, 0.12 / max(np.linalg.norm(action[:3]), 1e-9)
                        )
                    if not stages or stages[-1][1] != policy.stage:
                        stages.append((k + 1, policy.stage))
                else:
                    action = feedback(task, obs, k)
                audit.depth = 0.0
                obs, _, term, trunc, info = env.step(action)
                depth.append(round(audit.depth, 5))
                if k < NATIVE:
                    digest.update(env.data.qpos.tobytes())
                if first is None and info["success"]:
                    first = k + 1
                lift = max(lift, float(obs["achieved_goal"][2] - initial))
                opening = max(opening, float(sum(obs["observation"][9:11])))
                if term or trunc:
                    break
        wall = perf_counter() - start
        if k + 1 != horizon or not trunc or term:
            raise RuntimeError("Unexpected episode ending")
        return dict(
            task=task,
            seed=seed,
            adaptive=adaptive,
            slow_push=slow_push,
            steps=horizon,
            native_prefix=digest.hexdigest(),
            first=first,
            final=info["success"],
            distance_m=float(
                np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])
            ),
            max_lift_m=lift,
            max_slide_sum_m=opening,
            phase_start_step=stages,
            depth_mm_by_step=depth,
            sim_s=horizon * dt,
            first_s=None if first is None else first * dt,
            wall_s=wall,
            samples=audit.samples,
            peak_slide_speed_m_s=audit.peak_speed_m_s if env.model.nu else None,
            peak_drive_N=audit.peak_motor_N if env.model.nu else None,
            **{k: v["value"] for k, v in audit.peaks.items()},
        )


def pair(job):
    task, seed, adaptive, *options = job
    a, b = [rollout(task, seed, h, adaptive, *options) for h in (NATIVE, EXTENDED)]
    if (
        a["native_prefix"] != b["native_prefix"]
        or a["depth_mm_by_step"] != b["depth_mm_by_step"][:NATIVE]
    ):
        raise RuntimeError("TimeLimit changed the initial trajectory")
    return a, b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--first", type=int, default=0, help="First of 20 consecutive seeds")
    p.add_argument(
        "--slow-push",
        action="store_true",
        help="Run an additional low-speed push diagnostic on 40 seeds",
    )
    args = p.parse_args()
    jobs = [
        (task, seed, a)
        for task in TASKS
        for seed in range(args.first, args.first + 20)
        for a in (False, True)
    ]
    if args.slow_push:
        jobs = [
            (TASKS[0], seed, True, True) for seed in range(args.first, args.first + 40)
        ]
    with get_context("spawn").Pool(args.workers) as pool, args.out.open("w") as f:
        for rows in pool.imap(pair, jobs):
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
