"""Farama Meta-World v3 goal-observable tasks with their native Sawyer controls."""

import sys
from functools import cache
from pathlib import Path

import numpy as np

from .base import Env
from .metaworld_setup import RUNTIME


@cache
def _registry():
    if not (RUNTIME / "metaworld/__init__.py").is_file():
        raise RuntimeError("Install Meta-World with ./run emb.metaworld_setup")
    if str(RUNTIME) not in sys.path:
        sys.path.insert(0, str(RUNTIME))
    import metaworld

    if not Path(metaworld.__file__).resolve().is_relative_to(RUNTIME):
        raise RuntimeError("Use a fresh process without an existing metaworld import")
    from metaworld.policies import ENV_POLICY_MAP

    classes = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
    if len(classes) != 50 or set(classes) != {
        f"{task}-goal-observable" for task in ENV_POLICY_MAP
    }:
        raise RuntimeError("Incomplete Meta-World v3 environments or policies")
    return {
        task: (classes[f"{task}-goal-observable"], policy)
        for task, policy in ENV_POLICY_MAP.items()
    }


def names():
    return tuple(sorted(_registry()))


class MetaWorld(Env):
    physics = "baseline"
    control = "baseline"
    hide_collision = False
    cameras = ("corner2", "topview", "gripperPOV")

    def __init__(
        self,
        task,
        *,
        max_speed=None,
        repair=False,
        force_control=False,
        hardware_control=False,
    ):
        if max_speed is not None and (not np.isfinite(max_speed) or max_speed <= 0):
            raise ValueError("Expected a positive finite target speed in m/s")
        if hardware_control and (force_control or repair or max_speed is not None):
            raise ValueError(
                "Use hardware_control separately from prior Meta-World profiles"
            )
        self.hardware_control = hardware_control
        self.max_speed = max_speed
        self.repair = repair
        self.force_control = force_control
        if max_speed is not None:
            self.control = "speed_limited"
        self.task = task
        self._factory, self._policy = _registry()[task]
        self.env = None
        self.changes = []
        self.steps = 0
        self.neutral = np.array([0.0, 0.0, 0.0, -1.0])

    def reset(self, episode=0):
        # The upstream goal-observable constructor freezes its sampled goal.
        # reset(seed=...) alone would silently re-use the previous episode.
        self.close()
        self.env = self._factory(seed=episode)
        obs, _ = self.env.reset()
        self._speed = self.max_speed
        self.changes = []
        self.physics = "baseline"
        self.control = "baseline" if self.max_speed is None else "speed_limited"
        if self.repair or self.force_control:
            from .metaworld_limits import workpiece_limits
            from .metaworld_repair import configure

            obs, adjustments = configure(self.task, self.env, obs)
            adjustments.update(workpiece_limits(self.task, self.env.model))
            if self.force_control:
                from .metaworld_force import configure_force

                configure_force(self.task, self.env.model, adjustments)
            if self.max_speed is None:
                self._speed = adjustments["speed_m_s"]
            adjustments["speed_m_s"] = self._speed
            self.changes = [adjustments]
            self.physics = self.control = (
                "force_control" if self.force_control else "contact_repair"
            )
        if self.hardware_control:
            from .native_control import sawyer

            self.changes = [sawyer(self.env.model)]
            self.control = "hardware"
            self._speed = self.changes[0]["speed_m_s"]
        self.policy = self._policy()
        self.model = self.env.model
        self.data = self.env.data
        self.horizon = self.env.max_path_length
        self.steps = 0
        return obs

    def scripted_action(self, obs):
        return self.policy.get_action(obs)

    def step(self, action):
        if self.env is None:
            raise RuntimeError("Call reset before step")
        # Keep the dtype from the expert. Upstream multiplies XYZ deltas
        # in that dtype, so promoting float32 would change the trajectory.
        values = np.asarray(action)
        if (
            values.shape != self.neutral.shape
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
        ):
            raise ValueError("expected a finite four-element Sawyer action")
        values = values.copy()
        if self.changes and "hand_unload_N" in self.changes[0]:
            from .metaworld_force import unload_hand

            values = values.astype(np.result_type(values.dtype, np.float32))
            unload_hand(self.model, self.data, values, self.changes[0]["hand_unload_N"])
        if self.changes and self.changes[0]["target_lead_m"] is not None:
            from .metaworld_repair import limit_lead

            values = values.astype(np.result_type(values.dtype, np.float32))
            lead = self.changes[0]["target_lead_m"]
            if self.force_control:
                from .metaworld_force import palm_lead

                lead = palm_lead(self.model, self.data, self.changes[0])
            limit_lead(self.env, values, lead)
        if self._speed is not None:
            # Bound the norm of the next mocap target displacement. Preserve
            # the native Cartesian response below the cap and gripper effort.
            xyz = np.clip(values[:3], -1.0, 1.0)
            distance = np.linalg.norm(xyz) * self.env.action_scale
            limit = self._speed * self.model.opt.timestep * self.env.frame_skip
            if distance > limit:
                values = values.astype(np.result_type(values.dtype, np.float32))
                values[:3] = xyz * (limit / distance)
        obs, reward, terminated, truncated, info = self.env.step(values)
        self.steps += 1
        return (
            obs,
            float(reward),
            terminated,
            truncated,
            dict(info, success=bool(info["success"])),
        )

    def close(self):
        self.close_renderer()
        if self.env is not None:
            self.env.close()
            self.env = None


def make(
    task, *, max_speed=None, repair=False, force_control=False, hardware_control=False
):
    return MetaWorld(
        task,
        max_speed=max_speed,
        repair=repair,
        force_control=force_control,
        hardware_control=hardware_control,
    )
