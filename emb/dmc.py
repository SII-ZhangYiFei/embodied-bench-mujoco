"""Native dm_control Suite and Jaco Manipulation tasks on MuJoCo."""

import copy
import math

import numpy as np

from .base import Env


def names():
    from dm_control import manipulation, suite

    return tuple(f"{d}-{t}" for d, t in suite.ALL_TASKS) + tuple(
        f"manipulation-{t}" for t in manipulation.ALL
    )


class Control(Env):
    # dm_control may call mj_step1 after solving. Only read forces at the
    # integration boundary, while the contact indices still match the solve.
    stale_contact_forces = True
    hide_collision = False
    control = physics = "baseline"
    cameras = ("agentview",)

    def __init__(self, task, *, hardware_control=False):
        self.hardware_control = hardware_control
        if task not in names():
            raise ValueError(f"Unknown dm_control task {task}")
        self.instruction = self.task = task
        self.domain, self.name = task.split("-", 1)
        if self.hardware_control and self.domain != "manipulation":
            raise ValueError(
                "Only Jaco manipulation has a hardware profile in dm_control"
            )
        self.changes = []
        self.env = None
        self.steps = 0

    def reset(self, episode=0):
        from dm_control import manipulation, suite

        if type(episode) is not int or not 0 <= episode < 2**32:
            raise ValueError("episode must be an unsigned 32-bit seed")
        self.close()
        # Rebuild for each seed. Composer can recompile the MJCF on reset
        # and replace both the model and data, including cameras.
        composer = self.domain == "manipulation"
        self.env = (
            manipulation.load(self.name, seed=episode)
            if composer
            else suite.load(self.domain, self.name, task_kwargs={"random": episode})
        )
        start = self.env.reset()
        self.model = self.env.physics.model.ptr
        self.data = self.env.physics.data.ptr
        self.views = tuple(self.model.cam(i).name for i in range(self.model.ncam))
        self.action_spec = self.env.action_spec()
        self.neutral = np.zeros(self.action_spec.shape, dtype=self.action_spec.dtype)
        self.control_timestep = self.env.control_timestep()
        limit = (
            self.env._time_limit / self.control_timestep
            if composer
            else self.env._step_limit
        )
        self.horizon = math.ceil(limit) if math.isfinite(limit) else None
        self.steps = 0
        self.episode = episode
        self._last = False
        if self.hardware_control:
            from .native_control import jaco_reset

            self.control = "hardware"
            self.changes = [jaco_reset(self)]
        return copy.deepcopy(start.observation)

    def step(self, action):
        if self.env is None or self._last:
            raise RuntimeError("Call reset before stepping a new episode")
        command = self.action(action).astype(self.action_spec.dtype)
        self.action_spec.validate(command)
        if self.hardware_control:
            from .native_control import jaco_action

            command = jaco_action(self, command)
        ts = self.env.step(command)
        self.steps += 1
        self._last = ts.last()
        # Retain dm_env's native discount. LAST with nonzero discount
        # is a time limit, and the next implicit reset must not eat an action.
        discount = float(ts.discount)
        info = {"discount": discount, "step_type": ts.step_type.name, "success": None}
        return (
            copy.deepcopy(ts.observation),
            float(ts.reward),
            bool(self._last and discount == 0),
            bool(self._last and discount != 0),
            info,
        )

    def camera(self, name):
        if name == "agentview":
            return self.views[0]
        if name in self.views:
            return name
        raise ValueError(f"Unknown dm_control camera {name}")

    def render(self, camera="agentview", size=256, **kwargs):
        return super().render(self.camera(camera), size, **kwargs)

    def close(self):
        super().close()
        if self.env is not None:
            if self.domain != "manipulation":
                self.env.physics.free()
            self.env.close()
            self.env = None


def make(task, *, hardware_control=False):
    return Control(task, hardware_control=hardware_control)
