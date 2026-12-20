"""Direct Gymnasium-Robotics environments on the modern MuJoCo bindings."""

import copy
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .base import Env

FAMILIES = {
    "fetch": "Fetch",
    "shadow": "Hand",
    "adroit": "AdroitHand",
    "franka": "FrankaKitchen",
}
_LOCK = threading.RLock()


def names(suite="gym"):
    import gymnasium as gym
    import gymnasium_robotics as robotics

    gym.register_envs(robotics)
    prefix = tuple(FAMILIES.values()) if suite == "gym" else FAMILIES[suite]
    return tuple(
        sorted(
            name
            for name, spec in gym.registry.items()
            if name.startswith(prefix)
            and str(spec.entry_point).startswith("gymnasium_robotics.envs.")
            and "MujocoPy" not in str(spec.entry_point)
            and not name.endswith("-v0")
            and not (name.startswith("Fetch") and name.endswith("-v1"))
        )
    )


@contextmanager
def _joint_constants():
    # The upstream membership test compares enum members to NumPy integers.
    # Localize numeric joint constants to the helper module during native calls.
    from gymnasium_robotics.utils import mujoco_utils

    with _LOCK:
        old = mujoco_utils.mujoco
        view = SimpleNamespace(**vars(old))
        for key in ("mjtJoint", "mjtEq"):
            enum = getattr(mj, key)
            setattr(
                view,
                key,
                SimpleNamespace(
                    **{name: int(value) for name, value in enum.__members__.items()}
                ),
            )
        mujoco_utils.mujoco = view
        try:
            yield
        finally:
            mujoco_utils.mujoco = old


def _json(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _json(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [_json(x) for x in v]
    return v


class Robotics(Env):
    hide_collision = False
    physics = control = "baseline"

    def __init__(self, task, *, hardware_control=False):
        self.hardware_control = hardware_control
        import gymnasium as gym

        if task not in names():
            raise ValueError(f"Unsupported native task {task}")
        self.task = self.instruction = task
        self.changes = []
        with _joint_constants():
            self.env = gym.make(task, render_mode=None)
        self.base = self.env.unwrapped
        self.model, self.data = self.base.model, self.base.data
        self.neutral = np.zeros(
            self.env.action_space.shape, dtype=self.env.action_space.dtype
        )
        self.horizon = self.env.spec.max_episode_steps
        self.cameras = ("agentview",)
        self.views = tuple(
            self.model.cam(i).name
            for i in range(self.model.ncam)
            if self.model.cam(i).name
        )
        self.steps = 0

    def reset(self, episode=0):
        with _joint_constants():
            obs, info = self.env.reset(seed=episode)
        self.steps = 0
        self.episode = episode
        self.reset_info = _json(info)
        if self.hardware_control:
            from .native_control import gym_reset

            self.control = "hardware"
            self.changes = [gym_reset(self)]
        return copy.deepcopy(obs)

    def step(self, action):
        action = self.action(action).astype(self.neutral.dtype)
        if not self.env.action_space.contains(action):
            raise ValueError("Action outside the upstream action space")
        if self.hardware_control:
            from .native_control import gym_action

            action = gym_action(self, action)
        with _joint_constants():
            obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        info = _json(info)
        if self.task.startswith("FrankaKitchen"):
            ok = not info["tasks_to_complete"]
        elif "is_success" in info:
            ok = info["is_success"]
        else:
            ok = info["success"]
        info["success"] = bool(ok)
        return (
            copy.deepcopy(obs),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def camera(self, name):
        if name in self.views:
            return name
        if name != "agentview":
            raise ValueError(f"Unknown camera {name}")
        model = self.model
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, cam)
        target = getattr(self.base, "robot_env", self.base)
        for k, v in (target.mujoco_renderer.default_cam_config or {}).items():
            if isinstance(v, np.ndarray):
                getattr(cam, k)[:] = v
            else:
                setattr(cam, k, v)
        return cam

    @contextmanager
    def visual_state(self):
        # Upstream goal markers may modify site positions or target free joints.
        # Only render the modified scratch data. Keep the solver warm start intact.
        callback = getattr(self.base, "_render_callback", None)
        if callback is None:
            yield
            return
        original = self.data
        sites = self.model.site_pos.copy()
        site_colors = self.model.site_rgba.copy()
        geom_colors = self.model.geom_rgba.copy()
        self.data = self.base.data = copy.copy(original)
        try:
            with _joint_constants():
                callback()
            yield
        finally:
            self.model.site_pos[:] = sites
            self.model.site_rgba[:] = site_colors
            self.model.geom_rgba[:] = geom_colors
            self.data = self.base.data = original

    def render(self, camera="agentview", size=256, **kwargs):
        with self.visual_state():
            return super().render(self.camera(camera), size, **kwargs)

    def close(self):
        super().close()
        self.env.close()


def make(task, *, hardware_control=False):
    return Robotics(task, hardware_control=hardware_control)
