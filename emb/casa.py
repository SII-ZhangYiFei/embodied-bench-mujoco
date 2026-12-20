"""RoboCasa 0.2 kitchen tasks on MuJoCo 4.2 via staged robosuite 1.5."""

import random
import sys

import numpy as np

from . import CACHE, compliance
from .base import Env
from .control import configure_panda, limit_osc, validate
from .materials import apply


def kitchens():
    runtime = CACHE / "runtime-casa"
    if str(runtime) not in sys.path:
        if "robosuite" in sys.modules:
            raise RuntimeError("Use a fresh process to switch families")
        if not runtime.exists():
            raise RuntimeError("Run emb.prepare_casa first")
        sys.path.insert(0, str(runtime))
    from robocasa.environments.kitchen.kitchen import Kitchen, KitchenDemo
    from robosuite.environments.base import REGISTERED_ENVS

    return sorted(
        k
        for k, v in REGISTERED_ENVS.items()
        if issubclass(v, Kitchen) and not v.__subclasses__() and v != KitchenDemo
    )


class Casa(Env):
    hide_collision = True
    cameras = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")

    def __init__(
        self,
        task,
        *,
        control=None,
        hardware_control=False,
        physics="baseline",
        seed=0,
        compliant=False,
    ):
        if task not in kitchens():
            raise KeyError(task)
        self.physics = validate(physics)
        self.hardware_control = hardware_control
        source_control = validate(physics if control is None else control)
        self.control = "hardware" if hardware_control else source_control
        self.seed = seed
        self.task = task
        self.env = None
        self.changes = []
        self.compliant = compliant
        self.compliance = []

    def reset(self, episode=0):
        import robosuite
        from robosuite.controllers import load_composite_controller_config

        self.close()
        self.steps = 0
        seed = self.seed + episode
        random.seed(seed)
        np.random.seed(seed)
        cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
        self.env = robosuite.make(
            self.task,
            robots="PandaOmron",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            seed=seed,
            hard_reset=False,
            ignore_done=True,
            randomize_cameras=False,
            translucent_robot=False,
        )
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        if self.physics == "reference":
            self.changes = apply(self.model, self.data)
        if self.control == "reference":
            configure_panda(self.model)
        if self.compliant:
            self.compliance = compliance.configure(self.model, self.env.object_cfgs)
        obs = self.env.reset()
        if self.hardware_control:
            from .panda_control import install

            install(self.model, self.data, self.env.robots[0])
        elif self.control == "reference":
            limit_osc(
                self.env.robots[0].part_controllers["right"], self.model.opt.timestep
            )
        self.instruction = self.env.get_ep_meta()["lang"]
        self.horizon = self.env.horizon
        self.neutral = np.zeros(self.env.action_dim)
        self.neutral[6] = -1
        return obs

    def step(self, action):
        obs, reward, _, info = self.env.step(self.action(action))
        self.steps += 1
        done = bool(self.env._check_success())
        return (
            obs,
            float(reward),
            done,
            self.steps >= self.horizon,
            dict(info, success=done),
        )

    def close(self):
        super().close()
        if self.env is not None:
            self.env.close()
            self.env = None


def compile_kitchen(xml):
    """Retry zero-volume visual meshes as shells. Never change collision assets."""
    import re
    import warnings
    import xml.etree.ElementTree as ET

    import mujoco

    tree = ET.fromstring(xml)
    used = {el.get("mesh") for el in tree.iter() if el.get("mesh")}
    for asset in tree.findall("asset"):
        for node in asset.findall("mesh"):
            if node.get("name") and node.get("name") not in used:
                asset.remove(node)
    xml = ET.tostring(tree, encoding="unicode")
    for _ in range(32):
        try:
            return mujoco.MjModel.from_xml_string(xml)
        except ValueError as exc:
            match = re.search(r"mesh volume is too small: (\S+)", str(exc))
            if not match:
                raise
            name = match.group(1)
            if tree is None:
                tree = ET.fromstring(xml)
            node = tree.find(f'./asset/mesh[@name="{name}"]')
            uses = tree.findall(f'.//geom[@mesh="{name}"]')
            if (
                not uses
                or node is None
                or node.get("inertia") == "shell"
                or not all(
                    g.get("group") == "1"
                    and g.get("contype") == "0"
                    and g.get("conaffinity") == "0"
                    for g in uses
                )
            ):
                raise
            node.set("inertia", "shell")
            warnings.warn("Using shell inertia on visual mesh " + name)
            xml = ET.tostring(tree, encoding="unicode")
    raise ValueError("too many invalid meshes")
