"""Headless access to the 19 upstream robosuite 1.4.1 registrations."""

import random
from pathlib import Path

import mujoco as mj
import numpy as np

from . import CACHE
from .base import Env

_INSTRUCTIONS = {
    "Lift": "Lift the cube.",
    "Stack": "Stack the red cube on the green cube.",
    "NutAssembly": "Fit both nuts onto their matching pegs.",
    "NutAssemblySingle": "Fit the visible nut onto its matching peg.",
    "NutAssemblySquare": "Fit the square nut onto its peg.",
    "NutAssemblyRound": "Fit the round nut onto its peg.",
    "PickPlace": "Sort the objects into their corresponding bins.",
    "PickPlaceSingle": "Place the visible object in its corresponding bin.",
    "PickPlaceMilk": "Place the milk in its corresponding bin.",
    "PickPlaceBread": "Place the bread in its corresponding bin.",
    "PickPlaceCereal": "Place the cereal in its corresponding bin.",
    "PickPlaceCan": "Place the can in its corresponding bin.",
    "Door": "Open the door.",
    "Wipe": "Wipe the markers off the table.",
    "ToolHang": "Assemble the stand and hang the tool on it.",
    "TwoArmLift": "Lift the pot by its handles.",
    "TwoArmPegInHole": "Insert the peg into the hole.",
    "TwoArmHandover": "Pass the hammer to the other arm.",
    "TwoArmTransport": "Transfer the hammer to the target bin and clear the trash.",
}


def names():
    return tuple(_INSTRUCTIONS)


def make(task, *, seed=0, repair_clearance=False, hardware_control=False):
    return SuiteTask(task, seed, repair_clearance, hardware_control=hardware_control)


class SuiteTask(Env):
    hide_collision = True
    physics = "baseline"
    control = "baseline"

    def __init__(self, task, seed, repair_clearance, *, hardware_control=False):
        self.hardware_control = hardware_control
        if hardware_control:
            self.control = "hardware"
        self.repair_clearance = repair_clearance
        self.clearance = {}
        if task not in _INSTRUCTIONS:
            raise ValueError(f"Unknown robosuite task {task!r}")
        from .variants import activate

        activate("libero")
        import robosuite as suite

        if suite.__version__ != "1.4.1" or not Path(
            suite.__file__
        ).resolve().is_relative_to((CACHE / "runtime" / "robosuite").resolve()):
            raise RuntimeError(
                "Use a fresh Python process with the prepared robosuite runtime"
            )
        self._suite = suite
        self.task = task
        self.seed = seed
        self.instruction = _INSTRUCTIONS[task]
        self.env = None
        self.changes = []
        self.steps = 0

    def reset(self, episode=0):
        if episode < 0:
            raise IndexError(episode)
        self.close()
        # Fresh arena and controller history. 1.4.1 uses both global generators.
        previous = random.getstate(), np.random.get_state()
        try:
            random.seed(self.seed + episode)
            np.random.seed(self.seed + episode)
            self.env = self._suite.make(
                self.task,
                robots=["Panda", "Panda"]
                if self.task.startswith("TwoArm")
                else "Panda",
                use_camera_obs=False,
                has_renderer=False,
                has_offscreen_renderer=False,
            )
            observation = self.env.reset()
        finally:
            random.setstate(previous[0])
            np.random.set_state(previous[1])
        self.episode = episode
        self.steps = 0
        self.horizon = self.env.horizon
        self.control_freq = self.env.control_freq
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        if self.hardware_control:
            from .panda_control import install

            for robot in self.env.robots:
                install(self.model, self.data, robot)
        self.cameras = tuple(self.env.sim.model.camera_names)
        self.neutral = np.zeros(self.env.action_dim)
        self.clearance = {}
        if self.repair_clearance and self.task.startswith(("NutAssembly", "PickPlace")):
            self.clearance = self._clearance()
            if self.clearance:
                self.env.sim.forward()
                observation = self.env._get_observations(force_update=True)
        return observation

    def _clearance(self):
        """Separate parked distractors and reduce the active nuts' initial drop."""
        m, d = self.model, self.data
        parked = 0
        changes = {}
        for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
            body = m.jnt_bodyid[j]
            name = m.body(body).name
            i = m.jnt_qposadr[j]
            xyz = d.qpos[i : i + 3]
            offset = np.zeros(3)
            if np.array_equal(xyz, [10, 10, 10]):
                # Upstream clear_objects parks all inactive objects at one point.
                offset[0] = parked * 0.3
                parked += 1
            elif self.task.startswith("NutAssembly") and name in (
                "SquareNut_main",
                "RoundNut_main",
            ):
                ids = np.flatnonzero(
                    (m.geom_bodyid == body)
                    & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
                )
                table = m.geom("table_collision").id
                if (
                    not len(ids)
                    or not (m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX).all()
                    or abs(d.geom_xmat[table, 8]) < 0.999999
                ):
                    raise ValueError(
                        "Unexpected robosuite nut or table collision model"
                    )
                lowest = (
                    d.geom_xpos[ids, 2]
                    - (np.abs(d.geom_xmat[ids, 6:]) * m.geom_size[ids]).sum(axis=1)
                ).min()
                offset[2] = (
                    d.geom_xpos[table, 2] + m.geom_size[table, 2] + 0.001 - lowest
                )
            if offset.any():
                xyz += offset
                changes[name] = np.round(offset * 1000, 6).tolist()
        return changes

    def step(self, action):
        obs, reward, done, info = self.env.step(self.action(action))
        self.steps += 1
        success = bool(self.env._check_success())
        timeout = bool(done and self.steps >= self.horizon)
        return (
            obs,
            float(reward),
            bool(done and not timeout),
            timeout,
            dict(info, success=success),
        )

    def close(self):
        super().close()
        if self.env is not None:
            self.env.close()
            self.env = None
