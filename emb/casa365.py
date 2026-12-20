"""RoboCasa v1.0 kitchen tasks on MuJoCo 4.2 with CPU offscreen rendering."""

import argparse
import contextlib
import json
import random
import sys
from functools import cache
from pathlib import Path

import mujoco as mj
import numpy as np

from . import casa365_repair, compliance
from .casa import Casa
from .casa365_setup import RUNTIME
from .control import configure_panda, limit_osc, validate

HELPERS = {
    "Kitchen",
    "ManipulateDrawer",
    "ManipulateLowerDoor",
    "OpenDropDownDoor",
    "CloseDropDownDoor",
    "PickPlaceCoffee",
    "MicrowavePressButton",
    "ManipulateSinkFaucet",
    "ManipulateStoveKnob",
}
# YCB Table 5.1. (nominal mass in grams, maximum dimension in m).
YCB = {
    "bowl": (147, 0.159),
    "mug": (118, 0.082),
    "plate": (279, 0.258),
    "fork": (34, 0.198),
    "spoon": (30, 0.195),
    "knife": (31, 0.215),
    "spatula": (51.5, 0.35),
}


@cache
def kitchens():
    if not RUNTIME.is_dir():
        raise RuntimeError("Run ./run emb.casa365_setup first")
    if "robosuite" in sys.modules and str(RUNTIME) not in sys.path:
        raise RuntimeError("Start a fresh Python process to switch benchmark families")
    sys.path.insert(0, str(RUNTIME))
    with contextlib.redirect_stdout(sys.stderr):
        from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS

    names = tuple(sorted(set(REGISTERED_KITCHEN_ENVS) - HELPERS))
    if len(names) != 365:
        raise RuntimeError(f"Expected 365 concrete kitchens, got {len(names)}")
    return names


def reference(m, d, cfgs):
    """Use shape-checked YCB masses on loose utensils and tableware."""
    by_name = {c["name"] + "_main": str(c.get("info", {}).get("cat", "")) for c in cfgs}
    active = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
    changes = []
    for g in np.flatnonzero(active):
        name = m.body(m.geom_bodyid[g]).name
        if name.startswith("gripper") and "finger" in name:
            m.geom_friction[g, 0] = 0.5
    for b in m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]:
        name = m.body(b).name
        if name not in by_name:
            continue
        cat = by_name[name]
        bodies = m.body_rootid == b
        gs = bodies[m.geom_bodyid] & active
        m.geom_friction[gs, 0] = 0.30
        mass = float(m.body_mass[bodies].sum())
        target = mass
        reason = "retained"
        if cat in YCB and np.any(gs) and bodies.sum() == 1:
            grams, max_dimension = YCB[cat]
            bounds = m.geom_aabb[gs]
            rotations = np.empty((len(bounds), 9))
            for r, q in zip(rotations, m.geom_quat[gs], strict=True):
                mj.mju_quat2Mat(r, q)
            rot = rotations.reshape(-1, 3, 3)
            centers = m.geom_pos[gs] + np.einsum("ijk,ik->ij", rot, bounds[:, :3])
            extents = np.einsum("ijk,ik->ij", abs(rot), bounds[:, 3:])
            length = max((centers + extents).max(0) - (centers - extents).min(0))
            if 0.65 <= length / max_dimension <= 1.35:
                target = grams * 0.001
                reason = "YCB category prior"
                m.body_mass[bodies] *= target / mass
                m.body_inertia[bodies] *= target / mass
        changes.append(
            {
                "body": name,
                "category": cat,
                "baseline_g": 1000 * mass,
                "reference_g": 1000 * target,
                "basis": reason,
            }
        )
    # mj_setConst writes to its mjData. Protect the upstream fixture initialization.
    mj.mj_setConst(m, mj.MjData(m))
    return changes


class Casa365(Casa):
    def __init__(
        self,
        task,
        *,
        control=None,
        hardware_control=False,
        physics="baseline",
        seed=0,
        split="all",
        compliant=False,
        repair=False,
    ):
        if task not in kitchens():
            raise KeyError(task)
        self.physics = validate(physics)
        self.hardware_control = hardware_control
        source_control = validate(physics if control is None else control)
        self.control = "hardware" if hardware_control else source_control
        self.task = task
        self.seed = seed
        self.split = split
        self.env = None
        self.changes = []
        self.compliant = compliant
        self.repair = repair
        self.repairs = []
        self.compliance = []

    def reset(self, episode=0):
        import robosuite
        from robocasa.utils.dataset_registry import (
            ATOMIC_TASK_DATASETS,
            COMPOSITE_TASK_DATASETS,
        )
        from robosuite.controllers import load_composite_controller_config

        self.close()
        self.steps = 0
        seed = self.seed + episode
        random.seed(seed)
        np.random.seed(seed)
        split = {
            "target": {
                "layout_and_style_ids": list(
                    zip(range(1, 11), range(1, 11), strict=True)
                ),
                "obj_instance_split": "target",
            },
            "pretrain": {
                "layout_ids": -2,
                "style_ids": -2,
                "obj_instance_split": "pretrain",
            },
            "all": {"layout_ids": -3, "style_ids": -3},
        }[self.split]
        registry = ATOMIC_TASK_DATASETS | COMPOSITE_TASK_DATASETS
        self.horizon = registry.get(self.task, {}).get("horizon", 1000)
        self.env = e = robosuite.make(
            self.task,
            robots="PandaOmron",
            controller_configs=load_composite_controller_config(
                controller=None, robot="PandaOmron"
            ),
            seed=seed,
            horizon=self.horizon,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            ignore_done=True,
            randomize_cameras=False,
            translucent_robot=False,
            **split,
        )
        self.repairs = []
        if self.repair:
            casa365_repair.install(e, self.repairs)
        reset = e._reset_internal

        def configure_before_settling():
            m, d = e.sim.model._model, e.sim.data._data
            if self.physics == "reference":
                self.changes = reference(m, d, e.object_cfgs)
            if self.control == "reference":
                configure_panda(m)
            if self.compliant:
                self.compliance = compliance.configure(m, e.object_cfgs)
            if self.repair:
                casa365_repair.before_settle(e, self.repairs)
            reset()

        e._reset_internal = configure_before_settling
        try:
            obs = e.reset()
        finally:
            e._reset_internal = reset
        self.model = e.sim.model._model
        self.data = e.sim.data._data
        if self.hardware_control:
            from .panda_control import install

            install(self.model, self.data, self.env.robots[0])
        elif self.control == "reference":
            limit_osc(e.robots[0].part_controllers["right"], self.model.opt.timestep)
        self.meta = e.get_ep_meta()
        self.instruction = self.meta["lang"]
        self.neutral = np.zeros(e.action_dim)
        self.neutral[6] = -1
        return obs

    def step(self, action):
        # Kitchen.reward already invokes _check_success, including stateful predicates.
        obs, reward, _, info = self.env.step(self.action(action))
        self.steps += 1
        done = bool(reward)
        return (
            obs,
            float(reward),
            done,
            self.steps >= self.horizon,
            dict(info, success=done),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--split", choices=["all", "target", "pretrain"], default="all")
    p.add_argument("--physics", choices=["baseline", "reference"], default="baseline")
    p.add_argument("--control", choices=["baseline", "reference"])
    p.add_argument("--size", type=int, default=256)
    p.add_argument(
        "--compliant",
        action="store_true",
        help="Enable soft contact for sampled sponges",
    )
    p.add_argument("--repair", action="store_true")
    p.add_argument("--actions", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/robocasa365"))
    a = p.parse_args()
    if a.task == "list":
        print("\n".join(kitchens()))
        return
    from PIL import Image

    with Casa365(
        a.task,
        split=a.split,
        physics=a.physics,
        control=a.control,
        compliant=a.compliant,
        repair=a.repair,
    ) as e:
        e.reset(a.episode)
        actions = (
            np.load(a.actions, allow_pickle=False)
            if a.actions
            else np.tile(e.neutral, (a.steps, 1))
        )
        if (
            actions.ndim != 2
            or not len(actions)
            or actions.shape[1:] != e.neutral.shape
        ):
            raise ValueError("expected non-empty [T,12] actions")
        for act in actions:
            _, _, success, timeout, _ = e.step(act)
            if success or timeout:
                break
        out = a.out / a.task / a.physics
        if a.compliant:
            out = out.with_name(out.name + "-compliant")
        if a.repair:
            out = out.with_name(out.name + "-repaired")
        out.mkdir(parents=True, exist_ok=True)
        if a.size:
            for cam in e.cameras:
                Image.fromarray(e.render(cam, a.size)).save(out / f"{cam}.png")
        result = {
            "task": e.task,
            "steps": e.steps,
            "instruction": e.instruction,
            "success": success,
            "physics": e.physics,
            "control": e.control,
            "episode": a.episode,
            "split": e.split,
            "changes": e.changes,
            "compliance": e.compliance,
            "repair": e.repair,
            "repairs": e.repairs,
        }
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
