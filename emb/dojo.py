"""Single-environment dual-X5 evaluation on native MuJoCo."""

import itertools
import json

import mujoco
import numpy as np

from emb.adult import ADULT, RANDOMIZED, SIZED, fabric, layout_bytes, weights

from . import buttons, dojo_judge, dojo_tasks, peer
from .assets import ADDED, TASKS, layout
from .base import Env
from .control import configure_x5, validate, x5_targets
from .materials import apply
from .x5 import COLORS, scene


def angle(q, r):
    return np.degrees(2 * np.arccos(np.clip(abs(np.dot(q, r)), 0, 1)))


def stacked(points, threshold, ordered=False, max_gap=np.inf):
    p = np.asarray(points)
    if not ordered:
        p = p[p[:, 2].argsort()]
    d = np.diff(p, axis=0)
    return bool(
        np.all(
            (np.linalg.norm(d[:, :2], axis=1) <= threshold)
            & (d[:, 2] >= 0.005)
            & (d[:, 2] <= max_gap)
        )
    )


class RoboDojo(Env):
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    neutral = np.array([0.0, 0, 0, 0, 0, 0, 1] * 2)
    hide_collision = False

    def __init__(
        self,
        task,
        *,
        control=None,
        hardware_control=False,
        benchmark=False,
        physics="baseline",
        parcel_radius=0.006,
        peer_fingers="box",
        appearance="hardware",
        cloth="flex",
    ):
        if peer_fingers not in ("box", "usd"):
            raise ValueError("peer_fingers must be 'box' or 'usd'")
        if peer_fingers == "usd" and task not in peer.TASKS:
            raise ValueError("this task has no support arm")
        if appearance not in ("hardware", "legacy"):
            raise ValueError("Unknown X5 appearance")
        if cloth not in (
            "flex",
            "legacy",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            raise ValueError(
                "Expected cloth=flex, cotton, sewn, sewn_contact, sewn_guard, sewn_recovery, sewn_strain, sewn_panel or legacy"
            )
        if cloth in (
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ) and (
            not task.startswith("fold_clothes")
            or physics != "reference"
            or control not in (None, "reference")
        ):
            raise ValueError(
                f"{cloth} requires a folding task and reference physics and control"
            )
        if benchmark and task not in dojo_judge.TASKS:
            raise ValueError(f"No benchmark judge for {task}")
        self.benchmark = benchmark
        self.hardware_control = hardware_control
        self.observer = None
        self.touch = None
        self.cloth = cloth
        self.appearance = appearance
        self.peer_fingers = peer_fingers
        if not 0 < parcel_radius <= 0.007:
            raise ValueError("outside parcel spacing")
        self.parcel_radius = parcel_radius
        self.physics = "published" if physics == "published" else validate(physics)
        default = "reference" if physics == "reference" else "baseline"
        self._source_control = validate(default if control is None else control)
        self.control = "hardware" if hardware_control else self._source_control
        self.changes = []
        self.task = task
        self.horizon = TASKS[task]
        self.episode = None

    def reset(self, episode=0):
        if self.cloth in ADULT and (
            self.task != "fold_clothes"
            or (episode != 0 and self.cloth not in RANDOMIZED)
        ):
            raise ValueError("Adult sizing uses the fixed folding layout 0 only")
        if episode != self.episode:
            path = layout(self.task, 0 if self.cloth in RANDOMIZED else episode)
            if not path.is_file():
                raise FileNotFoundError(f"Run ./run emb.assets --count {episode + 1}")
            description = json.loads(layout_bytes(self.task, episode, self.cloth))
            if self.task == "pour_balls_into_vase":
                from .dojo_assets import dimensions, folder

                v = description["Geometry"]["vase"][0]
                self.vase_extents = dimensions(folder("Geometry", v)) * v["scale"] / 2
            if self.task.startswith("hang_mugs"):
                self.rack = description["Geometry"]["cup_holder"][0]
            if self.task == "store_tools_in_toolbox":
                self.toolbox = description["Geometry"]["toolbox"][0]
            if self.task == "press_by_number":
                self.card_counts = [
                    o["category_idx"]
                    for o in sorted(
                        description["Geometry"]["number_card"], key=lambda o: o["label"]
                    )
                ]
            if self.task.startswith("make_toast"):
                self.slot_floor = {0: -0.051, 1: -0.02, 2: -0.058, 4: -0.033}[
                    description["Articulation"]["toaster"][0]["category_idx"]
                ]
            if self.task.startswith("fold_clothes"):
                from .cloth import pattern

                _, _, self.landmarks, self.axes = pattern(description, self.cloth)
            if self.task == "pick_from_conveyor_by_image":
                from PIL import Image

                from .belt import photo

                with Image.open(photo(description)) as ref:
                    self.reference_image = np.array(ref.convert("RGB"))
            xml, targets = scene(
                description,
                published=self.physics == "published",
                reference=self.physics == "reference",
                parcel_radius=self.parcel_radius,
                peer_fingers=self.peer_fingers,
                cloth=self.cloth,
            )
            if self.cloth in (
                "sewn_contact",
                "sewn_guard",
                "sewn_recovery",
                "sewn_strain",
                "sewn_panel",
                *SIZED,
            ):
                from .sewn import contact_model

                model = contact_model(
                    xml,
                    strain=self.cloth in ("sewn_strain", "sewn_panel", *SIZED),
                    panels=self.cloth in ("sewn_panel", *SIZED),
                    jersey=self.cloth in ("adult_ref", "adult_strain"),
                )
            else:
                model = mujoco.MjModel.from_xml_string(xml)
            # In benchmark mode the scene physics alone selects hard stops.
            limits = not self.benchmark or self.physics == "reference"
            if self._source_control == "reference":
                configure_x5(model, joint_limits=limits)
            elif self.benchmark and self.physics == "reference":
                from .control import X5_MAX, X5_MIN

                for side in ("left", "right"):
                    for i in range(6):
                        model.joint(f"{side}_joint{i + 1}").range[:] = [
                            X5_MIN[i],
                            X5_MAX[i],
                        ]
            if self.appearance == "hardware":
                from . import x5_appearance

                x5_appearance.apply(model)
            self.close_renderer()
            self.model = model
            self.data = mujoco.MjData(model)
            self.targets = targets
            if self.physics == "reference":
                self.changes = apply(model, self.data, targets)
            if self.cloth in (
                "cotton",
                "sewn",
                "sewn_contact",
                "sewn_guard",
                "sewn_recovery",
                "sewn_strain",
                "sewn_panel",
                *SIZED,
            ):
                from . import cotton

                base_pattern = pattern(description, self.cloth)
                cotton.configure(
                    model,
                    self.data,
                    base_pattern,
                    nodal_weights=weights(*base_pattern[:2], self.cloth)
                    if self.cloth in SIZED
                    else None,
                    layers=1
                    if self.cloth
                    in (
                        "sewn",
                        "sewn_contact",
                        "sewn_guard",
                        "sewn_recovery",
                        "sewn_strain",
                        "sewn_panel",
                        *SIZED,
                    )
                    else 2,
                )
                if self.cloth in SIZED:
                    from .x5_grasp import configure

                    configure(model, fabric(self.cloth).effort)
                self.touch = cotton.Touch(model)
            if self.hardware_control:
                from . import x5_control

                x5_control.configure(
                    model, peer=self.task in peer.TASKS, joint_limits=limits
                )
            self.episode = episode
        if self.cloth in (
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            from .sewn_guard import HemRecovery, JerseyRecovery, SnagGuard, SnagRecovery

            controller = {
                "sewn_guard": SnagGuard,
                "adult_release": HemRecovery,
                "adult_ref": JerseyRecovery,
                "adult_guard": JerseyRecovery,
            }.get(self.cloth, SnagRecovery)
            self.touch = controller(self.model)
            if self.cloth in ADULT:
                # The 2 N small-shirt abort would fall below the trigger for
                # >204 g. Bound active recovery at twice nominal adult weight,
                # capped at 4 N and at the selected per-slide effort.
                self.touch.OVERLOAD_N = min(
                    4.0, fabric(self.cloth).effort, 2 * self.touch.weight
                )
        mujoco.mj_resetData(self.model, self.data)
        if self.task.startswith("store_laptop"):
            self.data.joint("screen").qpos[0] = np.deg2rad(-110)
        if self.task == "fill_egg_holder":
            self.data.joint("lid").qpos[0] = -np.pi / 2
        self.data.qpos[:16] = self.data.ctrl[:16] = np.tile(
            [0.0] * 6 + [0.044, 0.044], 2
        )
        if self.task in peer.TASKS:
            peer.reset(self)
            if self.hardware_control:
                self.support_target = self.data.ctrl[16:25].copy()
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.score = 0
        if self.task == "solve_equation":
            self.equation = dojo_tasks.solutions(self.targets)
        self.lifted = False
        self.touched = set()
        self.previous = {n: self.data.body(n).xpos.copy() for n in self.targets}
        self.stage = 0
        if self.task.startswith(("pour_by", "pour_liquid")):
            from .pour import init

            init(self)
        self.strike_height = None
        self.last_force = 0.0
        self.violation = False
        if self.task in ("press_by_number", "swap_blocks"):
            buttons.init(self)
        self.initial = {
            n: self.pose(n) for n in (*self.targets, "left_link6", "right_link6")
        }
        if self.task in ADDED:
            self.instruction = dojo_tasks.instruction(self.task, self.targets)
        elif self.task == "stack_blocks_by_language":
            colors = [
                COLORS[self.targets[f"block_{i}"]["category_idx"]][0] for i in range(3)
            ]
            self.instruction = (
                "Stack bottom to top in this order: "
                + ", ".join(colors)
                + ". Return both arms home."
            )
        elif self.task.startswith("stack"):
            self.instruction = "Stack all three blocks, then return both arms home."
        elif self.task == "swap_T":
            self.instruction = "Exchange the two T blocks, matching the original orientations, then return both arms home."
        else:
            self.instruction = "Push the T onto the gray target without lifting it, then return both arms home."
        if self.benchmark:
            self._legacy_score = 0
            self._decision = {"success": False}
            self._judge = (
                dojo_judge.FoldGoal(self)
                if self.task in dojo_judge.FOLD
                else dojo_judge.StableGoal()
            )
        return self.observe()

    def pose(self, name):
        b = self.data.body(name)
        return np.r_[b.xpos, b.xquat]

    def observe(self):
        joints = self.data.qpos[:16].reshape(2, 8)
        return {
            "joint": np.column_stack(
                [joints[:, :6], joints[:, 6:].mean(1) / 0.044]
            ).ravel(),
            "qvel": self.data.qvel[:16].copy(),
            **(
                {"reference_image": self.reference_image.copy()}
                if hasattr(self, "reference_image")
                else {}
            ),
            "objects": {name: self.pose(name) for name in self.targets},
        }

    def home(self):
        for key in ("left_link6", "right_link6"):
            a, b = self.pose(key), self.initial[key]
            if np.max(np.abs(a[:3] - b[:3])) > 0.15 or angle(a[3:], b[3:]) > 20:
                return False
        return True

    def aligned(self, name, goal, distance, degrees):
        a = self.pose(name)
        return (
            np.linalg.norm(a[:2] - goal[:2]) <= distance
            and angle(a[3:], goal[3:]) <= degrees
        )

    def evaluate(self):
        if self.benchmark:
            return self._decision["success"]
        return self._legacy_evaluate()

    def _legacy_evaluate(self):
        if self.task in ADDED:
            success = dojo_tasks.terminal(self)
        elif self.task.startswith("stack"):
            ordered = self.task == "stack_blocks_by_language"
            pts = [self.pose(f"block_{i}")[:3] for i in range(3)]
            tol = 0.0175 if ordered else 0.015
            if self.task == "stack_blocks":
                tol = (0.015, 0.0175, 0.02)[int(self.targets["block_0"]["group"][-1])]
            if ordered:
                pair = (
                    stacked(pts[:2], tol, True, 0.04)
                    and pts[0][2] - self.initial["block_0"][2] <= 0.01
                )
            else:
                pair = any(stacked(p, tol) for p in itertools.combinations(pts, 2))
            full = stacked(pts, tol, ordered)
            opened = self.observe()["joint"][[6, 13]].min() > (0.92 if ordered else 0.8)
            if opened and pair:
                self.score = max(self.score, 20 if ordered else 15)
            success = full and self.home() and opened
        elif self.task == "swap_T":
            success = (
                all(
                    self.aligned(key, self.initial[other], 0.02, 3)
                    for key, other in (("t0", "t1"), ("t1", "t0"))
                )
                and self.home()
            )
        else:
            success = (
                not self.lifted
                and self.aligned("t", self.pose("target_t"), 0.007, 7)
                and self.home()
            )
        if success:
            self.score = 100
        return bool(success)

    def _advance_goal(self):
        if self.benchmark:
            self.score = self._legacy_score
            legacy = self._legacy_evaluate()
            self._legacy_score = self.score
            self._decision = self._judge.step(self, legacy)
            self.score = self._decision["score"]
        return self.evaluate()

    def step(self, action):
        if self.benchmark and self.steps >= self.horizon:
            raise RuntimeError("Reset at the benchmark horizon")
        if self.benchmark and self.task in dojo_judge.FOLD and self._judge.finished:
            raise RuntimeError("Reset after a terminal fold decision")
        if self.task == "organize_table":
            self.previous = {n: self.data.body(n).xpos.copy() for n in self.targets}
        command = self.action(action).reshape(2, 7)
        grip = np.clip(command[:, 6], 0, 1) * 0.044
        goal = np.column_stack([command[:, :6], grip, grip]).ravel()
        start = self.data.ctrl[:16].copy()
        for target in x5_targets(
            self.model,
            start,
            goal,
            self.control in ("hardware", "reference"),
        ):
            self.data.ctrl[:16] = (
                target
                if self.touch is None
                else self.touch.command(self.model, self.data, target)
            )
            if self.task in peer.TASKS:
                if self.hardware_control:
                    from .x5_control import support_drive

                    support_drive(self)
                else:
                    peer.drive(self)
            if self.task == "play_Xylophone":
                speed = -self.data.joint("mallet").qvel[2]
            if "conveyor" in self.task:
                from .belt import drive

                drive(self.data)
            # Preserve the 1 ms target stream for both garment integrators.
            substeps = round(0.001 / self.model.opt.timestep)
            if self.observer is None:
                mujoco.mj_step(self.model, self.data, nstep=substeps)
            else:
                for _ in range(substeps):
                    mujoco.mj_step(self.model, self.data)
                    self.observer()
            if self.task == "play_Xylophone":
                dojo_tasks.strike(self, speed)
            if self.task in ("press_by_number", "swap_blocks"):
                buttons.update(self)
            if self.task == "align_blocks":
                dojo_tasks.track(self)
            if (
                self.task.startswith("push_T")
                and self.data.joint("t").qpos[2] > self.initial["t"][2] + 0.01
            ):
                self.lifted = True
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        success = self._advance_goal()
        return (
            self.observe(),
            float(success),
            success or (self.benchmark and self._decision.get("veto", False)),
            self.steps >= self.horizon,
            {
                "success": success,
                "score": self.score,
                **(
                    {**self._decision, "legacy_score": self._legacy_score}
                    if self.benchmark
                    else {}
                ),
                "lifted": self.lifted,
                **(
                    {
                        "snag_hold": self.touch.latched,
                        "snag_events": len(self.touch.events),
                    }
                    if self.cloth
                    in (
                        "sewn_guard",
                        "sewn_recovery",
                        "sewn_strain",
                        "sewn_panel",
                        *SIZED,
                    )
                    else {}
                ),
                **(
                    {"support_failed": self.support_failed}
                    if self.task in peer.TASKS
                    else {}
                ),
            },
        )
