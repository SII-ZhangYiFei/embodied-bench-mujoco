import codecs
import pickle
import random
import re
import zipfile

import numpy as np

from . import compliance, libero_rng
from .base import Env
from .control import configure_panda, limit_osc, validate
from .materials import apply
from .variants import activate, catalogue


class ArrayReader(pickle.Unpickler):
    """Only the NumPy globals used by the pinned, git-tracked init files."""

    def find_class(self, module, name):
        allowed = {
            (
                "numpy._core.multiarray",
                "_reconstruct",
            ): np._core.multiarray._reconstruct,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"unsupported {module}.{name}")
        return allowed[module, name]


def load_states(path):
    with zipfile.ZipFile(path) as z:
        [key] = [k for k in z.namelist() if k.endswith("/data.pkl")]
        with z.open(key) as f:
            arr = ArrayReader(f).load()
    if isinstance(arr, np.ndarray) and arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if (
        not isinstance(arr, np.ndarray)
        or arr.ndim != 2
        or arr.dtype.kind != "f"
        or not np.isfinite(arr).all()
    ):
        raise ValueError(path)
    return arr


def suites():
    activate("libero")
    from libero.libero.benchmark import task_maps

    return task_maps


class Libero(Env):
    hide_collision = True
    cameras = ("agentview", "robot0_eye_in_hand")
    neutral = np.array([0.0, 0, 0, 0, 0, 0, -1])
    horizon = 1000

    @libero_rng.isolate_constructor
    def __init__(
        self,
        suite,
        index,
        seed=0,
        *,
        control=None,
        physics="baseline",
        appearance="hardware",
        compliant=False,
        repair_clearance=False,
        freeze_fixtures=False,
        strict_clearance=False,
        guard_runtime_move=False,
        contact_guard=False,
        light_grasp=False,
        hardware_control=False,
        benchmark=False,
        support_v2=False,
        reset_v3=False,
    ):
        self.reset_v3 = reset_v3
        support_v2 = support_v2 or reset_v3
        if support_v2 and not benchmark:
            raise ValueError("support_v2 requires benchmark=True")
        if support_v2 and (contact_guard or light_grasp):
            raise ValueError("support_v2 cannot stack contact controllers")
        self.support_v2 = support_v2
        strict_clearance = strict_clearance or support_v2
        self.benchmark = benchmark
        contact_guard = contact_guard or light_grasp
        if appearance not in ("hardware", "legacy"):
            raise ValueError("Unknown Panda appearance")
        self.appearance = appearance
        self.repair_support = False
        self.strict_clearance = strict_clearance
        self._clearance_ready = False
        self.repair_clearance = repair_clearance or strict_clearance
        self.freeze_fixtures = freeze_fixtures
        self._first_fixtures = None
        self.repair_occlusion = False
        self.physics = validate(physics)
        self.hardware_control = hardware_control
        if hardware_control:
            if control not in (None, "baseline") or contact_guard:
                raise ValueError(
                    "Panda hardware control replaces reference control and contact_guard"
                )
            self.control = "hardware"
        else:
            self.control = validate(physics if control is None else control)
        self.changes = []
        self.compliant = compliant
        self.compliance = []
        self.family = suite.split("_")[0]
        root = activate(self.family)
        self.seed = seed
        if self.family == "libero":
            tasks = list(suites()[suite].values())
            if not 0 <= index < len(tasks):
                raise IndexError(index)
            self.task = tasks[index]
            path = root / "bddl_files" / suite / self.task.bddl_file
            initial = root / "init_files" / suite / self.task.init_states_file
        else:
            if index < 0:
                raise IndexError(index)
            self.task = catalogue(self.family)[suite][index]
            path = self.task.path
            initial = self.task.init
        from libero.libero.envs.env_wrapper import ControlEnv

        self.cfg = {}
        if self.family == "pro":
            from . import pro

            self.cfg = pro.config(str(path))
        guard_runtime_move = guard_runtime_move or (
            contact_guard and "runtime_move" in self.cfg
        )
        self.guard_runtime_move = guard_runtime_move
        if guard_runtime_move and "runtime_move" not in self.cfg:
            raise ValueError("Expected a PRO runtime_move task")
        self.states = load_states(initial) if initial else None
        self.variant_pose = re.search(r"_initstate_([1-9]\d*)", path.stem)
        random.seed(seed)
        np.random.seed(seed)
        from robosuite.utils.errors import RandomizationError

        # Constructor samples a throwaway arrangement before the published
        # qpos is installed. Dense Plus layouts can exhaust that sampler.
        for attempt in range(6):
            try:
                self.env = ControlEnv(
                    str(path),
                    use_camera_obs=False,
                    has_offscreen_renderer=False,
                    hard_reset=False,
                )
                break
            except RandomizationError:
                if attempt == 5 or self.states is None:
                    raise
        self.noise = getattr(self.env, "noise", 0)
        self.env.noise = 0
        self.instruction = (
            self.env.language_instruction
            if self.family != "libero"
            else self.task.language
        )
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        if appearance == "hardware":
            from . import panda_appearance

            panda_appearance.apply(self.model)
        if self.states is None or benchmark:
            # Site samplers inspect fixture poses via mj_step1 before writing
            # this episode's placements. Preserve fresh-constructor semantics.
            self._fixture_pos = self.model.body_pos.copy()
            self._fixture_quat = self.model.body_quat.copy()
        if self.cfg:
            pro.setup(self)
        if self.physics == "reference":
            self.changes = apply(
                self.model, self.data, scale=pro.scale_map(self.cfg) if self.cfg else {}
            )
        if self.compliant:
            self.compliance = compliance.configure(self.model)
        if self.control == "reference":
            configure_panda(self.model)
        if support_v2:
            self._base_ref = self.model.geom_solref.copy()
            self._base_imp = self.model.geom_solimp.copy()
        self._guard = None
        self.contact_report = {}
        if contact_guard:
            from .libero_force import ContactGuard

            self._guard = ContactGuard(self.model, light_grasp=light_grasp)

        if (
            self.states is not None
            and "object_placement" not in self.cfg
            and self.states.shape[1] != 1 + self.model.nq + self.model.nv
        ):
            raise ValueError(
                f"init shape {self.states.shape} incompatible with {self.model.nq}, {self.model.nv}"
            )

    @libero_rng.isolated
    def reset(self, episode=0):
        self.runtime_move_check = None
        self._clearance_ready = False
        if self.strict_clearance and not self.repair_clearance:
            raise ValueError("Strict clearance requires clearance repair")
        if not 0 <= episode < (len(self.states) if self.states is not None else 50):
            raise IndexError(episode)
        self.steps = 0
        self.episode = episode
        if self.support_v2:
            self.model.geom_solref[:] = self._base_ref
            self.model.geom_solimp[:] = self._base_imp
        if self._guard is not None:
            self.contact_report = {}
            self._guard.restore(self.model)
        if self.benchmark:
            # Start from the same post-constructor RNG snapshot as the first
            # reset. Published episodes supply qpos/qvel but omit fixtures.
            # Generated Pro layouts still use the episode-specific seed below.
            libero_rng.restore(self._reset_rng)
            self.model.body_pos[:] = self._fixture_pos
            self.model.body_quat[:] = self._fixture_quat
        if self.states is None:
            random.seed(self.seed + episode)
            np.random.seed(self.seed + episode)
        from robosuite.utils.errors import RandomizationError

        for retry in range(20):
            if self.states is None:
                self.model.body_pos[:] = self._fixture_pos
                self.model.body_quat[:] = self._fixture_quat
            try:
                obs = self.env.env.reset()
                break
            except RandomizationError:
                if retry == 19:
                    raise
        if self.control == "reference" and self._guard is None:
            limit_osc(self.env.robots[0].controller, self.model.opt.timestep)
        self.shifts = {}
        self.clearance = {}
        if self.states is not None:
            # Published vectors omit fixed BDDL fixtures. Keep a copy of the
            # first sampled placement, as used by the initial contact audit.
            if self._first_fixtures is None:
                self._first_fixtures = (
                    self.model.body_pos.copy(),
                    self.model.body_quat.copy(),
                )
            elif self.freeze_fixtures or self.repair_clearance:
                self.model.body_pos[:], self.model.body_quat[:] = self._first_fixtures
            state = self.states[episode].copy()
            if self.variant_pose:
                state[1:8] = self.env.robots[0].robot_model.init_qpos
            if self.cfg:
                from .pro import initialize

                state = initialize(self, state)
                if len(state) != 1 + self.model.nq + self.model.nv:
                    raise ValueError(state.shape)
            obs = self.env.set_init_state(state)
        if self.strict_clearance:
            from . import libero_regions
            from .libero_clearance import check_clearance, failed_predicates

            boxes = libero_regions.regions(self)
            previous_missing = libero_regions.missing(self, boxes)
            previous_goals = failed_predicates(self.env.env, "goal_state")
        if self.repair_support or self.repair_clearance:
            from .diagnostics import resolve_support

            obs, self.shifts = resolve_support(self)
            if self.states is None:
                from .libero_support import project_straddlers

                obs = project_straddlers(self, obs)
        if self.repair_clearance:
            from .libero_clearance import project

            if self.reset_v3 and self.states is None:
                from .libero_reset import site_frame

                obs, site_changes = site_frame(self, obs)
            obs, self.clearance = project(self, obs)
            if self.reset_v3 and self.states is None:
                self.clearance["site_frame_mm"] = site_changes
        if self.strict_clearance:
            obs = check_clearance(self, previous_goals, previous_missing, boxes, obs)
            if self.support_v2:
                from .libero_seat import configure_floor

                configure_floor(self)
            self._clearance_ready = True
        if self._guard is not None:
            self._guard.apply(self)
            if self.control == "reference":
                # Apply the reference slew and joint effort limits to the
                # combined torque request, including the contact response.
                limit_osc(self.env.robots[0].controller, self.model.opt.timestep)
        if self.hardware_control:
            from .panda_control import install

            install(self.model, self.data, self.env.robots[0])
        return obs

    @libero_rng.isolated
    def render(self, camera="agentview", size=256, *, renderer="mujoco", samples=16):
        image = super().render(camera, size, renderer=renderer, samples=samples)
        return self.postprocess(camera, image)

    def postprocess(self, camera, image):
        """Apply the benchmark's camera perturbations after either RGB backend."""
        if camera == "agentview" and "observation" in self.cfg:
            c = self.cfg["observation"]
            rng = np.random.default_rng([self.seed, self.episode, self.steps])
            return np.clip(
                image * float(c["brightness"][0])
                + rng.normal(0, float(c["sigma"][0]), image.shape),
                0,
                255,
            ).astype(np.uint8)
        if camera != "agentview" or not self.noise:
            return image
        from libero.libero.envs import env_wrapper as fx
        from PIL import Image

        filters = [
            fx.motion_blur,
            fx.gaussian_blur,
            fx.zoom_blur,
            fx.fog,
            fx.glass_blur,
        ]
        kind, level = divmod(self.noise - 1, 10)
        rng = np.random.get_state()
        try:
            np.random.seed([self.seed, self.episode, self.steps])
            return filters[kind](Image.fromarray(image), level + 1).astype(np.uint8)
        finally:
            np.random.set_state(rng)

    @libero_rng.isolated
    def step(self, action):
        if self.strict_clearance and not self._clearance_ready:
            raise RuntimeError("Strict clearance requires a successful reset")
        if self.cfg:
            from .pro import before_step

            before_step(self)
        command = self.action(action)
        if self._guard is not None and self._guard.light_grasp:
            # PandaGripper.format_action uses the sign of the last action.
            # Read this command before robosuite computes its first torque.
            self._guard.close_command = bool(command[-1] > 0)
        obs, reward, success, info = self.env.step(command)
        self.steps += 1
        return (
            obs,
            float(reward),
            bool(success),
            self.steps >= self.horizon,
            dict(info, success=bool(success)),
        )

    def close(self):
        super().close()
        self.env.close()
