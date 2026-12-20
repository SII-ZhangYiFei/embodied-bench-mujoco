"""Gymnasium-Robotics MaMuJoCo using the upstream parallel API."""

import tempfile
from collections.abc import Mapping
from pathlib import Path

import mujoco as mj
import numpy as np

from .base import Env

# For the variable-length bodies these are explicit examples, not a limit
# on the factorizations accepted by Gymnasium-Robotics itself.
_PARTITIONS = {
    "Ant": ("2x4", "2x4d", "4x2"),
    "HalfCheetah": ("2x3", "6x1"),
    "Hopper": ("3x1",),
    "Humanoid": ("9|8",),
    "HumanoidStandup": ("9|8",),
    "Pusher": ("3p",),
    "Reacher": ("2x1",),
    "Swimmer": ("2x1",),
    "Walker2d": ("2x3",),
    "CoupledHalfCheetah": ("1p1",),
    "ManySegmentAnt": ("2x1", "4x2"),
    "ManySegmentSwimmer": ("2x3", "10x2"),
}
_CONFIG = {
    f"{scene}-{conf.replace('|', '+')}": (scene, conf)
    for scene, groups in _PARTITIONS.items()
    for conf in groups
}


def names():
    return tuple(sorted(_CONFIG))


def _coupled(scene, grouping, align_coupled):
    """Adapt both the central and per-agent tendon Jacobian readers locally."""
    from gymnasium.wrappers import TimeLimit
    from gymnasium_robotics.envs.multiagent_mujoco import (
        CoupledHalfCheetahEnv,
        mamujoco_v1,
    )

    class Coupled(CoupledHalfCheetahEnv):
        def tendon_features(self, data):
            # MuJoCo 4.2 stores each row's sparsity pattern on the model.
            m = self.model
            jac = np.empty((m.ntendon, m.nv))
            mj.mju_sparse2dense(
                jac, data.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind
            )
            return jac[0, [0, 1, 9, 10]]

        def _get_obs(self):
            d = self.data
            return np.concatenate(
                (
                    np.delete(d.qpos, [0, 9]),
                    d.qvel,
                    self.tendon_features(d),
                    d.ten_length,
                    d.ten_velocity,
                )
            )

    base = Coupled(render_mode=None)
    parts, edges, shared = mamujoco_v1.get_parts_and_edges(scene, grouping)
    for group in parts:
        for node in group:
            # Upstream 1.4.2 uses indices -6 through -1 for both animals.
            # Opt in to reading the joints controlled by this particular agent.
            if align_coupled:
                m = base.model
                joint = m.actuator_trnid[node.act_ids, 0]
                node.qpos_ids = int(m.jnt_qposadr[joint])
                node.qvel_ids = int(m.jnt_dofadr[joint])
            if "ten_J" in node.extra_obs:
                node.extra_obs = dict(node.extra_obs, ten_J=base.tendon_features)
    return {
        "gym_env": TimeLimit(base, max_episode_steps=1000),
        "agent_factorization": {"partition": parts, "edges": edges, "globals": shared},
    }


def _segments(scene, conf):
    # Isolate the upstream generator from other workers and read-only installs.
    import gymnasium as gym
    from gymnasium_robotics.envs.multiagent_mujoco import (
        many_segment_ant,
        many_segment_swimmer,
    )

    kind = scene.removeprefix("ManySegment")
    generator = many_segment_ant if kind == "Ant" else many_segment_swimmer
    count, length = map(int, conf.split("x"))
    with tempfile.TemporaryDirectory() as tmp:
        xml = str(Path(tmp).resolve() / "body.xml")
        generator.gen_asset(n_segs=count * length, asset_path=xml)
        return gym.make(f"{kind}-v5", xml_file=xml)


def _parallel(scene, conf, align_coupled):
    from gymnasium_robotics.envs.multiagent_mujoco import mamujoco_v1

    kwargs = {}
    if scene == "CoupledHalfCheetah":
        kwargs = _coupled(scene, conf, align_coupled)
    elif scene == "Pusher":
        # Both shoulder nodes carry the same label in 1.4.2. The upstream
        # set-to-sorted-list conversion can randomly swap the two features.
        parts, edges, shared = mamujoco_v1.get_parts_and_edges(scene, conf)
        pan, lift, _ = parts[0]
        if pan.label == lift.label:
            pan.label += "_0"
            lift.label += "_1"
        kwargs = {
            "agent_factorization": {
                "partition": parts,
                "edges": edges,
                "globals": shared,
            }
        }
    elif scene.startswith("ManySegment"):
        kwargs = {"gym_env": _segments(scene, conf)}
    return mamujoco_v1.parallel_env(
        scenario=scene, agent_conf=conf, agent_obsk=1, **kwargs
    )


def floor_depth_m(env):
    """Penetration of a rigid body into the horizontal ground at this sample."""
    floor = env.model.geom("floor").id
    c = env.data.contact
    mask = (c.geom == floor).any(axis=1) & (c.efc_address >= 0)
    return max(0.0, -float(c.dist[mask].min(initial=0)))


class MaMuJoCo(Env):
    """One replay row in global actuator order, or a dictionary of local actions."""

    physics = control = "baseline"
    hide_collision = False
    cameras = ("agentview",)

    def __init__(self, task, *, align_coupled=False, lift_reset=False):
        if task not in _CONFIG:
            raise ValueError(f"Unknown MaMuJoCo configuration {task}")
        self.task = self.instruction = task
        self.changes = []
        self.scenario, self.agent_conf = _CONFIG[task]
        if align_coupled and self.scenario != "CoupledHalfCheetah":
            raise ValueError("align_coupled applies only to CoupledHalfCheetah")
        if lift_reset and self.scenario != "HumanoidStandup":
            raise ValueError("lift_reset applies only to HumanoidStandup")
        self.lift_reset = lift_reset
        self.reset_lift_m = 0.0
        self.align_coupled = align_coupled
        self.env = _parallel(self.scenario, self.agent_conf, align_coupled)
        self.agents = tuple(self.env.possible_agents)
        single = self.env.single_agent_env
        self.base = single.unwrapped
        self.model, self.data = self.base.model, self.base.data
        self.neutral = np.zeros(
            single.action_space.shape, dtype=single.action_space.dtype
        )
        self.views = tuple(
            self.model.cam(i).name
            for i in range(self.model.ncam)
            if self.model.cam(i).name
        )
        self.horizon = single.spec.max_episode_steps if single.spec else 1000
        self.steps = 0
        self.episode = None

    def reset(self, episode=0):
        obs, self.reset_info = self.env.reset(seed=episode)
        self.steps = 0
        self.episode = episode
        if self.lift_reset:
            depth = floor_depth_m(self)
            self.reset_lift_m = depth + 1e-6 if depth else 0.0
            if depth:
                # Preserve the pose and velocities. Only the free root is raised.
                qpos = self.data.qpos.copy()
                qpos[2] += self.reset_lift_m
                self.base.set_state(qpos, self.data.qvel.copy())
                if floor_depth_m(self) > 1e-9:
                    raise RuntimeError("Standup floor clearance failed")
                obs = self.env._get_obs()
        return obs

    def split(self, action):
        """Convert a global actuator vector to the upstream agent groups."""
        vector = self.action(action).astype(self.neutral.dtype)
        if not self.env.single_agent_env.action_space.contains(vector):
            raise ValueError("Action outside the upstream action space")
        return self.env.map_global_action_to_local_actions(vector)

    def join(self, actions):
        """Check every partition before allowing the simulator to advance."""
        if not isinstance(actions, Mapping) or set(actions) != set(self.agents):
            raise ValueError(f"Expected exactly these agents: {self.agents}")
        local = {}
        for agent in self.agents:
            space = self.env.action_space(agent)
            a = np.asarray(actions[agent], dtype=space.dtype)
            if not space.contains(a) or not np.isfinite(a).all():
                raise ValueError(f"Invalid action for {agent}")
            local[agent] = a
        return self.env.map_local_actions_to_global_action(local).astype(
            self.neutral.dtype
        )

    def step(self, action):
        if self.episode is None or not self.env.agents:
            raise RuntimeError("Call reset before starting an episode")
        if isinstance(action, Mapping):
            action = self.join(action)
        obs, rewards, terminated, truncated, infos = self.env.step(self.split(action))
        self.steps += 1
        # These cooperative environments broadcast one reward to every agent.
        # Summing would change the task each time the partition changes.
        first = self.agents[0]
        info = {
            "agent_rewards": rewards,
            "agent_terminated": terminated,
            "agent_truncated": truncated,
            "agent_info": infos,
            "agent_conf": self.agent_conf,
            "align_coupled": self.align_coupled,
            "reset_lift_m": self.reset_lift_m,
        }
        return (
            obs,
            float(rewards[first]),
            bool(terminated[first]),
            bool(truncated[first]),
            info,
        )

    def camera(self, name):
        if name in self.views:
            return name
        if name != "agentview":
            raise ValueError(f"Unknown camera {name}")
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, cam)
        for key, value in (self.base.mujoco_renderer.default_cam_config or {}).items():
            if isinstance(value, np.ndarray):
                getattr(cam, key)[:] = value
            else:
                setattr(cam, key, value)
        return cam

    def render(self, camera="agentview", size=256, **kwargs):
        return super().render(self.camera(camera), size, **kwargs)

    def close(self):
        super().close()
        self.env.close()


def make(task, *, align_coupled=False, lift_reset=False):
    return MaMuJoCo(task, align_coupled=align_coupled, lift_reset=lift_reset)
