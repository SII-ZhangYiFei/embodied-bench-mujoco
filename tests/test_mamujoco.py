"""Factorization, upstream parity, sparse tendon features and optional clearance."""

import mujoco as mj
import numpy as np
import pytest

from emb.mamujoco import floor_depth_m, make, names

pytest.importorskip("gymnasium_robotics")


@pytest.mark.parametrize("task", names())
def test_action_roundtrip_and_observations(task):
    with make(task) as env:
        obs = env.reset(3)
        assert len(env.agents) > 1
        assert set(obs) == set(env.agents)
        for agent in env.agents:
            assert env.env.observation_space(agent).contains(obs[agent])
        a = np.linspace(-0.12, 0.13, env.neutral.size, dtype=np.float32)
        local = env.split(a)
        np.testing.assert_array_equal(env.join(local), a)
        ids = [
            node.act_ids
            for partition in env.env.agent_action_partitions
            for node in partition
        ]
        assert sorted(ids) == list(range(len(a)))
        obs, r, done, trunc, info = env.step(local)
        assert info["agent_rewards"] == dict.fromkeys(env.agents, r)
        assert info["agent_terminated"] == dict.fromkeys(env.agents, done)
        assert info["agent_truncated"] == dict.fromkeys(env.agents, trunc)
        assert "success" not in info
        with make(task) as replay:
            replay.reset(3)
            replay_obs, *metrics = replay.step(a)
            assert metrics[:3] == [r, done, trunc]
            np.testing.assert_array_equal(replay.data.qpos, env.data.qpos)
            for agent in env.agents:
                np.testing.assert_array_equal(replay_obs[agent], obs[agent])


@pytest.mark.parametrize(
    "task", ("Ant-2x4d", "Reacher-2x1", "Pusher-3p", "Humanoid-9+8")
)
def test_upstream_parallel_replay(task):
    from gymnasium_robotics.envs.multiagent_mujoco import mamujoco_v1

    with make(task) as env:
        raw = mamujoco_v1.parallel_env(scenario=env.scenario, agent_conf=env.agent_conf)
        try:
            env.reset(7)
            raw.reset(seed=7)
            if env.scenario == "Pusher":
                assert [n.act_ids for n in env.env.k_dicts[0][0]] == [2, 0, 1]
                # Canonical tie break for the two shoulder nodes with duplicate labels.
                raw.k_dicts[0][0].sort(key=lambda n: (n.label, n.act_ids))
            for t in range(8):
                a = (
                    np.linspace(-0.11, 0.12, env.neutral.size, dtype=np.float32)
                    * (t + 1)
                    / 8
                )
                actual, r, done, trunc, info = env.step(a)
                expected, rewards, terms, truncs, _ = raw.step(
                    raw.map_global_action_to_local_actions(a)
                )
                for agent in env.agents:
                    np.testing.assert_array_equal(expected[agent], actual[agent])
                    assert (r, done, trunc) == (
                        rewards[agent],
                        terms[agent],
                        truncs[agent],
                    )
                assert info["agent_rewards"] == rewards
                np.testing.assert_array_equal(
                    env.data.qpos, raw.single_agent_env.unwrapped.data.qpos
                )
        finally:
            raw.close()


def test_coupled_jacobian_and_sensor_alignment():
    task = "CoupledHalfCheetah-1p1"
    with make(task) as env, make(task, align_coupled=True) as fixed:
        obs = env.reset(42)
        aligned = fixed.reset(42)
        # Original sensors read the same six joint states for both animals.
        np.testing.assert_array_equal(obs["agent_0"], obs["agent_1"])
        np.testing.assert_array_equal(aligned["agent_1"], obs["agent_1"])
        assert not np.array_equal(aligned["agent_0"], aligned["agent_1"])
        m, d = env.model, env.data
        ref = mj.MjData(m)
        derivatives = []
        for j in (0, 1, 9, 10):
            values = []
            for delta in (-1e-6, 1e-6):
                ref.qpos[:] = d.qpos
                ref.qpos[j] += delta
                mj.mj_forward(m, ref)
                values.append(ref.ten_length[0])
            derivatives.append((values[1] - values[0]) / 2e-6)
        np.testing.assert_allclose(env.env.state()[34:38], derivatives, atol=1e-8)
        for v in aligned.values():
            np.testing.assert_allclose(v[6:10], derivatives, atol=1e-8)
        a = np.linspace(-0.2, 0.2, 12)
        assert env.step(a)[1] == fixed.step(a)[1]
        np.testing.assert_array_equal(d.qpos, fixed.data.qpos)


def test_reject_invalid_actions_and_enforce_truncation():
    with make("Reacher-2x1") as env:
        with pytest.raises(RuntimeError):
            env.step(env.neutral)
        env.reset()
        bad = env.split(env.neutral)
        bad["agent_0"] = np.array([np.nan])
        for action in (bad, {}, [5, 5], [np.inf, 0], [1]):
            with pytest.raises(ValueError):
                env.step(action)
        assert env.steps == 0
        for _ in range(env.horizon):
            _, _, done, trunc, _ = env.step(env.neutral)
        assert trunc and not done
        with pytest.raises(RuntimeError):
            env.step(env.neutral)
        env.reset()
        assert not env.step(env.neutral)[3]


def test_standup_reset_only_changes_free_root_height():
    task = "HumanoidStandup-9+8"
    with make(task) as raw, make(task, lift_reset=True) as fixed:
        raw.reset(0)
        obs = fixed.reset(0)
        assert floor_depth_m(raw) > 0.04
        assert floor_depth_m(fixed) == 0
        q = raw.data.qpos.copy()
        q[2] += fixed.reset_lift_m
        np.testing.assert_array_equal(q, fixed.data.qpos)
        np.testing.assert_array_equal(raw.data.qvel, fixed.data.qvel)
        for agent, expected in fixed.env._get_obs().items():
            np.testing.assert_array_equal(obs[agent], expected)


def test_misconfigured_options():
    with pytest.raises(ValueError):
        make("Pusher-3p", align_coupled=True)
    with pytest.raises(ValueError):
        make("Pusher-3p", lift_reset=True)
    with pytest.raises(ValueError):
        make("Pusher-2x4")
