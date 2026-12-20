"""Native dm_control contract, numerical parity and rendering regressions."""

import numpy as np
import pytest

from emb import dmc, native_tasks
from physics.dmc_verify import verify

pytest.importorskip("dm_control")


def test_registry_is_upstream_union():
    from dm_control import manipulation, suite

    expected = {f"{domain}-{task}" for domain, task in suite.ALL_TASKS}
    expected.update(f"manipulation-{task}" for task in manipulation.ALL)
    names = native_tasks.names("dmc")
    assert set(names) == expected and len(names) == 76
    with pytest.raises(ValueError):
        dmc.make("manipulation-bring_ball")


@pytest.mark.parametrize(
    "task",
    [
        "manipulator-insert_peg",
        "manipulation-stack_2_bricks_features",
        "manipulation-lift_brick_vision",
    ],
)
def test_observation_dynamics_and_return(task):
    row = verify(task, 17, 4)
    assert row["exact"] and row["steps"] == 4


def test_action_bounds_discount_and_reset():
    with dmc.make("cartpole-swingup") as env:
        with pytest.raises(RuntimeError):
            env.step([0.0])
        with pytest.raises(ValueError):
            env.reset(-1)
        initial = env.reset(5)
        for action in ([2.0], [np.nan], [0.0, 0.0]):
            with pytest.raises(ValueError):
                env.step(action)
        assert env.steps == 0
        assert env.horizon == 1000
        for _ in range(env.horizon):
            _, _, done, truncated, info = env.step(env.neutral)
        assert not done and truncated
        assert info == {"discount": 1.0, "step_type": "LAST", "success": None}
        with pytest.raises(RuntimeError):
            env.step(env.neutral)
        repeated = env.reset(5)
        for key in initial:
            np.testing.assert_array_equal(initial[key], repeated[key])
        assert env.steps == 0


def test_vision_frames_and_camera_survive_recompile():
    with native_tasks.make("dmc", "manipulation-reach_site_vision") as env:
        for seed in (7, 8):
            obs = env.reset(seed)
            assert any(np.asarray(x).ndim >= 3 for x in obs.values())
            qpos = env.data.qpos.copy()
            cam = native_tasks.camera("dmc", env, "agentview")
            assert cam == env.model.cam(0).name
            rgb = env.render(size=96)
            assert rgb.shape == (96, 96, 3) and rgb.std() > 1
            np.testing.assert_array_equal(qpos, env.data.qpos)
            with pytest.raises(ValueError):
                env.camera("unknown")
            # Jaco has physical joint speed limits outside and inside [-1, 1].
            command = env.neutral.copy()
            command[-1] = 2.0
            env.step(command)
            command[0] = 0.9
            with pytest.raises(ValueError):
                env.step(command)


def test_lqr_no_time_limit_and_zero_discount():
    with dmc.make("lqr-lqr_2_1") as env:
        env.reset(5)
        assert env.horizon is None
        # Place the test fixture at the stationary optimum.
        with env.env.physics.reset_context():
            env.data.qpos[:] = 0.0
            env.data.qvel[:] = 0.0
        _, _, terminated, truncated, info = env.step(env.neutral)
        assert terminated and not truncated
        assert info["step_type"] == "LAST" and info["discount"] == 0.0
