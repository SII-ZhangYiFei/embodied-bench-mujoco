import numpy as np
import pytest

from emb import native_tasks
from emb.gym_tasks import _joint_constants

pytest.importorskip("gymnasium_robotics")


def test_registered():
    expected = {"fetch": 8, "adroit": 8, "franka": 1, "shadow": 56}
    assert {family: len(native_tasks.names(family)) for family in expected} == expected
    assert set(native_tasks.names("gym")) == {
        name for key in expected for name in native_tasks.names(key)
    }
    with pytest.raises(ValueError):
        native_tasks.make("fetch", "HandReach-v3")


def test_restores_helpers_after_failure():
    from gymnasium_robotics.utils import mujoco_utils

    before = mujoco_utils.mujoco
    with pytest.raises(RuntimeError), _joint_constants():
        assert mujoco_utils.mujoco is not before
        raise RuntimeError
    assert mujoco_utils.mujoco is before


@pytest.mark.parametrize(
    "task",
    [
        "FetchReach-v4",
        "FetchPushDense-v4",
        "HandManipulateEgg_BooleanTouchSensors-v1",
        "AdroitHandDoor-v1",
        "FrankaKitchen-v1",
    ],
)
def test_upstream_match(task):
    import gymnasium as gym

    with native_tasks.make("gym", task) as env:
        env.reset(3)
        action = np.linspace(-0.09, 0.09, env.neutral.size, dtype=env.neutral.dtype)
        _, reward, done, truncated, info = env.step(action)
        assert isinstance(info["success"], bool)
        original = env.data
        before = original.qpos.copy()
        sites = env.model.site_pos.copy()
        site_colors = env.model.site_rgba.copy()
        geom_colors = env.model.geom_rgba.copy()
        with env.visual_state():
            pass
        assert env.data is original
        np.testing.assert_array_equal(before, env.data.qpos)
        np.testing.assert_array_equal(sites, env.model.site_pos)
        np.testing.assert_array_equal(site_colors, env.model.site_rgba)
        np.testing.assert_array_equal(geom_colors, env.model.geom_rgba)
        with _joint_constants(), gym.make(task) as upstream:
            upstream.reset(seed=3)
            _, r, t, u, i = upstream.step(action)
            assert (r, t, u) == (reward, done, truncated)
            np.testing.assert_array_equal(upstream.unwrapped.data.qpos, before)
            np.testing.assert_array_equal(upstream.unwrapped.data.qvel, env.data.qvel)
            if task.startswith("Franka"):
                assert info["success"] == (not i["tasks_to_complete"])
            else:
                assert info["success"] == bool(i.get("success", i.get("is_success")))
        with pytest.raises(ValueError):
            env.step(np.full(env.neutral.shape, 2.0))
