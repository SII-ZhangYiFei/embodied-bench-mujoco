"""Opt-in native controls preserve upstream commands and episode boundaries."""

import numpy as np
import pytest

from emb import native_tasks
from emb.metaworld_setup import RUNTIME


@pytest.mark.parametrize(
    "task",
    [
        "FetchReach-v4",
        "FetchPickAndPlace-v4",
        "HandReach-v3",
        "AdroitHandDoor-v1",
        "FrankaKitchen-v1",
    ],
)
def test_gym_drive_and_reset(task):
    pytest.importorskip("gymnasium_robotics")
    with native_tasks.make("gym", task, hardware_control=True) as env:
        first = None
        for _ in range(2):
            env.reset(3)
            assert env.control == "hardware" and env.physics == "baseline"
            action = np.ones_like(env.neutral)
            start = env.data.qpos.copy()
            if hasattr(env, "_hand_mask"):
                hand = env._hand_target.copy()
            env.step(action)
            np.testing.assert_array_equal(action, np.ones_like(action))
            if first is not None:
                np.testing.assert_allclose(first, env.data.qpos, atol=1e-10)
            first = env.data.qpos.copy()
            if task.startswith("Fetch"):
                if not env.model.nu:
                    assert env.changes[0]["gripper_locked"]
                else:
                    idx = env.model.jnt_qposadr[env.model.actuator_trnid[:, 0]]
                    np.testing.assert_allclose(
                        env.data.ctrl, start[idx] + 0.05 * env.base.dt, atol=1e-8
                    )
                    assert np.max(abs(env.data.actuator_force)) <= 60
            elif task.startswith("Franka"):
                from emb.control import FER_SPEED
                from emb.panda_control import FINGER_FORCE, FINGER_SPEED, KD, KP

                m = env.model
                assert np.all(m.actuator_gainprm[7:, 0] == KP)
                assert np.all(m.actuator_biasprm[7:, 2] == -KD)
                assert np.all(m.actuator_forcerange[7:, 1] == FINGER_FORCE)
                previous = env.data.ctrl.copy()
                env.step(-action)
                limit = (
                    np.r_[FER_SPEED, FINGER_SPEED, FINGER_SPEED] * env.base.robot_env.dt
                )
                assert np.all(abs(env.data.ctrl - previous) <= limit + 1e-9)
                assert np.max(abs(env.data.actuator_force[7:])) <= FINGER_FORCE
            else:
                mask = env._hand_mask
                assert np.all(
                    abs(env._hand_target[mask] - hand[mask]) <= 4 * env.base.dt + 1e-6
                )
                assert np.all(env._hand_target[~mask] == 1)
            env.step(-action)


def test_jaco_velocity_and_reset():
    pytest.importorskip("dm_control")
    with native_tasks.make(
        "dmc", "manipulation-stack_2_bricks_features", hardware_control=True
    ) as env:
        for _ in range(2):
            env.reset(0)
            env.step(env.action_spec.maximum)
            np.testing.assert_allclose(
                env.data.ctrl, env.action_spec.maximum * env.control_timestep / 0.12
            )
            env.step(env.action_spec.minimum)
            np.testing.assert_allclose(env.data.ctrl, 0.0, atol=1e-8)


def test_no_abstract_hardware():
    with pytest.raises(ValueError, match="physical robot"):
        native_tasks.make("mamujoco", "Pusher-3p", hardware_control=True)
    pytest.importorskip("dm_control")
    with pytest.raises(ValueError, match="Jaco"):
        native_tasks.make("dmc", "manipulator-bring_ball", hardware_control=True)


@pytest.mark.skipif(
    not (RUNTIME / "metaworld/__init__.py").is_file(), reason="optional Meta-World"
)
def test_sawyer_envelope():
    from emb.metaworld import make

    with pytest.raises(ValueError, match="separately"):
        make("reach-v3", force_control=True, hardware_control=True)
    with make("reach-v3", hardware_control=True) as env:
        for _ in range(2):
            env.reset(0)
            p = env.data.mocap_pos.copy()
            env.step([1, 1, 1, 1])
            assert np.linalg.norm(env.data.mocap_pos - p) <= 0.3 * env.env.dt + 1e-8
            assert np.all(np.abs(env.data.actuator_force) <= 30)
            assert env.model.eq_solref[0, 0] == 0.025


def test_jaco_probe_skips_stale_force_ids():
    pytest.importorskip("dm_control")
    from physics.native_probes import run

    result = run(("dmc", "manipulation-stack_2_bricks_features", 0))
    assert result["same_initial"] and result["changed"]
    for row in result["pair"]:
        assert row["final"] is None
        assert row["depth_mm"] > 0
        assert "point_normal_N" not in row
        assert "pair_resultant_N" not in row
