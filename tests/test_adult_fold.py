"""Kinematic preflight, separate from the integrated garment replays."""

import mujoco as mj
import numpy as np
import pytest

from emb.adult import TABLE_Z
from emb.assets import layout
from emb.control import X5_MAX, X5_MIN, X5_SPEED
from emb.dojo import RoboDojo
from examples.dual_fold import read_plan

pytest.importorskip("scipy")
from examples.adult_fold import CONTROL, MODES, make_plan, write_plans


def test_preflight(tmp_path):
    write_plans(tmp_path)
    for name in MODES:
        phase, actions = read_plan(tmp_path / f"{name}.csv")
        np.testing.assert_array_equal(phase, make_plan(name)[0])
        np.testing.assert_array_equal(actions, make_plan(name)[1])
        np.testing.assert_allclose(
            actions[[0, -1]], np.tile(RoboDojo.neutral, (2, 1)), atol=1e-12
        )
        assert "lower_release" in phase and ("left_lift" in phase) == (
            name not in ("probe", "lift")
        )
        for arm in np.split(actions, 2, axis=1):
            assert (arm[:, :6] >= X5_MIN).all() and (arm[:, :6] <= X5_MAX).all()
            peak = np.abs(np.diff(arm, axis=0)).max(axis=0) * 25
            assert (peak[:6] <= X5_SPEED).all()
            assert peak[6] * 0.044 <= 0.15
    with pytest.raises(ValueError):
        make_plan("unknown")


@pytest.mark.parametrize("motion,control", CONTROL.items())
def test_paired_grip_targets(motion, control):
    phase, a = make_plan(motion)
    initial, b = make_plan(control)
    np.testing.assert_array_equal(phase, initial)
    # Keep arm trajectories fixed across the two opening schedules.
    np.testing.assert_array_equal(np.delete(a, [6, 13], 1), np.delete(b, [6, 13], 1))
    start = np.flatnonzero(phase == "lower_close")[0]
    for commands, opening, closed in ((a, 28, 0.4), (b, 40, 1.2)):
        jaws = commands[:, [6, 13]] * 44
        np.testing.assert_allclose(jaws[start], opening)
        np.testing.assert_allclose(jaws.min(axis=0), closed)
        withdraw = np.flatnonzero(phase == "withdraw")[0]
        np.testing.assert_allclose(jaws[withdraw], 40 if motion == "fold" else 44)


def test_targets_clear_workbench_and_align_jaws():
    if not layout("fold_clothes", 0).is_file():
        pytest.skip("Optional RoboDojo assets")
    with RoboDojo("fold_clothes", physics="reference", cloth="adult") as e:
        e.reset(0)
        m, d = e.model, e.data
        for name in MODES:
            phase, actions = make_plan(name)
            for stage, action in zip(phase, actions):
                for arm, goal in zip(d.qpos[:16].reshape(2, 8), action.reshape(2, 7)):
                    arm[:6] = goal[:6]
                    arm[6:] = goal[6] * 0.044
                mj.mj_fwdPosition(m, d)
                # Only inspect rigid contact. An undeformed shirt at its
                # initial height does not predict the loaded cloth motion.
                assert not (d.contact.geom >= 0).all(axis=1).any()
                tips = e.touch._tips(d) - [0, 0, TABLE_Z]
                if stage == "lower_close":
                    np.testing.assert_allclose(
                        tips,
                        [[-0.195, -0.321, 0.00055], [0.195, -0.321, 0.00055]],
                        atol=1e-5,
                    )
                if stage == "lower_release" and name not in ("plan", "fold"):
                    np.testing.assert_allclose(tips[:, 1:], [[0, 0.039]] * 2, atol=1e-5)
                    for side in ("left", "right"):
                        rotation = d.body(side + "_link6").xmat.reshape(3, 3)
                        assert rotation[2, 0] < -0.999 and abs(rotation[1, 1]) > 0.999
