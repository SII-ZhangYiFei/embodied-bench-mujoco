"""Per-finger limits, slide mechanics and a free body retention check."""

import mujoco as mj
import numpy as np
import pytest

from emb.assets import ROBOT
from emb.control import X5_RATE
from emb.x5_grasp import FINGERS, GAP_SPEED_M_S, configure
from physics.x5_grasp import run, static_effort


def model():
    names = ("spare", *FINGERS)
    bodies = "".join(
        f'<body><joint name="{n}" type="slide" range="0 .044"/>'
        '<geom type="sphere" size=".01"/></body>'
        for n in names
    )
    drives = "".join(
        f'<position name="{n}" joint="{n}" kp="2300" kv="100" '
        'ctrlrange="0 .044" forcerange="-8 8"/>'
        for n in reversed(names)
    )
    return mj.MjModel.from_xml_string(
        f"<mujoco><worldbody>{bodies}</worldbody><actuator>{drives}</actuator></mujoco>"
    )


def test_named_effort_only():
    m = model()
    keep = [m.actuator_ctrlrange, m.actuator_biasprm, m.actuator_gainprm, m.jnt_range]
    original = [v.copy() for v in keep]
    assert static_effort(0.2, 0.5) == pytest.approx(3.924)
    np.testing.assert_allclose(X5_RATE[[6, 7, 14, 15]], GAP_SPEED_M_S / 2)
    for effort, expected in [(None, 4), (2, 2), (8, 8)]:
        assert configure(m, effort) == expected
        for name in FINGERS:
            np.testing.assert_array_equal(
                m.actuator(name).forcerange, [-expected, expected]
            )
        np.testing.assert_array_equal(m.actuator("spare").forcerange, [-8, 8])
        for actual, reference in zip(keep, original):
            np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("bad", [np.inf, np.nan, -1, 0])
def test_invalid_effort(bad):
    m = model()
    original = m.actuator_forcerange.copy()
    with pytest.raises(ValueError):
        configure(m, bad)
    np.testing.assert_array_equal(m.actuator_forcerange, original)


def test_rejects_non_unit_gear_before_writing():
    m = model()
    original = m.actuator_forcerange.copy()
    m.actuator(FINGERS[-1]).gear[0] = -1
    with pytest.raises(ValueError, match=FINGERS[-1]):
        configure(m)
    np.testing.assert_array_equal(m.actuator_forcerange, original)


@pytest.mark.skipif(not (ROBOT / "X5A.urdf").is_file(), reason="Optional RoboDojo URDF")
def test_lift_and_slip():
    for effort in (2.0, 4.0, 8.0):
        row = run(10.0, 0.5, effort)
        assert row["held"] == (effort >= 4)
        assert row["released_on_floor"]
        assert row["peak_actuator_N"] == pytest.approx(effort)
        assert row["peak_finger_normal_N"] > effort
        assert row["peak_empty_hand_gap_speed_m_s"] == pytest.approx(
            GAP_SPEED_M_S, abs=0.002
        )
        assert row["empty_hand_surface_gap_mm"] == pytest.approx(2.796, abs=0.001)
        if row["held"]:
            np.testing.assert_allclose(
                row["mean_finger_normals_held_N"], effort, atol=0.01
            )


@pytest.mark.skipif(not (ROBOT / "X5A.urdf").is_file(), reason="Optional RoboDojo URDF")
def test_closure_target_can_matter_more_than_effort():
    for q in (0.4, 1.2):
        row = run(4.8, 1.0, 4.0, closed_mm=q)
        assert row["held"]
        # Empty-hand surface gap differs from the sum of the joint positions.
        gap = row["empty_hand_surface_gap_mm"]
        assert gap == pytest.approx(2 * q + 0.796, abs=0.001)
        force = 2300 * (4.8 - gap) * 0.001 / 2
        np.testing.assert_allclose(row["mean_finger_normals_held_N"], force, atol=0.01)
        assert run(4.8, 0.5, 4.0, closed_mm=q)["held"] == (q < 1.0)


@pytest.mark.parametrize(
    "cloth,effort",
    [("sewn_panel", 8), ("adult_fine_2n", 2), ("adult_fine", 4), ("adult_fine_8n", 8)],
)
def test_fold_reset_keeps_profile_limits(cloth, effort):
    from emb.assets import layout
    from emb.dojo import RoboDojo

    files = (
        layout("fold_clothes", 0),
        ROBOT / "X5A.urdf",
        ROBOT / "meshes/base_link.STL",
        *(ROBOT / f"meshes/link{i}.STL" for i in range(1, 9)),
    )
    if not all(p.is_file() for p in files):
        pytest.skip("Optional RoboDojo robot and layout")
    with RoboDojo("fold_clothes", physics="reference", cloth=cloth) as env:
        env.reset(0)
        for name in FINGERS:
            a = env.model.actuator(name)
            np.testing.assert_array_equal(a.forcerange, [-effort, effort])
            np.testing.assert_array_equal(a.biasprm[1:3], [-2300.0, -100.0])
            assert a.gainprm[0] == 2300.0
