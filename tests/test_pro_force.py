"""Deterministic, asset-free checks for the opt-in LP50 contact guard."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from physics.pro_force import allowance, install


def fixture(free=False, gap=0.010, cone="elliptic"):
    shape = f'<geom type="box" size=".01 .1 .1" pos="{0.02 + gap} 0 0"/>'
    if free:
        shape = "<body><freejoint/>" + shape + "</body>"
    m = mj.MjModel.from_xml_string(f"""<mujoco>
        <option timestep=".002" cone="{cone}"/>
        <worldbody>
            {shape}
            <body name="robot0_base">
                <joint type="slide" axis="1 0 0"/>
                <geom size=".001" mass=".4" contype="0" conaffinity="0"/>
                <body name="gripper0_hand">
                    <geom type="sphere" size=".01" mass=".4"/>
                </body>
            </body>
        </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    d.qvel[-1] = 0.25
    mj.mj_forward(m, d)
    c = SimpleNamespace(
        interpolator_pos=None,
        interpolator_ori=None,
        ee_pos=np.zeros(3),
        ee_ori_mat=np.eye(3),
        ee_pos_vel=np.array([0.25, 0, 0]),
        joint_vel=np.zeros(7),
        torque_compensation=np.ones(7),
        mass_matrix=np.eye(7),
        goal_pos=np.array([0.03, 0.008, 0.01]),
        goal_ori=np.eye(3),
        set_goal=lambda: None,
        run_controller=lambda: np.ones(7) * 2,
    )
    return SimpleNamespace(
        model=m, data=d, env=SimpleNamespace(robots=[SimpleNamespace(controller=c)])
    ), c


def test_predictive_normal_only():
    e, c = fixture()
    old = e.model.geom_gap.copy(), e.model.body_margin.copy()
    old_pos = e.data.qpos.copy()
    g = install(e)
    c.set_goal()
    assert g.summary() == {"approach": 1, "loaded": 0}
    np.testing.assert_allclose(c.goal_pos, [allowance(0.010, 0.25), 0.008, 0.01])
    np.testing.assert_array_equal(c.goal_ori, np.eye(3))
    np.testing.assert_array_equal(c.run_controller(), np.ones(7) * 2)
    np.testing.assert_array_equal(e.model.geom_gap, old[0])
    np.testing.assert_array_equal(e.model.body_margin, old[1])
    np.testing.assert_array_equal(e.data.qpos, old_pos)
    assert not e.data.ncon


@pytest.mark.parametrize(
    "free,command,speed",
    [(True, 0.03, 0.25), (False, -0.03, 0.25), (False, 0.03, 0.01)],
)
def test_no_unneeded_change(free, command, speed):
    e, c = fixture(free=free)
    e.data.qvel[-1] = speed
    mj.mj_forward(e.model, e.data)
    c.goal_pos[0] = command
    g = install(e)
    c.set_goal()
    assert g.summary() == {"approach": 0, "loaded": 0}
    assert c.goal_pos[0] == command


def test_brake_latches_only_until_next_command():
    e, c = fixture(gap=0.1)
    g = install(e)
    c.set_goal()
    c.ee_pos_vel[0] = 0.6
    c.joint_vel[0] = 0.2
    for i in range(3):
        assert c.run_controller()[0] < 1
        c.ee_pos_vel[0] = 0
    assert g.summary() == {"approach": 0, "loaded": 1}
    c.set_goal()
    np.testing.assert_array_equal(c.run_controller(), np.ones(7) * 2)


@pytest.mark.parametrize("cone", ["elliptic", "pyramidal"])
def test_loaded_contact_and_retreat(cone):
    e, c = fixture(gap=-0.002, cone=cone)
    e.data.qvel[-1] = 0
    e.data.qfrc_applied[-1] = 400
    mj.mj_forward(e.model, e.data)
    assert e.data.ncon == 1
    g = install(e)
    c.set_goal()
    assert c.goal_pos[0] < 0.01
    assert g.summary() == {"approach": 0, "loaded": 1}
    c.goal_pos[0] = -0.03
    c.set_goal()
    assert c.goal_pos[0] == -0.03
    assert g.summary() == {"approach": 0, "loaded": 1}


def test_finite_and_bounded_approach():
    assert allowance(0.008, 0.15) == pytest.approx(0.00815)
    assert allowance(-0.001, 0.12) == pytest.approx(0.008)
    assert allowance(0.001, 0.075) is None
    assert allowance(0.010, 0.1) is None
    assert allowance(0.010, -0.2) is None
    with pytest.raises(ValueError):
        allowance(float("nan"), 0.2)
    with pytest.raises(ValueError):
        allowance(0.001, float("inf"))


def test_exception_cannot_leave_proximity_margin_on_live_model(monkeypatch):
    e, c = fixture()
    before = e.model.geom_gap.copy(), e.model.body_margin.copy()
    install(e)

    def fail(m, d):
        assert d is not e.data
        raise RuntimeError("probe failed")

    monkeypatch.setattr(mj, "mj_collision", fail)
    with pytest.raises(RuntimeError, match="probe failed"):
        c.set_goal()
    np.testing.assert_array_equal(e.model.geom_gap, before[0])
    np.testing.assert_array_equal(e.model.body_margin, before[1])


def test_severe_torque_request_brakes_before_effort_clipping():
    e, c = fixture(gap=0.1)
    c.run_controller = lambda: np.array([0, -112, 0, 0, 0, 0, 0])
    c.joint_vel[1] = -0.15
    g = install(e)
    c.set_goal()
    assert c.run_controller()[1] > c.torque_compensation[1]
    assert g.summary() == {"approach": 0, "loaded": 1}
