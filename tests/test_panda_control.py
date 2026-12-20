"""FER command invariants in a standalone MuJoCo model without upstream assets."""

from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from emb.panda_control import FER_EFFORT, FER_SPEED, install


def fixture(nf=2, mobile=False, dt=0.002):
    bodies = []
    actuators = []
    for i in range(7):
        bodies.append(f'<body><joint name="j{i}"/><geom size=".01" mass="1"/></body>')
        actuators.append(
            f'<motor name="robot1_torq_j{i + 1}" joint="j{i}" ctrllimited="true" ctrlrange="-80 80"/>'
        )
    for i in range(nf):
        r = "0 .04" if not i else "-.04 0"
        prefix = "right_" if mobile else ""
        bodies.append(
            f'<body><joint name="f{i}" type="slide" axis="1 0 0" range="{r}" armature="1" damping="100"/><geom size=".01" mass=".11"/></body>'
        )
        actuators.append(
            f'<position name="gripper1_{prefix}gripper_finger_joint{i + 1}" joint="f{i}" kp="1000" ctrlrange="{r}"/>'
        )
    m = mj.MjModel.from_xml_string(f"""<mujoco>
        <option timestep="{dt}"/><worldbody>{"".join(bodies)}</worldbody>
        <actuator>{"".join(actuators)}</actuator>
        </mujoco>""")
    d = mj.MjData(m)
    ctrl = SimpleNamespace()
    calls = []

    def control(action, policy_step=False):
        calls.append(policy_step)
        d.ctrl[:] = action

    robot = SimpleNamespace(idn=1, control=control)
    if mobile:
        robot.part_controllers = {"right": ctrl}
    else:
        robot.controller = ctrl
    return m, d, robot, calls


@pytest.mark.parametrize("mobile", [True, False])
@pytest.mark.parametrize("dt", [0.001, 0.002])
def test_panda_hand_and_arm(mobile, dt):
    m, d, r, calls = fixture(mobile=mobile, dt=dt)
    install(m, d, r)
    install(m, d, r)
    d.qpos[7:] = [0.03, -0.03]
    action = np.r_[np.full(7, 200.0), 0.0, 0.0]
    r.control(action, True)
    assert calls == [True]
    np.testing.assert_allclose(d.ctrl[:7], 1000 * dt)
    np.testing.assert_allclose(d.ctrl[7:], np.array([1, -1]) * (0.03 - 0.05 * dt))
    for _ in range(1000):
        r.control(action)
    np.testing.assert_allclose(d.ctrl[:7], FER_EFFORT)
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.actuator_force[7:], [-15, 15])
    # New episode uses the new state, without a second layer of slew limiting.
    mj.mj_resetData(m, d)
    install(m, d, r)
    d.qvel[:7] = FER_SPEED
    r.control(action)
    np.testing.assert_array_equal(d.ctrl[:7], 0)
    np.testing.assert_array_equal(d.qvel[:7], FER_SPEED)
    r.control(-action)
    np.testing.assert_allclose(d.ctrl[:7], -1000 * dt)


def test_arm_only_and_partial_gripper():
    m, d, r, _ = fixture(nf=0)
    install(m, d, r)
    r.control(np.ones(7))
    np.testing.assert_array_equal(d.ctrl, np.ones(7))
    m, d, r, _ = fixture(nf=1)
    with pytest.raises(ValueError, match="Incomplete"):
        install(m, d, r)
