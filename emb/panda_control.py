"""Opt-in FER motor envelope. See docs/physics/calibration/panda.md."""

import numpy as np

from .control import FER_EFFORT, FER_SPEED

SLEW = 1000.0
FINGER_SPEED = 0.050
FINGER_FORCE = 15.0
KP = FINGER_FORCE / 0.005
# Model has about 1 kg reflected inertia and 100 N s/m passive damping per slide.
KD = 10.0


def install(m, d, robot):
    """Install after reset. All arm and gripper outputs share the same integration clock."""
    arm = np.array([m.actuator(f"robot{robot.idn}_torq_j{j}").id for j in range(1, 8)])
    fingers = np.array(
        [
            i
            for i in range(m.nu)
            if m.actuator(i).name.startswith(f"gripper{robot.idn}_")
            and m.actuator(i).name.endswith(
                ("gripper_finger_joint1", "gripper_finger_joint2")
            )
        ],
        dtype=int,
    )
    if len(fingers) not in (0, 2):
        raise ValueError("Incomplete Panda hand")
    if len(fingers):
        if not np.allclose(m.actuator_ctrlrange[fingers], [[0, 0.04], [-0.04, 0]]):
            raise ValueError("Unexpected Panda hand travel")
        m.actuator_gainprm[fingers, 0] = KP
        m.actuator_biasprm[fingers, 1:3] = [-KP, -KD]
        m.actuator_forcelimited[fingers] = True
        m.actuator_forcerange[fingers] = [-FINGER_FORCE, FINGER_FORCE]
    m.actuator_ctrlrange[arm] = np.column_stack((-FER_EFFORT, FER_EFFORT))
    ctrl = (
        robot.part_controllers["right"]
        if hasattr(robot, "part_controllers")
        else robot.controller
    )
    ctrl.actuator_min = -FER_EFFORT.copy()
    ctrl.actuator_max = FER_EFFORT.copy()
    dofs = m.jnt_dofadr[m.actuator_trnid[arm, 0]]
    slides = m.jnt_qposadr[m.actuator_trnid[fingers, 0]]
    torque_step = SLEW * m.opt.timestep
    finger_step = FINGER_SPEED * m.opt.timestep
    previous = None
    hand = None
    upstream = getattr(robot, "_panda_upstream", robot.control)
    robot._panda_upstream = upstream

    def control(action, policy_step=False):
        nonlocal previous, hand
        # Source replay can replace the reset state before the first command.
        if previous is None:
            previous = np.clip(d.qfrc_bias[dofs], -FER_EFFORT, FER_EFFORT)
            hand = np.clip(d.qpos[slides], *m.actuator_ctrlrange[fingers].T)
        result = upstream(action, policy_step=policy_step)
        # Remove outward drive at the velocity envelope. Never edit observed qvel.
        speed = d.qvel[dofs]
        request = d.ctrl[arm]
        bias = d.qfrc_bias[dofs]
        outward = (np.abs(speed) >= FER_SPEED) & ((request - bias) * speed > 0)
        request[outward] = bias[outward]
        previous = np.clip(
            previous + np.clip(request - previous, -torque_step, torque_step),
            -FER_EFFORT,
            FER_EFFORT,
        )
        d.ctrl[arm] = previous
        if len(fingers):
            hand = hand + np.clip(d.ctrl[fingers] - hand, -finger_step, finger_step)
            d.ctrl[fingers] = hand
        return result

    robot.control = control
