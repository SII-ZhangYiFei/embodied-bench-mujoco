"""X5A simulated servo envelope derived from the early X5 arx5-sdk.

All hardware assumptions and limits are in docs/physics/calibration/dojo.md.
"""

import numpy as np

from .control import FER_EFFORT, FER_SPEED, X5_D, X5_P, configure_x5
from .panda_control import FINGER_FORCE, FINGER_SPEED, KP
from .x5_grasp import FINGERS, FULL_GAP_M

MOTOR_RAD_PER_M = 5.03 / FULL_GAP_M
SLIDE_KP = 2 * 0.424 * 5.0 * MOTOR_RAD_PER_M**2
PAD_LIMIT = 1.5 / 2 * MOTOR_RAD_PER_M


# franka_ros, joint_impedance_example_controller.
PEER_K = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])
PEER_D = np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0])


def configure(model, *, peer=False, joint_limits=True):
    """Map SDK gains and apply a damping floor at the fixed home pose."""
    configure_x5(model, joint_limits=joint_limits)
    for side in ("left", "right"):
        for i, kp in enumerate(X5_P):
            a = model.actuator(f"{side}_joint{i + 1}")
            dof = model.jnt_dofadr[a.trnid[0]]
            a.biasprm[2] = -max(X5_D[i], 1.6 * np.sqrt(kp * model.dof_M0[dof]))
    configure_hand(model)
    if peer:
        for i, limit in enumerate(FER_EFFORT):
            a = model.actuator(f"peer{i}")
            a.gainprm[0] = PEER_K[i]
            a.biasprm[1:3] = [-PEER_K[i], -PEER_D[i]]
            a.forcerange[:] = [-limit, limit]
        for i in range(2):
            a = model.actuator(f"pf{i}")
            dof = model.jnt_dofadr[a.trnid[0]]
            a.gainprm[0] = KP
            a.biasprm[1:3] = [-KP, -2 * np.sqrt(KP * model.dof_M0[dof])]
            a.forcerange[:] = [-FINGER_FORCE, FINGER_FORCE]


def configure_hand(model):
    """Use the same sliders on the standalone load fixture and the full arms."""
    for name in FINGERS:
        a = model.actuator(name)
        dof = model.jnt_dofadr[a.trnid[0]]
        a.gainprm[0] = SLIDE_KP
        a.biasprm[1:3] = [-SLIDE_KP, -2 * np.sqrt(SLIDE_KP * model.dof_M0[dof])]
        # Keep the explicit delicate-load cap where a task supplies one.
        limit = min(PAD_LIMIT, float(a.forcerange[1]))
        a.forcerange[:] = [-limit, limit]


PEER_RATE = np.r_[FER_SPEED, FINGER_SPEED, FINGER_SPEED]


def support_drive(env):
    """Rate limit the recorded Panda partner. Use the D/K-adjusted targets from peer.start."""
    if env.frame < 4 * len(env.commands):
        env.support_target = env.commands[env.frame // 4].copy()
        env.support_target[7:] = np.clip(env.support_target[7:], 0.0, 0.04)
        env.frame += 1
    previous = env.data.ctrl[16:25]
    step = PEER_RATE * 0.001
    previous += np.clip(env.support_target - previous, -step, step)
