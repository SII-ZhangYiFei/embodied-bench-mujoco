"""Opt-in fixed profiles for native manipulation tasks.

These are command envelopes. Contact forces and measured speeds may exceed
the drive effort and target-rate limits. No per-task policy tuning.
"""

import numpy as np


def sawyer(m):
    if [m.joint(i).name for i in m.actuator_trnid[:, 0]] != [
        "r_close",
        "l_close",
    ] or m.neq != 1:
        raise ValueError("Unexpected Sawyer transmission")
    # Mocap weld, not seven independent torque drives. Retain upstream
    # position motors and passive damping, limiting each commanded force.
    m.actuator_forcelimited[:] = True
    m.actuator_forcerange[:] = [-30, 30]
    m.eq_solref[0, 0] = 0.025
    return {
        "robot": "Sawyer",
        "speed_m_s": 0.30,
        "finger_limit_N": 30,
        "mocap_weld_s": 0.025,
        "target_lead_m": 0.025,
    }


def fetch(m, blocked):
    if blocked and not m.nu:
        return {"robot": "Fetch", "speed_m_s": 0.30, "gripper_locked": True}
    if m.nu != 2 or any(
        "gripper_finger_joint" not in m.actuator(i).name for i in range(2)
    ):
        raise ValueError("Unexpected Fetch transmission")
    m.actuator_forcelimited[:] = True
    m.actuator_forcerange[:] = [-60.0, 60.0]
    m.actuator_ctrlrange[:] = [0.0, 0.05]
    return {
        "robot": "Fetch",
        "speed_m_s": 0.30,
        "finger_speed_m_s": 0.05,
        "finger_limit_N": 60,
    }


def kitchen(env):
    # Kitchen converts input to joint velocity and then to PD position targets
    # using the previous observation. Keep the upstream PD and control units.
    from .control import FER_EFFORT, FER_SPEED
    from .panda_control import FINGER_FORCE, FINGER_SPEED, KD, KP

    robot = env.base.robot_env
    m = env.model
    if (
        m.nu != 9
        or not np.allclose(m.actuator_forcerange[:7, 1], FER_EFFORT)
        or not np.allclose(m.actuator_ctrlrange[7:], [0, 0.04])
    ):
        raise ValueError("Unexpected Kitchen transmission")
    v = np.r_[FER_SPEED, FINGER_SPEED, FINGER_SPEED]
    bounds = robot.robot_vel_bound[:9]
    bounds[:, 0] = np.maximum(bounds[:, 0], -v)
    bounds[:, 1] = np.minimum(bounds[:, 1], v)
    m.actuator_gainprm[7:, 0] = KP
    m.actuator_biasprm[7:, 1:3] = [-KP, -KD]
    m.actuator_forcelimited[:] = True
    caps = np.r_[FER_EFFORT, FINGER_FORCE, FINGER_FORCE]
    m.actuator_forcerange[:] = np.column_stack((-caps, caps))
    # The native pose estimate includes observation noise. Bound the
    # change of accepted position targets as well, including after resets.
    if not hasattr(env, "_position_limits"):
        env._position_limits = robot._ctrl_position_limits
    previous = env._position_limits(env.data.qpos[:9]).copy()

    def bounded(ctrl_position):
        nonlocal previous
        goal = env._position_limits(ctrl_position)
        previous = np.clip(goal, previous - v * robot.dt, previous + v * robot.dt)
        return previous.copy()

    robot._ctrl_position_limits = bounded
    return {
        "robot": "Franka Kitchen",
        "joint_speed_rad_s": FER_SPEED.tolist(),
        "finger_speed_m_s": FINGER_SPEED,
        "finger_limit_N": FINGER_FORCE,
        "finger_kp": KP,
        "finger_kd": KD,
    }


def gym_reset(env):
    if env.task.startswith("Fetch"):
        return fetch(env.model, env.base.block_gripper)
    if env.task.startswith("FrankaKitchen"):
        return kitchen(env)
    # Approximate a triangular full-travel cycle at 1 Hz in actuator
    # coordinates. Adroit's virtual translation/rotation stages have no
    # direct Shadow counterpart. Do not apply the hand rate there.
    m = env.model
    if getattr(env.base, "relative_control", False):
        raise ValueError("Expected absolute hand commands")
    mask = np.array([not m.actuator(i).name.startswith("A_AR") for i in range(m.nu)])
    if mask.sum() not in (20, 24):
        raise ValueError("Unexpected hand transmission")
    center = m.actuator_ctrlrange.mean(axis=1)
    half = np.ptp(m.actuator_ctrlrange, axis=1) * 0.5
    env._hand_mask = mask
    env._hand_target = np.clip((env.data.actuator_length - center) / half, -1.0, 1.0)
    return {
        "robot": "Adroit" if env.task.startswith("Adroit") else "Shadow",
        "hand_cycle_hz": 1.0,
        "channels": int(mask.sum()),
    }


def gym_action(env, action):
    config = env.changes[0]
    if env.task.startswith("Fetch"):
        # Upstream translates XYZ actions to 50 mm pose increments, finger
        # actions to *metres relative to the actual current position*.
        command = action.copy()
        size = 0.05 * np.linalg.norm(command[:3])
        distance = config["speed_m_s"] * env.base.dt
        if size > distance:
            command[:3] *= distance / size
        if config.get("gripper_locked"):
            return command
        limit = config["finger_speed_m_s"] * env.base.dt
        command[3] = np.clip(command[3], -limit, limit)
        return command
    if env.task.startswith("FrankaKitchen"):
        return action
    delta = 4 * config["hand_cycle_hz"] * env.base.dt
    command = action.copy()
    mask = env._hand_mask
    previous = env._hand_target[mask]
    command[mask] = np.clip(action[mask], previous - delta, previous + delta)
    env._hand_target = command.copy()
    return command


def jaco_reset(env):
    m = env.model
    speeds = np.r_[np.deg2rad([36] * 3 + [48] * 3), [5.0] * 3]
    torques = np.array([30.5] * 3 + [6.8] * 3 + [1.0] * 3)
    if (
        m.nu != 9
        or not np.allclose(m.actuator_ctrlrange, np.stack([-speeds, speeds], axis=1))
        or not np.allclose(m.actuator_forcerange, np.stack([-torques, torques], axis=1))
    ):
        raise ValueError("Unexpected Jaco velocities or torques")
    # Preserve dm_control's measured-range velocity controller. Smooth
    # discontinuous commands by ramping both hands and arm over 120 ms.
    env._velocity = np.zeros_like(speeds)
    env._delta = speeds * env.control_timestep / 0.12
    return {
        "robot": "Jaco",
        "velocity_rad_s": speeds.tolist(),
        "torque_Nm": torques.tolist(),
        "ramp_s": 0.12,
    }


def jaco_action(env, command):
    env._velocity = np.clip(
        command, env._velocity - env._delta, env._velocity + env._delta
    )
    return env._velocity.copy()
