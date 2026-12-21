"""Simulation-only sensitivity settings. See docs/validation.md for sources and units."""

import numpy as np

# Real Stanford arx5-sdk 36eabcb: config.h X5 and joint_controller_6.
# Treat the numerical SDK gains as candidate joint PD gains. This is an
# approximation, not a motor-current or gearbox identification.
X5_P = np.array([80.0, 70.0, 70.0, 30.0, 30.0, 20.0])
X5_D = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 0.7])
X5_MIN = np.array([-3.14, -0.05, -0.1, -1.6, -1.57, -2.0])
X5_MAX = np.array([2.618, 3.50, 3.20, 1.55, 1.57, 2.0])
X5_EFFORT = np.array([30.0, 40.0, 30.0, 15.0, 10.0, 10.0])
X5_SPEED = np.array([5.0, 5.0, 5.5, 5.5, 5.0, 5.0])
X5_RATE = np.tile(np.r_[X5_SPEED, 0.15, 0.15], 2)  # total gap speed 0.3 m/s

# FCI Franka Emika Robot limits, J1..J7.
FER_EFFORT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
FER_SPEED = np.array([2.175] * 4 + [2.61] * 3)


def validate(mode):
    if mode not in ("baseline", "reference"):
        raise ValueError(mode)
    return mode


def configure_panda(m):
    for i, tau in enumerate(FER_EFFORT):
        a = m.actuator(i)
        if not a.name.endswith(f"torq_j{i + 1}"):
            raise ValueError(a.name)
        a.ctrlrange[:] = [-tau, tau]


def configure_x5(m, *, joint_limits=True):
    for side in ("left", "right"):
        for i in range(6):
            name = f"{side}_joint{i + 1}"
            a = m.actuator(name)
            a.gainprm[0] = X5_P[i]
            a.biasprm[1:3] = [-X5_P[i], -X5_D[i]]
            a.ctrlrange[:] = [X5_MIN[i], X5_MAX[i]]
            if joint_limits:
                m.joint(name).range[:] = a.ctrlrange
            a.forcerange[:] = [-X5_EFFORT[i], X5_EFFORT[i]]


def x5_targets(m, start, goal, reference):
    # Commands every 2 ms in the reference case. MuJoCo integrates the
    # position actuators every 1 ms. Do not clip measured velocity.
    if not reference:
        for i in range(1, 41):
            yield start + (goal - start) * (i / 40)
        return
    goal = np.clip(goal, *m.actuator_ctrlrange[:16].T)
    max_change = X5_RATE * 0.002
    prev = start
    for i in range(1, 21):
        target = start + (goal - start) * (i / 20)
        prev = prev + np.clip(target - prev, -max_change, max_change)
        yield prev
        yield prev


def limit_osc(controller, dt):
    """Apply a slew limit on the OSC component before robot.control writes ctrl.

    The upstream controller recreates on reset. Keep the original method to
    avoid stacking wrappers if a future reset reuses a controller instance.
    """
    if not hasattr(controller, "_unlimited_run"):
        controller._unlimited_run = controller.run_controller
    previous = np.zeros(7)
    delta = 1000.0 * dt

    def limited():
        request = controller._unlimited_run()
        bias = controller.torque_compensation.copy()
        residual = previous + np.clip(request - bias - previous, -delta, delta)
        applied = np.clip(bias + residual, -FER_EFFORT, FER_EFFORT)
        previous[:] = applied - bias
        controller.torques = applied
        return applied

    controller.run_controller = limited
