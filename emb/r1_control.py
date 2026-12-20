"""Fixed R1 Pro position servos, using URDF limits and simulation-derived gains."""

import numpy as np

# R1 Pro 3.8.2 robot asset, rad/s and Nm. See docs/physics/calibration/r1.md.
EFFORT = np.array([55, 55, 25, 25, 18, 18, 18], float)
VELOCITY = np.array([7.1209, 7.1209, 8.3776, 8.3776, 10.472, 10.472, 10.472])
# Operating envelope for the comparison, not the G1 motor rating.
FINGER_LIMIT = 0.353 * 9.81 * 1.5 / (2 * 0.5)
# Locked-joint inertia envelopes from the robot model rounded up, not measured.
INERTIA = np.array([0.86, 0.86, 0.16, 0.16, 0.012, 0.012, 0.012])
KP = EFFORT / 0.20
KD = 2 * 0.90 * np.sqrt(INERTIA * KP)


def configure(model, speed):
    for side, start in (("left", 7), ("right", 16)):
        indices = np.arange(start, start + 7)
        for j in range(9):
            name = (
                f"{side}_arm_joint{j + 1}"
                if j < 7
                else f"{side}_gripper_finger_joint{j - 6}"
            )
            i = start + j
            if (
                model.joint(i).name != name
                or model.actuator_trnid[i, 0] != i
                or not model.actuator_forcelimited[i]
            ):
                raise ValueError(f"Unexpected R1 actuator: {name}")
        speed[indices - 3] = np.minimum(speed[indices - 3], VELOCITY)
        model.actuator_gainprm[indices, 0] = KP
        model.actuator_biasprm[indices, 1] = -KP
        model.actuator_biasprm[indices, 2] = -KD
        for j, limit in enumerate([*EFFORT, FINGER_LIMIT, FINGER_LIMIT]):
            row = model.actuator_forcerange[start + j]
            row[:] = max(row[0], -limit), min(row[1], limit)
        fingers = slice(start + 7, start + 9)
        model.actuator_gainprm[fingers, 0] = 500
        model.actuator_biasprm[fingers, 1:3] = [-500, -10]


def advance(m, d, goal, steps):
    """Interpolate each 20 Hz joint request without bypassing integration audits."""
    import mujoco as mj

    start = d.ctrl[3:].copy()
    # 2 ms updates when divisible, otherwise use each physical step.
    chunk = max(1, round(0.002 / m.opt.timestep))
    if steps % chunk:
        chunk = 1
    for i in range(chunk, steps + 1, chunk):
        d.ctrl[3:] = goal if i == steps else start + (i / steps) * (goal - start)
        mj.mj_step(m, d, nstep=chunk)
