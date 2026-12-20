"""Reference X5 textile grip. This limits actuator effort, not contact impulses."""

import math

import mujoco as mj
import numpy as np

# A 0.2 kg garment, one pair of opposing pads, effective friction 0.5,
# load margin 2. Rounded up from 3.924 N per pad. Not a motor rating.
DEFAULT_EFFORT_N = 4.0
FULL_GAP_M = 0.088
GAP_SPEED_M_S = 0.30
FINGERS = tuple(f"{side}_joint{i}" for side in ("left", "right") for i in (7, 8))


def configure(model, effort=None):
    """Set both hands' per-slide force range after cotton.configure.

    The existing 2,300 N/m and 100 N s/m gains are effective slide gains.
    SDK motor gains and torque limits are not in these units. The four
    independent slides inherit the reference X5 target rate (0.15 m/s).
    """
    value = DEFAULT_EFFORT_N if effort is None else float(effort)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite finger effort in N")
    ids = []
    for name in FINGERS:
        joint = model.joint(name)
        actuator = model.actuator(name)
        if (
            joint.type[0] != mj.mjtJoint.mjJNT_SLIDE
            or not np.allclose(joint.range, [0.0, FULL_GAP_M / 2], rtol=0, atol=1e-8)
            or actuator.trntype[0] != mj.mjtTrn.mjTRN_JOINT
            or actuator.trnid[0] != joint.id
            or actuator.gear[0] != 1
            or not actuator.forcelimited[0]
        ):
            raise ValueError(f"Expected an X5A position-driven finger slide: {name}")
        ids.append(actuator.id)
    model.actuator_forcerange[ids] = [-value, value]
    return value
