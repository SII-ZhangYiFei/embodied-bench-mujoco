"""Generate open-loop dual X5 commands at 25 Hz for adult layout zero.

Replay fold.csv for a full fold, stress.csv for a partial fold with a
wider hem release, or lift.csv to try that release on a flat shirt. Each
has a control with the original wider approach and looser pinch. These
are simulated motion targets for the adult layout. A replay determines
whether the grippers actually hold the cloth or the release guard fires.

    ./run examples.adult_fold
    ./run examples.dual_fold --cloth adult_fine --plan artifacts/adult-ik/fold.csv --out artifacts/fold
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from emb.adult import BASE_X, BASE_Y

# The original three motion tapes are retained as controls. They approach
# at 40 mm per jaw and can activate the withdrawal guard before pickup.
CONTROL = {"fold": "plan", "stress": "counter", "lift": "probe"}
MODES = (*CONTROL.values(), *CONTROL)
# Each keyframe is x, y, height above table (mm), pitch from vertical
# and wrist roll (rad), and single jaw travel (mm). Coordinates are
# specified for the left hand and reflected about x = 0 for the right.
OPEN = 40.0
PARK = (-283, 31, 141, 0.17, 0, OPEN)
HIGH = (-578, -147, 107, 0, 0.34, OPEN)
CUFF = (-578, -147, 0.55, 0, 0.34)
HEM = (-195, -321, 0.55, 0, -0.485)


def inverse(x, y, z, pitch, roll, jaw, side):
    """Elbow-up radial IK with neutral wrist swivel. Inputs mm and radians."""
    h = np.pi / 2 - pitch
    dx = side * (-x * 0.001 - BASE_X)
    dy = y * 0.001 - BASE_Y
    # X5 joint origins from the URDF. Resolve the lateral 0.5 mm offset
    # before projecting the elbow triangle onto the radial plane.
    r = np.sqrt(dx * dx + dy * dy - 0.0005**2)
    yaw = np.arctan2(-dx, dy) + np.arctan(0.0005 / r)
    height = z * 0.001 - 0.1005 + 0.25397 * np.sin(h)
    radius = r - 0.02 - 0.25397 * np.cos(h)
    a = 0.264
    b = np.hypot(0.245, 0.056)
    c = (height**2 + radius**2 - a * a - b * b) / (2 * a * b)
    if not abs(c) < 1:
        raise ValueError((x, y, z, pitch, c))
    angle = np.arccos(c)
    u = (
        np.pi
        - np.arctan2(height, radius)
        - np.arctan2(b * np.sin(angle), a + b * np.cos(angle))
    )
    v = np.pi - np.arctan2(0.056, 0.245) - angle
    return np.array([yaw, u, v, u - v - h, 0, -side * roll, jaw / 44])


def sleeve(start, closed):
    return [
        (start, HIGH),
        (start + 13, (*CUFF, OPEN)),
        (start + 17, (*CUFF, OPEN)),
        (start + 27, (*CUFF, closed)),
        (start + 30, (*CUFF, closed)),
        (start + 40, (-550, -99, 102, 0.05, 0.29, closed)),
        (start + 50, (-495, 15, 190, 0.21, 0.16, closed)),
        (start + 58, (-405, 60, 210, 0.28, 0.10, closed)),
        (start + 66, (-260, 110, 200, 0.30, 0.0, closed)),
        (start + 76, (-70, 80, 160, 0.38, 0, closed)),
        (start + 85, (72, 57, 125, 0.50, 0, closed)),
        (start + 94, (162, 60, 50, 0.68, 0, closed)),
        (start + 97, (162, 60, 50, 0.68, 0, closed)),
        (start + 107, (162, 60, 50, 0.68, 0, OPEN)),
        (start + 112, (121, 60, 97, 0.62, 0, OPEN)),
        (start + 121, (-33, 64, 154, 0.42, 0, OPEN)),
        (start + 134, PARK),
    ]


def hem(mode, closed):
    lead = [
        (283, PARK),
        (298, (-175, -130, 135, 0.12, -0.19, OPEN)),
        (312, (-195, -321, 105, 0, -0.485, OPEN)),
        (325, (*HEM, OPEN)),
        (329, (*HEM, OPEN)),
        (339, (*HEM, closed)),
        (342, (*HEM, closed)),
        (351, (-193, -286, 107, 0.06, -0.30, closed)),
    ]
    if mode != "plan":
        # Draw both sides in from the hem. At release both hands point
        # down and each jaw opens along y, straddling the folded edge.
        x = -224 if mode == "counter" else -195
        roll = np.arctan2(-BASE_Y, BASE_X + x * 0.001)
        target = (x, 0, 39, 0, roll)
        return lead + [
            (362, (-193, -140, 187, 0.23, 0.02, closed)),
            (372, (-193, -60, 160, 0.18, 0.36, closed)),
            (382, (-195, -12, 88, 0.08, 0.68, closed)),
            (391, (*target, closed)),
            (394, (*target, closed)),
            (406, (*target, 44)),
            (427, (*target, 44)),
            (439, (-205, 0, 148, 0.14, roll, 44)),
        ]
    target = (-190, 298, 44, 0.4, 0)
    return lead + [
        (362, (-183, -115, 225, 0.35, 0, closed)),
        (370, (-185, 0, 285, 0.58, 0, closed)),
        (381, (-180, 150, 225, 0.48, 0, closed)),
        (391, (-190, 242, 135, 0.45, 0, closed)),
        (401, (*target, closed)),
        (404, (*target, closed)),
        (414, (*target, OPEN)),
        (425, (-190, 270, 135, 0.52, 0, OPEN)),
        (439, (-230, 75, 170, 0.26, 0, OPEN)),
    ]


def arm(side, mode, closed):
    if mode == "probe":
        keys = []
    elif side == -1:
        keys = sleeve(25, closed) + [(215, PARK)]
    else:
        keys = [
            (25, PARK),
            (90, PARK),
            (106, (-405, 50, 150, 0.2, 0.1, OPEN)),
            (119, (-535, -48, 130, 0.15, 0.23, OPEN)),
        ] + sleeve(138, closed)
    keys += hem(mode, closed)
    if mode == "probe":
        keys = [(t - 258, p) for t, p in keys]
    t, v = zip(*keys)
    poses = PchipInterpolator(t, v)(np.arange(t[0], t[-1] + 1))
    q = np.array([inverse(*p, side) for p in poses])
    rest = np.array([0.0, 0, 0, 0, 0, 0, 1])
    a = np.arange(t[0])[:, None] / t[0]
    b = np.arange(1, 30)[:, None] / 29
    return np.vstack(
        (
            rest + (q[0] - rest) * a * a * (3 - 2 * a),
            q,
            q[-1] + (rest - q[-1]) * b * b * (3 - 2 * b),
            np.tile(rest, (12, 1)),
        )
    )


def make_plan(mode="fold"):
    """Return the phase labels and 14 X5 targets per frame."""
    if mode not in MODES:
        raise ValueError(mode)
    revised = mode in CONTROL
    mode = CONTROL.get(mode, mode)
    closed = 0.4 if revised else 1.2
    q = np.column_stack([arm(s, mode, closed) for s in (-1, 1)])
    if revised:
        # Narrow to 56 mm before contact. Keep the release opening and
        # the withdrawal safeguard unchanged.
        for contact, jaw in [(38, 6), (151, 13), (325, 6), (325, 13)]:
            if mode == "probe":
                if contact != 325:
                    continue
                contact -= 258
            limit = np.interp(
                np.arange(len(q)) - contact, [-12, -3, 14, 20], [44, 28, 28, 44]
            )
            q[:, jaw] = np.minimum(q[:, jaw], limit / 44)
    # Labels describe the active operation. The right approach overlaps
    # left release and withdrawal while the hands are clear of each other.
    phase = np.full(len(q), "rest", dtype="U24")
    for s, t in [("left", 25), ("right", 138)]:
        for j, name in [
            (-25, "approach"),
            (13, "close"),
            (30, "lift"),
            (50, "cross"),
            (76, "tuck"),
            (97, "release"),
            (107, "withdraw"),
        ]:
            phase[t + j :] = s + "_" + name
    offset = 258 if mode == "probe" else 0
    transitions = [
        (273, "lower_approach"),
        (325, "lower_close"),
        (342, "lower_hem_lift"),
        (362, "lower_raise"),
    ]
    if mode == "plan":
        transitions += [(381, "lower_roll"), (404, "lower_release"), (414, "withdraw")]
    else:
        transitions += [(394, "lower_release"), (427, "withdraw")]
    if offset:
        phase[:] = "lower_approach"
    for t, name in transitions + [(439, "home"), (468, "rest")]:
        phase[t - offset :] = name
    return phase, q


def write_plans(out):
    """Write CSVs in the format accepted by examples.dual_fold."""
    header = ["phase"] + [
        s + "_" + k
        for s in ("left", "right")
        for k in ("q1", "q2", "q3", "q4", "q5", "q6", "open")
    ]
    out.mkdir(exist_ok=True, parents=True)
    for name in MODES:
        phase, q = make_plan(name)
        with (out / (name + ".csv")).open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows([p, *a] for p, a in zip(phase, q))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/adult-ik"))
    write_plans(parser.parse_args().out)


if __name__ == "__main__":
    main()
