"""Transfer the seeded adult fold to the X5 hardware-reference controller.

Writes 481 pose commands at 25 Hz. This is a scripted planner for known
flat starting layouts. It does not read a rollout, an outcome or a score.
"""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np

from emb.control import X5_D, X5_MAX, X5_MIN, X5_P, X5_SPEED
from examples.adult_fold import make_plan, placed

PROFILES = ("lead", "release", "place", "loft", "edge")
# Zero-based start of the opening ramp for each hand in the baseline plan.
OPENINGS = ((122, -1), (235, 1), (404, -1), (404, 1))


@cache
def damping_delay():
    """Incremental D/K lag at low frequency, in seconds, at a fixed home pose."""
    from emb.dojo import RoboDojo

    with RoboDojo(
        "fold_clothes", physics="reference", cloth="adult_ref", hardware_control=True
    ) as e:
        e.reset(0)
        damping = -e.model.actuator_biasprm[:6, 2]
        return tuple((damping - X5_D) / X5_P)


def transfer(seed, profile):
    """Generate one ablation without touching servo gains, force limits or safety feedback."""
    if profile not in PROFILES:
        raise ValueError(profile)
    phase, q = make_plan("fold", seed)
    if len(q) != 481 or phase[235] != "right_release" or phase[404] != "lower_release":
        raise ValueError("Expected the adult 481-step fold")
    if profile in ("lead", "loft", "edge"):
        # Offline derivative of the planned target, not measured joint velocity.
        delay = damping_delay()
        for j in (0, 7):
            arm = q[:, j : j + 6]
            arm[:] = np.clip(
                arm + np.gradient(arm, 0.04, axis=0) * delay, X5_MIN, X5_MAX
            )
        if profile == "edge":
            # Move the grasp towards the corners, letting the outside jaw
            # approach from the bare table. Keep the earlier cuff motions.
            for side, j in ((-1, 0), (1, 7)):
                pose = (-195.0, -321.0, 0.55, 0, -0.485, 0.4)
                corner = (-205.0, -330.0, 0.55, 0, -0.485, 0.4)
                delta = (placed(corner, side, seed) - placed(pose, side, seed))[:6]
                weight = np.interp(
                    np.arange(len(q)), [298, 316, 345, 362], [0.0, 1.0, 1.0, 0.0]
                )
                weight = weight * weight * (3.0 - 2.0 * weight)
                q[:, j : j + 6] += weight[:, None] * delta
        if profile in ("loft", "edge"):
            # Lift the wrist as the turning hem approaches the shoulders.
            # Hold this offset during release, then blend back to withdrawal.
            for side, j in ((-1, 0), (1, 7)):
                pose = (-190.0, 298.0, 44.0, 0.40, 0.0, 0.4)
                raised = (-190.0, 313.0, 84.0, 0.43, 0.0, 0.4)
                delta = (placed(raised, side, seed) - placed(pose, side, seed))[:6]
                weight = np.interp(
                    np.arange(len(q)), [385, 399, 418, 430], [0.0, 1.0, 1.0, 0.0]
                )
                weight = weight * weight * (3.0 - 2.0 * weight)
                q[:, j : j + 6] += weight[:, None] * delta
    else:
        for start, side in OPENINGS:
            t = np.arange(len(q)) - start
            j = 0 if side == -1 else 7
            # Approach the existing 15 mm per-jaw relief opening before
            # broadening the gap again as the hand leaves the garment.
            limit = np.interp(t, [-1, 0, 8, 15, 26], [44, 20, 15, 15, 44])
            q[:, j + 6] = np.minimum(q[:, j + 6], limit / 44)
            if profile == "place":
                # Compensate for cloth recoil by extending the drop towards
                # the opposite chest (sleeves) or the shoulders (hem).
                hem = start == 404
                pose = (
                    (-190.0, 298.0, 44.0, 0.4, 0, 0.4)
                    if hem
                    else (162.0, 60.0, 50.0, 0.68, 0, 0.4)
                )
                offset = [0, 20, 0, 0, 0, 0] if hem else [15, 0, 0, 0, 0, 0]
                extended = tuple(np.array(pose) + offset)
                delta = (placed(extended, side, seed) - placed(pose, side, seed))[:6]
                weight = np.interp(t, [-15, -3, 10, 22], [0.0, 1.0, 1.0, 0.0])
                weight = weight * weight * (3.0 - 2.0 * weight)
                q[:, j : j + 6] += weight[:, None] * delta
    for arm in np.split(q, 2, axis=1):
        if (
            not np.isfinite(arm).all()
            or np.any(arm[:, :6] < X5_MIN)
            or np.any(arm[:, :6] > X5_MAX)
            or np.any((arm[:, 6] < 0) | (arm[:, 6] > 1))
            or np.any(
                np.abs(np.diff(arm, axis=0)) * 25
                > np.r_[X5_SPEED, 0.15 / 0.044] + 1e-10
            )
        ):
            raise ValueError("Plan exceeds the X5 target envelope")
    return phase, q


def write(out, seed, profile):
    phase, q = transfer(seed, profile)
    folder = out / profile / "plans" / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    header = ["phase"] + [
        s + "_" + k
        for s in ("left", "right")
        for k in ("q1", "q2", "q3", "q4", "q5", "q6", "open")
    ]
    with (folder / "fold.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([p, *a] for p, a in zip(phase, q, strict=True))
    np.save(folder / "fold.npy", q)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=PROFILES, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 7)))
    args = p.parse_args()
    for seed in args.seeds:
        write(args.out, seed, args.profile)
