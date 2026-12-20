"""Scripted floor pickup with R1 Pro in the independent picking_up_trash scene."""

import argparse
from pathlib import Path

import numpy as np

from emb.bddl_scene import BDDLScene

TASK = "picking_up_trash"
BIN = "ashcan.n.01_1"
# Planar inverse kinematics, torso pitch joints followed by arm joints 1,4,6.
# In these poses the palm is vertical and 720 mm ahead of the base.
LOW = (1.45968, -1.47862, -1.17012, -0.92917, -0.65351, 0.43151)
ABOVE = (1.2937, -1.48481, -1.07857, -0.92107, -0.58161, 0.61522)
CARRY = (0.88199, -1.25961, -0.70732, -1.26113, -0.10576, 1.0372)
OPEN = 0.049
PINCH = 0.027
DT = 0.05


class Trial:
    def __init__(self, e):
        self.e = e
        self.cans = [n for n in e.specs if n.startswith("can__")]
        self.rows = []
        self.actions = []
        self.record("approach_1", e.outcome()[-1])

    def record(self, phase, info):
        e = self.e
        d = e.data
        inside = [e.test("inside", n, BIN) for n in self.cans]
        if (
            not info["scored"]
            or info["success"] != all(inside)
            or d.warning.number.any()
            or not np.isfinite(d.qpos).all()
        ):
            raise RuntimeError(info)
        self.rows.append(
            {
                "phase": phase,
                "inside": inside,
                "success": info["success"],
                "time": d.time,
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "ctrl": d.ctrl.copy(),
            }
        )

    def move(self, phase, target, xy, jaw, seconds=0.0, right=False):
        e = self.e
        d = e.data
        xy = np.asarray(xy)
        start = d.ctrl.copy()
        end = np.zeros_like(start)
        end[3:6] = target[:3]
        j = 16 if right else 7
        other = 7 if right else 16
        end[[j, j + 3, j + 5]] = target[3:]
        end[j + 7 : j + 9] = jaw
        if any(target):
            end[[other, other + 3, other + 5]] = [
                target[3] + 0.32,
                target[4] - 0.55,
                target[5] + 0.16,
            ]
            end[other + 5] = min(0.96, end[other + 5])
            end[other + 1] = 0.23 if right else -0.23
            end[other + 7 : other + 9] = 0.012
        p0 = d.qpos[:2].copy()
        distance = np.linalg.norm(xy - p0)
        ramp = 0.85
        drive = seconds == 0
        n = (
            int(np.ceil((distance / 0.28 + ramp) / DT))
            if drive
            else round(seconds / DT)
        )
        total = n * DT
        for i in range(1, n + 1):
            t = i * DT
            u = i / n
            a = 3 * u * u - 2 * u**3
            f = a
            slope = (6 * u - 6 * u * u) / total
            if drive:
                s = min(t, total - t)
                v = 1 / (total - ramp)
                f = (s * s / (2 * ramp) if s < ramp else s - ramp / 2) * v
                if t > total / 2:
                    f = 1 - f
                slope = min(1, s / ramp) * v
            p = p0 + f * (xy - p0)
            velocity = (p - d.qpos[:2]) / DT + 0.12 * (xy - p0) * slope
            action = np.clip(
                np.r_[
                    velocity / 0.3,
                    -d.qpos[2] * 30,
                    (start + a * (end - start) - d.ctrl)[3:] / e.speed / DT,
                ],
                -1,
                1,
            )
            self.actions.append(action)
            _, _, _, trunc, info = e.step(action)
            if trunc:
                raise RuntimeError("horizon reached")
            self.record(phase, info)
        print(
            round(d.time, 2),
            phase,
            d.qpos[:2].round(2),
            np.array([d.body(n).xpos for n in self.cans]).round(3).ravel(),
            self.rows[-1]["inside"],
            flush=True,
        )

    def run(self):
        d = self.e.data
        origins = [d.body(n).xpos[:2].copy() for n in self.cans]
        bin_xy = d.body(BIN).xpos[:2].copy()
        for num, origin in enumerate(origins, 1):
            right = num == 3
            offset = np.array([0.72, -0.252 if right else 0.252])
            pick = origin - offset
            drop = bin_xy - offset + [(num - 2) * 0.095, 0]

            def go(label, pose, jaw, duration=0.0, point=pick, *, num=num, right=right):
                self.move(f"{label}_{num}", pose, point, jaw, duration, right)

            # Approach the remaining cans from outside the row. A direct
            # return from the bin would run the wheeled base into them.
            if num == 1:
                go("approach", ABOVE, OPEN, 2.4)
            else:
                go("return", CARRY, OPEN, point=pick + [0.0, 0.82 if right else -0.87])
                go("return", CARRY, OPEN, point=pick)
                go("approach", ABOVE, OPEN, 2.0)
            go("approach", ABOVE, OPEN, 0.9)
            go("approach", LOW, OPEN, 1.3)
            go("approach", LOW, OPEN, 0.6)
            go("grasp", LOW, PINCH, 0.4)
            go("grasp", LOW, PINCH, 0.5)
            go("lift", ABOVE, PINCH, 1.2)
            go("lift", CARRY, PINCH, 2.0)
            if num == 1:
                go("carry", CARRY, PINCH, point=pick + [1.75, -0.36])
            go("carry", CARRY, PINCH, point=drop)
            go("carry", CARRY, PINCH, 0.7, drop)
            go("release", CARRY, OPEN, 0.4, drop)
            go("release", CARRY, OPEN, 0.7, drop)
        self.move("stand", [0.0] * 6, drop, 0.0, 2.6, True)
        self.move("settle", [0.0] * 6, drop, 0.0, 1.5, True)

    def save(self, out):
        out.mkdir(exist_ok=True, parents=True)
        arrays = {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]}
        np.savez_compressed(
            out / "trace.npz", **arrays, episode=0, actions=np.array(self.actions)
        )
        np.save(out / "actions.npy", self.actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/trash"))
    args = parser.parse_args()
    with BDDLScene(TASK, physics="reference", r1_fingers="split") as e:
        e.reset(0)
        planner = Trial(e)
        planner.run()
        planner.save(args.out)


if __name__ == "__main__":
    main()
