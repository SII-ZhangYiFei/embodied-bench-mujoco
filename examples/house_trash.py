"""Known-map mobile manipulation in the reconstructed challenge house, episode zero."""

import argparse
import json
from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco as mj
import numpy as np

from emb.bddl_scene import BDDLScene
from emb.trash_can import PROFILES, configure
from emb.trash_house import collision_boxes, layout
from emb.x5 import vec
from examples.trash import ABOVE, BIN, CARRY, DT, LOW, OPEN, TASK, Trial
from physics.trash_sensitivity import final_geometry


def cylinder_inside(e, name):
    geom = final_geometry(e, name)
    return min(v for k, v in geom.items() if k.endswith("_margin_mm")) >= -0.1


ROOT = Path("artifacts/house")


class HouseScene(BDDLScene):
    horizon = 8000

    def __init__(self, profile, scene, *, hardware_control=False, benchmark=False):
        super().__init__(
            TASK,
            physics="reference",
            r1_fingers="split",
            hardware_control=hardware_control,
            benchmark=benchmark,
        )
        self.profile = profile
        self.house = scene

    def edit_scene(self, root):
        w = root.find("worldbody")
        scene = self.house
        names = [n for n in self.specs if n.startswith("can__")]
        for n, p, yaw in zip(
            [BIN, *names],
            [scene["bin"], *scene["cans"]],
            [scene["bin_yaw"], *scene["can_yaws"]],
            strict=True,
        ):
            body = w.find(f"body[@name='{n}']")
            body.attrib.update(pos=vec(p), euler=vec([0, 0, yaw]))
        for b in list(w.findall("body")):
            if b.get("name", "").startswith("floor."):
                b.find("geom").set("rgba", "0 0 0 0")

        for i, obstacle in enumerate(scene["obstacles"]):
            for j, o in enumerate(collision_boxes(obstacle)):
                SubElement(
                    w,
                    "geom",
                    name=f"room_{i}_{j}",
                    type="box",
                    pos=vec(o["pos"]),
                    size=vec(np.array(o["size"]) / 2),
                    euler=vec([0, 0, o["yaw"]]),
                    rgba=".62 .52 .4 1",
                    group="1",
                    friction=".5 .005 .0001",
                )

        configure(root, self.profile, solref=0.002)
        for panel in w.find(f"body[@name='{BIN}']").findall("geom"):
            panel.set("solref", ".002 1")
            panel.attrib.update(condim="6", friction=".30 .005 .00035")
        root.find("option").attrib.update(impratio="10", timestep=".001")

    def reset(self, episode=0):
        if episode != 0:
            raise ValueError("Route requires instance zero")
        super().reset(episode)
        for item in self.changes:
            b = self.model.body(item["body"])
            item.update(
                reference_g=1000 * self.model.body_subtreemass[b.id],
                basis=f"house can profile {self.profile}",
            )
        self.data.qpos[:3] = self.house["base"]
        self.model.camera("overview").pos[:] = [4.6, 4.0, 10.0]
        mj.mj_forward(self.model, self.data)
        return self.observe()


def make_env(profile, *, hardware_control=False, benchmark=False):

    return HouseScene(
        profile, layout(0), hardware_control=hardware_control, benchmark=benchmark
    )


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


class HouseTrial(Trial):
    def __init__(self, e, pinch=0.027):
        self.pinch = pinch
        self.hits = set()
        super().__init__(e)

    def record(self, phase, info):
        super().record(phase, info)
        self.rows[-1]["contained"] = [cylinder_inside(self.e, n) for n in self.cans]
        m, d = self.e.model, self.e.data
        if d.ncon:
            for g in np.unique(d.contact.geom):
                name = m.geom(g).name
                if name.startswith("room_") and name not in self.hits:
                    self.hits.add(name)
                    print(
                        "TOUCH",
                        round(d.time, 2),
                        phase,
                        self.e.house["obstacles"][int(name.split("_")[1])],
                        flush=True,
                    )

    def move_pose(self, phase, pose, target, jaw, right, seconds=0.0):
        e = self.e
        d = e.data
        p0 = d.qpos[:3].copy()
        delta = np.asarray(target) - p0
        start = d.ctrl.copy()
        end = np.zeros_like(start)
        end[3:6] = pose[:3]
        j, other = (16, 7) if right else (7, 16)
        end[[j, j + 3, j + 5]] = pose[3:]
        end[j + 7 : j + 9] = jaw
        if any(pose):
            end[[other, other + 3, other + 5]] = [
                pose[3] + 0.32,
                pose[4] - 0.55,
                min(0.96, pose[5] + 0.16),
            ]
            end[other + 1] = 0.23 if right else -0.23
            end[other + 7 : other + 9] = 0.012
        ramp = 0.8
        drive = seconds == 0.0
        if drive:
            seconds = (
                max(ramp, np.linalg.norm(delta[:2]) / 0.28, abs(delta[2]) / 0.18) + ramp
            )
        steps = int(np.ceil(seconds / DT))
        total = steps * DT
        for i in range(1, steps + 1):
            t = i * DT
            u = i / steps
            a = u * u * (3 - 2 * u)
            f = a
            slope = 6 * u * (1 - u) / total
            if drive:
                s = min(t, total - t)
                v = 1 / (total - ramp)
                f = (s * s / (2 * ramp) if s < ramp else s - ramp / 2) * v
                if t > total / 2:
                    f = 1 - f
                slope = min(1, s / ramp) * v
            vel = (p0 + f * delta - d.qpos[:3]) / DT + 0.12 * delta * slope
            action = np.clip(
                np.r_[
                    vel / [0.3, 0.3, 0.2],
                    (start + a * (end - start) - d.ctrl)[3:] / e.speed / DT,
                ],
                -1,
                1,
            )
            self.actions.append(action)
            _, _, _, trunc, info = e.step(action)
            if trunc:
                raise RuntimeError("Horizon")
            self.record(phase, info)
        print(
            round(d.time, 2),
            phase,
            d.qpos[:3].round(3),
            np.array([d.body(n).xpos for n in self.cans]).round(3).ravel(),
            self.rows[-1]["inside"],
            flush=True,
        )

    def run(self):
        scene = self.e.house
        for num, origin in enumerate(scene["cans"], 1):
            right = False
            offset = np.array([0.72, -0.252 if right else 0.252])
            angle = (1.20, 1.10, 0.15)[num - 1]
            pick = np.r_[origin[:2] - rotation(angle) @ offset, angle]
            drop_xy = (
                scene["bin"][:2]
                + rotation(scene["bin_yaw"])
                @ [(-0.077, -0.07), (0.078, -0.05), (0.0, 0.078)][num - 1]
            )
            drop_angle = -1.83
            drop = np.r_[drop_xy - rotation(drop_angle) @ offset, drop_angle]

            def go(phase, pose, jaw, seconds=0.0, point=pick, *, num=num, right=right):
                self.move_pose(f"{phase}_{num}", pose, point, jaw, right, seconds)

            idle = [0.0] * 6
            if num == 1:
                go("approach", idle, 0.0, point=[5.36, 3.05, angle])
            elif num == 3:
                go("approach", idle, 0.0, point=[4.9, 3.1, angle])
            go("approach", idle, 0.0)
            go("approach", ABOVE, OPEN, 2.6)
            go("approach", ABOVE, OPEN, 0.8)
            go("approach", LOW, OPEN, 1.3)
            go("approach", LOW, OPEN, 0.6)
            go("grasp", LOW, self.pinch, 0.5)
            go("grasp", LOW, self.pinch, 0.5)
            go("lift", ABOVE, self.pinch, 1.2)
            go("lift", CARRY, self.pinch, 2.0)
            if num != 2:
                go("carry", CARRY, self.pinch, point=[5.15, 3.21, 0.24])
            go("carry", CARRY, self.pinch, point=[3.03, 3.19, -0.72])
            go("carry", CARRY, self.pinch, point=drop)
            go("carry", CARRY, self.pinch, 0.7, drop)
            go("release", CARRY, OPEN, 0.5, drop)
            go("release", CARRY, OPEN, 0.8, drop)
            go("return", idle, 0.0, 2.6, drop)
        self.move_pose("settle", idle, drop, 0.0, right, 2.0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=PROFILES)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument(
        "--pinch",
        type=float,
        help="Per-finger closing setpoint in m (legacy 0.027, hardware 0)",
    )
    p.add_argument("--hardware-control", action="store_true")
    args = p.parse_args()
    if args.pinch is None:
        args.pinch = 0.0 if args.hardware_control else 0.027
    if not 0 <= args.pinch <= 0.05:
        p.error("pinch outside joint travel")
    if args.hardware_control and args.out == ROOT:
        args.out = ROOT / "hardware"
    with make_env(args.profile, hardware_control=args.hardware_control) as e:
        e.reset()
        out = args.out / args.profile
        out.mkdir(exist_ok=True, parents=True)
        if args.profile == "empty":
            (args.out / "layout.json").write_text(json.dumps(e.house, indent=2))
        t = HouseTrial(e, args.pinch)
        t.run()
        t.save(out)


if __name__ == "__main__":
    main()
