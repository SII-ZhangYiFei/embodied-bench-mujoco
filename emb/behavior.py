"""BEHAVIOR challenge data inspection and an explicitly reduced R1Pro rigid-body task."""

import argparse
import csv
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from functools import cache
from pathlib import Path
from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np
import yaml
from bddl.parsing import scan_tokens

from . import CACHE
from .base import Env
from .control import validate
from .r1_appearance import bind
from .x5 import vec

ROOT = CACHE / "behavior-source"
DATA = ROOT / "datasets"
CHALLENGE = DATA / "2026-challenge-task-instances"
R1 = DATA / "omnigibson-robot-assets/models/r1pro"
BDDL = ROOT / "bddl3/bddl"
TASK = "picking_up_trash"


def geometry_root():
    """Legacy template adapter accepts independently licensed geometry metadata."""
    root = os.environ.get("EMB_GEOMETRY_ROOT")
    if not root:
        raise FileNotFoundError(
            "Use ./run emb bddl TASK for public definitions. Legacy template replay requires EMB_GEOMETRY_ROOT pointing at separately authorized metadata."
        )
    return Path(root).expanduser().resolve()


def problem(name):
    return {
        g[0]: g[1:]
        for g in scan_tokens(
            filename=BDDL / "activity_definitions" / name / "problem0.bddl"
        )
        if isinstance(g, list)
    }


def operators(node):
    if not isinstance(node, list) or not node:
        return
    if isinstance(node[0], str) and not node[0].startswith("?"):
        yield node[0]
    for child in node[1:]:
        yield from operators(child)


def catalog():
    files = list((BDDL / "activity_definitions").glob("*/problem0.bddl"))
    errors = []
    goals = Counter()
    for f in files:
        try:
            g = problem(f.parent.name)[":goal"][0]
            goals.update(operators(g))
        except (IndexError, KeyError, ValueError, TypeError, AttributeError) as exc:
            errors.append([f.parent.name, type(exc).__name__])
    scenes = CHALLENGE / "scenes"
    counts = Counter()
    for f in scenes.rglob("*_state.json"):
        m = re.search(r"_task_(.+)_instances$", f.parent.name)
        if m:
            counts[m[1]] += 1
    tasks = []
    for task in map(
        json.loads, (CHALLENGE / "metadata/task.jsonl").read_text().splitlines()
    ):
        name = task["task_name"]
        tasks.append(
            {
                "name": name,
                "instances": counts[name],
                "goals": sorted(set(operators(problem(name)[":goal"][0]))),
                "runtime": "reduced" if name == TASK else "definition only",
            }
        )
    return {
        "files": len(files),
        "parse_errors": errors,
        "goal_operators": goals,
        "challenge": tasks,
    }


def prepare_robot():
    root = ET.parse(R1 / "urdf/r1pro_original.urdf").getroot()
    add(
        add(root, "mujoco"),
        "compiler",
        strippath="false",
        discardvisual="false",
        fusestatic="false",
        balanceinertia="true",
    )
    for mesh in root.iter("mesh"):
        mesh.set("filename", str(R1 / "urdf" / mesh.get("filename")))
    for joint in root.findall("joint"):
        if joint.get("name").startswith(("steer_motor", "wheel_motor")):
            joint.set("type", "fixed")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    mj.mj_saveLastXML(str(CACHE / "r1pro.xml"), model)


def link_source(source):
    """Initialize a fresh local cache without replacing a previous checkout."""
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    if not ROOT.exists() and not ROOT.is_symlink():
        ROOT.symlink_to(source.resolve(), target_is_directory=True)
    if not ROOT.exists() or not ROOT.samefile(source):
        raise ValueError("Unexpected BEHAVIOR checkout")


def prepare(source):
    if not (source / "datasets/2026-challenge-task-instances").exists():
        raise FileNotFoundError(source)
    link_source(source)
    prepare_robot()
    summary = catalog()
    from .behavior_rigid import tasks

    for row in summary["challenge"]:
        if row["name"] in tasks():
            row["runtime"] = "reduced"
    (CACHE / "behavior.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        summary["files"],
        len(summary["parse_errors"]),
        len(summary["challenge"]),
        sum(t["instances"] for t in summary["challenge"]),
    )


@cache
def assets():
    [template] = (CHALLENGE / "scenes").rglob(
        "*_task_picking_up_trash_0_0_template.json"
    )
    t = json.loads(template.read_text())
    mapping = t["metadata"]["task"]["inst_to_name"]
    info = t["objects_info"]["init_info"]
    paths = sorted(
        template.parent.glob("*_task_picking_up_trash_instances/*_state.json")
    )
    paths = {int(re.search(r"_0_(\d+)_template", p.name)[1]): p for p in paths}
    masses = {}
    with (BDDL / "generated_data/category_mapping.csv").open() as f:
        for r in csv.DictReader(f):
            if r["category"] in ("trash_can", "can_of_soda"):
                masses[r["category"]] = float(r["mass (auto)"])
    result = {}
    for inst, name in mapping.items():
        if not inst.startswith(("ashcan.", "can__of__soda.")):
            continue
        a = info[name]["args"]
        cat = a["category"]
        meta = json.loads(
            (
                geometry_root() / "objects" / cat / a["model"] / "misc/metadata.json"
            ).read_text()
        )
        result[inst] = (
            np.array(meta["bbox_size"]) * a["scale"],
            np.array(meta["base_link_offset"]) * a["scale"],
            masses[cat],
        )
    if len(result) != 4 or set(operators(problem(TASK)[":goal"][0])) != {
        "and",
        "forall",
        "inside",
    }:
        raise ValueError(TASK)
    return result, paths


def robot_scene(reference, appearance="hardware"):
    root = ET.parse(CACHE / "r1pro.xml").getroot()
    add(root, "option", integrator="implicitfast", timestep=".002", cone="elliptic")
    w = root.find("worldbody")
    base = w.find("body")
    for body in w.iter("body"):
        body.set("gravcomp", "1")
    bind(root, R1 / "urdf/meshes", appearance)
    for geom in w.iter("geom"):
        if geom.get("group") != "1":
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
            if "finger" in geom.get("mesh", "") and reference:
                geom.set("friction", ".5 .005 .0001")
    act = add(root, "actuator")
    for name, axis in [("x", "1 0 0"), ("y", "0 1 0"), ("yaw", "0 0 1")]:
        add(
            base,
            "joint",
            name=name,
            type="hinge" if name == "yaw" else "slide",
            axis=axis,
        )
        add(
            act,
            "velocity",
            joint=name,
            kv="120" if name == "yaw" else "500",
            forcerange="-150 150",
        )
    for j in base.findall(".//body/joint"):
        name = j.get("name")
        kp, kd = (
            (1200, 80)
            if name.startswith("torso")
            else (500, 10)
            if "finger" in name
            else (100, 5)
        )
        add(
            act,
            "position",
            joint=name,
            kp=str(kp),
            kv=str(kd),
            ctrlrange=j.get("range"),
            forcerange=j.get("actuatorfrcrange"),
        )
    add(w, "light", pos="4 3 6", dir="0 0 -1")
    add(w, "camera", name="overview", pos="4 3.5 9", fovy="64")
    add(
        base,
        "camera",
        name="baseview",
        pos=".2 0 1.3",
        xyaxes="0 -1 0 .53 0 .85",
        fovy="86",
    )
    mu = ".30" if reference else "1"
    add(
        w,
        "geom",
        type="plane",
        size="12 12 .1",
        rgba=".55 .48 .37 1",
        friction=mu + " .005 .0001",
        group="1",
    )
    return root, w, mu


def scene(reference):
    root, w, mu = robot_scene(reference)
    for name, (size, _, mass) in assets()[0].items():
        b = add(w, "body", name=name)
        add(b, "freejoint", name=name)
        r = min(size[:2]) / 2
        h = size[2] / 2
        props = {"friction": mu + " .005 .0001", "group": "1"}
        if name.startswith("ashcan"):
            add(
                b,
                "geom",
                type="cylinder",
                size=vec([r, 0.003]),
                pos=vec([0, 0, -h + 0.003]),
                mass=str(mass * 0.2),
                rgba=".23 .36 .42 1",
                **props,
            )
            for a in np.arange(16) * np.pi / 8:
                add(
                    b,
                    "geom",
                    type="box",
                    pos=vec([(r - 0.003) * np.cos(a), (r - 0.003) * np.sin(a), 0]),
                    size=vec([0.003, r * 0.20, h]),
                    euler=vec([0, 0, a]),
                    mass=str(mass * 0.05),
                    rgba=".23 .36 .42 1",
                    **props,
                )
        else:
            add(
                b,
                "geom",
                type="cylinder",
                size=vec([r, h]),
                mass=str(0.013 if reference else mass),
                rgba=".86 .18 .1 1",
                **props,
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Behavior(Env):
    cameras = ("overview", "baseview")
    hide_collision = True
    horizon = 3000
    neutral = np.zeros(25)

    def __init__(
        self, task, *, physics="baseline", control=None, hardware_control=False
    ):
        if task != TASK:
            raise NotImplementedError("Only picking_up_trash has a reduced R1Pro scene")
        self.physics = validate(physics)
        self.control = validate(physics if control is None else control)
        self.hardware_control = hardware_control
        if hardware_control:
            self.control = "hardware"
        self.instruction = "Put all three soda cans inside the trash can."
        self.model = scene(self.physics == "reference")
        self.data = mj.MjData(self.model)
        self.items, self.paths = assets()
        self.bin = next(n for n in self.items if n.startswith("ashcan"))
        self.cans = [n for n in self.items if n != self.bin]
        self.changes = (
            [
                {
                    "body": n,
                    "baseline_g": self.items[n][2] * 1000,
                    "reference_g": 13,
                    "basis": "empty aluminium can hypothesis",
                }
                for n in self.cans
            ]
            if self.physics == "reference"
            else []
        )
        self.set_speed()

    def set_speed(self):
        limits = {
            j.get("name"): float(j.find("limit").get("velocity"))
            for j in ET.parse(R1 / "urdf/r1pro_original.urdf").findall("joint")
            if j.find("limit") is not None
        }
        self.speed = np.array([limits[self.model.joint(i).name] for i in range(3, 25)])

        if self.hardware_control:
            from .r1_control import configure

            configure(self.model, self.speed)

    def reset(self, episode=0):
        if episode not in self.paths:
            raise IndexError(episode)
        state = json.loads(self.paths[episode].read_text())
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        poses = state["robot_poses"]
        base = (poses.get("R1Pro") or poses["robot"])[0]
        d.qpos[:3] = [
            *base["position"][:2],
            2 * np.arctan2(base["orientation"][2], base["orientation"][3]),
        ]
        m.body("base_link").pos[2] = base["position"][2]
        initial = yaml.safe_load((R1 / "r1pro.yaml").read_text())[
            "mobile_manipulation"
        ]["tucked_default_joint_pos"]
        d.qpos[3:25] = d.ctrl[3:] = np.r_[
            np.zeros(11), initial[-4:-2], np.zeros(7), initial[-2:]
        ]
        for n, (_, off, _) in self.items.items():
            b = state[n]["root_link"]
            quat = np.roll(b["ori"], 1)
            delta = np.zeros(3)
            # JSON offset is the local bbox centroid (asset_conversion_utils.py:2472).
            # Regression: subtraction pushes the trash bin through the floor by 9 mm.
            mj.mju_rotVecQuat(delta, off, quat)
            if m.body(n).jntnum[0]:
                d.joint(n).qpos[:] = np.r_[np.array(b["pos"]) + delta, quat]
            else:
                m.body(n).pos[:] = np.array(b["pos"]) + delta
                m.body(n).quat[:] = quat
        self.steps = 0
        mj.mj_forward(m, d)
        return self.observe()

    def observe(self):
        return {"qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy()}

    def inside(self, n):
        b = self.data.body(self.bin)
        can = self.data.body(n)
        r = b.xmat.reshape(3, 3).T
        p = r @ (can.xpos - b.xpos)
        a = r @ can.xmat.reshape(3, 3)[:, 2]
        size = self.items[n][0] / 2
        box = self.items[self.bin][0] / 2
        return (
            max(np.linalg.norm(p[:2] + s * size[2] * a[:2]) for s in [-1, 1]) + size[0]
            <= min(box[:2]) - 0.006
            and abs(p[2]) + abs(a[2]) * size[2] + np.linalg.norm(a[:2]) * size[0]
            <= box[2] + 0.001
        )

    def step(self, action):
        a = np.clip(self.action(action), -1, 1)
        d = self.data
        d.ctrl[:3] = a[:3] * [0.3, 0.3, 0.2]
        rates = self.speed if self.control in ("reference", "hardware") else np.ones(22)
        goal = np.clip(
            d.ctrl[3:] + a[3:] * rates * 0.05, *self.model.actuator_ctrlrange[3:].T
        )
        steps = round(0.05 / self.model.opt.timestep)
        if self.hardware_control:
            from .r1_control import advance

            advance(self.model, d, goal, steps)
        else:
            d.ctrl[3:] = goal
            mj.mj_step(self.model, d, nstep=steps)
        mj.mj_forward(self.model, d)
        self.steps += 1
        return self.outcome()

    def outcome(self):
        count = sum(bool(self.inside(n)) for n in self.cans)
        return (
            self.observe(),
            float(count == 3),
            count == 3,
            self.steps >= self.horizon,
            {"success": count == 3, "inside": count, "reduced_scene": True},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
