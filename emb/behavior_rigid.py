"""Reduced spatial BDDL tasks with oriented bounds, open receptacles and R1Pro."""

import csv
import json
import re
import xml.etree.ElementTree as ET
from functools import cache
from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from .behavior import (
    BDDL,
    CHALLENGE,
    TASK,
    Behavior,
    geometry_root,
    operators,
    problem,
    robot_scene,
)
from .control import validate
from .x5 import vec

SPATIAL = {
    "and",
    "or",
    "not",
    "exists",
    "forall",
    "touching",
    "inside",
    "ontop",
    "nextto",
    "under",
}


@cache
def tasks():
    return [
        d["task_name"]
        for d in map(
            json.loads, (CHALLENGE / "metadata/task.jsonl").read_text().splitlines()
        )
        if set(operators(problem(d["task_name"])[":goal"][0])) <= SPATIAL
    ]


@cache
def templates():
    return {
        p.name.split("_task_", 1)[1].removesuffix("_0_0_template.json"): p
        for p in (CHALLENGE / "scenes").rglob("*_task_*_0_0_template.json")
    }


@cache
def mass_table():
    with (BDDL / "generated_data/category_mapping.csv").open() as f:
        return {
            r["category"]: float(r["mass (auto)"].replace(",", ""))
            for r in csv.DictReader(f)
            if re.fullmatch(r"[0-9.,]+", r["mass (auto)"] or "")
        }


def quantified(goal, names, atom, bindings=None):
    """Evaluate a closed spatial formula. Unsupported operators must fail loudly."""
    op, *args = goal
    binds = {} if bindings is None else bindings
    if op in ("and", "or"):
        test = all if op == "and" else any
        return test(quantified(a, names, atom, binds) for a in args)
    if op == "not":
        return not quantified(args[0], names, atom, binds)
    if op in ("forall", "exists"):
        (var, _, category), expr = args
        choices = [n for n in names if n.rsplit("_", 1)[0] == category]
        if not choices:
            raise ValueError("empty BDDL variable domain: " + category)
        test = all if op == "forall" else any
        return test(quantified(expr, names, atom, {**binds, var: n}) for n in choices)
    if op not in SPATIAL or len(args) != 2:
        raise ValueError(goal)
    return bool(atom(op, *(binds.get(n, n.lstrip("?")) for n in args)))


@cache
def room_mask(scene):
    import cv2

    layout = geometry_root() / "scenes" / scene / "layout"
    sem = cv2.imread(str(layout / "floor_semseg_0.png"), cv2.IMREAD_GRAYSCALE)
    if sem is None:
        raise FileNotFoundError(layout)
    categories = (
        (geometry_root() / "metadata/room_categories.txt").read_text().splitlines()
    )
    return sem[::10, ::10].copy(), categories


PAPER_TASKS = ("sorting_bottles_cans_and_paper", "tidying_living_room")


def paper_mode(name, cloth):
    if cloth not in ("auto", "flex", "panels"):
        raise ValueError("Expected auto, flex or panels")
    if cloth == "flex" and name not in PAPER_TASKS:
        raise ValueError("No newspaper in this task")
    return "flex" if name in PAPER_TASKS and cloth != "panels" else "panels"


def newspaper(frame, key, size, mass, mu):
    """The static source pose is a coordinate frame only, with no pins or geoms."""
    radius = min(0.004, size[2] / 2, 0.1 * min(size[:2]))
    nx, ny = np.clip(np.ceil(size[:2] / 0.028).astype(int) + 1, 3, 20)
    sheet = add(
        frame,
        "flexcomp",
        name=key,
        type="grid",
        dim="2",
        count=f"{nx} {ny} 1",
        spacing=vec([*(size[:2] - 2 * radius) / [nx - 1, ny - 1], 0.02]),
        group="1",
        mass=str(mass),
        radius=str(radius),
        rgba=".82 .79 .7 1",
    )
    add(
        sheet,
        "contact",
        selfcollide="auto",
        priority="1",
        friction=mu + " .005 .0001",
        solref=".001 1",
    )
    add(sheet, "edge", equality="true", solref=".001 1", solimp=".995 .9999 .001")
    add(
        sheet,
        "elasticity",
        young="800000",
        poisson=".25",
        thickness=".001",
        damping=".002",
        elastic2d="bend",
    )


def spatial_scene(name, reference, *, cloth="auto"):
    flex = paper_mode(name, cloth) == "flex"
    f = templates()[name]
    meta = json.loads(f.read_text())
    inst = f.parent / (f.name.removesuffix("_0_0_template.json") + "_instances")
    files = sorted(
        inst.glob("*_state.json"),
        key=lambda p: int(re.search(r"_0_(\d+)_template", p.name)[1]),
    )
    if len(files) != 300:
        raise ValueError(name)
    mapping = meta["metadata"]["task"]["inst_to_name"]
    info = meta["objects_info"]["init_info"]
    root, world, mu = robot_scene(reference)
    goal = problem(name)[":goal"][0]
    items = {}
    omitted = []
    for key, id_ in mapping.items():
        if key.startswith("agent."):
            continue
        if id_ not in info:
            omitted.append(key)
            continue
        obj = info[id_]["args"]
        category = obj["category"]
        src = (
            geometry_root() / "objects" / category / obj["model"] / "misc/metadata.json"
        )
        data = json.loads(src.read_text())
        scale = np.asarray(obj.get("scale") or [1] * 3)
        size = np.maximum(np.array(data["bbox_size"]) * scale, 0.001)
        off = np.array(data["base_link_offset"]) * scale
        fixed = obj.get("fixed_base", False) or category in ("walls", "floors")
        mass = mass_table().get(category)
        if mass is None or mass <= 0:
            mass = max(0.005, float(size.prod() * 300))
        items[key] = (size, off, mass)
        b = add(world, "body", name=key)
        if flex and category == "newspaper":
            root.find("option").attrib.update(integrator="discrete", timestep=".0005")
            newspaper(b, key, size, mass, mu)
            continue
        if not fixed:
            add(b, "freejoint", name=key)
        if category == "floors":
            continue
        color = (
            ".55 .43 .31 1"
            if fixed
            else (".9 .42 .10 1", ".25 .58 .82 1", ".65 .82 .24 1")[len(items) % 3]
        )

        def box(half, center, weight, b=b, color=color, mass=mass):
            add(
                b,
                "geom",
                type="box",
                size=vec(half),
                pos=vec(center),
                rgba=color,
                group="1",
                mass=str(mass * weight),
                friction=mu + " .005 .0001",
            )

        x, y, z = size / 2
        container = any(
            token in category
            for token in (
                "container",
                "basket",
                "bin",
                "bowl",
                "drawer",
                "cabinet",
                "refrigerator",
                "bucket",
                "sink",
                "box",
                "vase",
                "cup",
                "bag",
                "shelf",
            )
        ) and not category.startswith(("box_of_", "bag_of_"))
        if fixed and category == "tree":
            # The canopy's full bounding box is not solid at ground level.
            r = min(0.16, 0.12 * min(x, y))
            add(
                b,
                "geom",
                type="cylinder",
                size=vec([r, z]),
                rgba=".32 .2 .11 1",
                group="1",
                friction=mu + " .005 .0001",
            )
            add(
                b,
                "geom",
                type="ellipsoid",
                size=vec([x, y, 0.42 * z]),
                pos=vec([0, 0, 0.58 * z]),
                rgba=".16 .4 .14 1",
                contype="0",
                conaffinity="0",
                mass="0",
                group="1",
            )
        elif fixed and category == "desk":
            t = min(0.025, z * 0.12)
            box([x, y, t], [0, 0, z - t], 0.6)
            r = min(0.026, 0.09 * x, 0.09 * y)
            for i in (-1, 1):
                for j in (-1, 1):
                    box([r, r, z - t], [i * (x - 2 * r), j * (y - 2 * r), -t], 0.1)
        elif fixed and category in ("bookcase", "shelf", "fridge"):
            # Open front and back. Keep both sides and two horizontal panels.
            t = min(0.009, 0.1 * min(x, y, z))
            lateral = int(y > x)
            for sign in (-1, 1):
                half = [x, y, z - t * 2]
                half[lateral] = t
                pos = [0.0, 0.0, 0.0]
                pos[lateral] = sign * ([x, y][lateral] - t)
                box(half, pos, 0.25)
                box([x, y, t], [0, 0, sign * (z - t)], 0.25)
        elif container:
            t = min(0.004, x * 0.12, y * 0.12, z * 0.12)
            box([x, y, t], [0, 0, -z + t], 0.2)
            for sign in (-1, 1):
                box([t, y, z - t], [sign * (x - t), 0, t], 0.2)
                box([x - 2 * t, t, z - t], [0, sign * (y - t), t], 0.2)
        else:
            box([x, y, z], [0, 0, 0], 1)
    return (
        mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")),
        items,
        dict(enumerate(files)),
        goal,
        omitted,
    )


class SpatialBehavior(Behavior):
    def __init__(
        self,
        task,
        *,
        control=None,
        physics="baseline",
        cloth="auto",
        hardware_control=False,
    ):
        if task not in tasks() or task == TASK:
            raise ValueError(task)
        self.cloth = paper_mode(task, cloth)
        self.physics = validate(physics)
        self.control = validate(physics if control is None else control)
        self.hardware_control = hardware_control
        if hardware_control:
            self.control = "hardware"
        self.instruction = task.replace("_", " ")
        self.scene_id = templates()[task].parent.parent.name
        self.rooms = {x[1]: x[2] for x in problem(task)[":init"] if x[0] == "inroom"}
        self.model, self.items, self.paths, self.goal, self.omitted = spatial_scene(
            task, self.physics == "reference", cloth=self.cloth
        )
        self.data = mj.MjData(self.model)
        self.changes = []
        self.set_speed()

    def reset(self, episode=0):
        obs = super().reset(episode)
        self.episode = episode
        points = np.stack([self.data.body(n).xpos for n in self.items])
        self.model.camera("overview").pos[:] = [
            *points[:, :2].mean(0),
            max(4.0, float(np.ptp(points[:, :2], axis=0).max() * 1.6 + 2)),
        ]
        mj.mj_forward(self.model, self.data)
        return obs

    def atom(self, op, a, b):
        def bounds(n):
            ob = self.data.body(n)
            return ob.xpos, ob.xmat.reshape(3, 3), self.items[n][0] / 2

        pa, ra, ha = bounds(a)
        pb, rb, hb = bounds(b)
        if self.model.nflex:
            from .bddl_fabric import flex_id, object_id, pair, points

            m, d = self.model, self.data
            if op == "touching" and not b.startswith("floor."):
                ids = {object_id(m, a), object_id(m, b)}
                return any(
                    set(pair(m, c)) == ids and c.dist <= 0.001 for c in d.contact
                )
            i = flex_id(m, a)
            if i >= 0:
                # Project the deformed newspaper into the target frame. Preserve
                # the original 5 mm containment and 25 mm surface tolerances.
                pts = (points(m, d, i) - pb) @ rb
                lo, hi = (
                    pts.min(axis=0) - m.flex_radius[i],
                    pts.max(axis=0) + m.flex_radius[i],
                )
                if op == "inside":
                    return np.all(np.maximum(abs(lo), abs(hi)) <= hb + 0.005)
                if op == "ontop" and not b.startswith(("floor.", "lawn.")):
                    return (
                        np.all(abs(pts.mean(axis=0)[:2]) <= hb[:2] + 0.01)
                        and abs(lo[2] - hb[2]) <= 0.025
                    )
                pa, ra, ha = pb + rb @ ((hi + lo) / 2), rb, (hi - lo) / 2
        local = rb.T @ (pa - pb)
        extent = np.abs(rb.T @ ra) @ ha
        gaps = abs(local) - extent - hb
        if op == "inside":
            return np.all(abs(local) + extent <= hb + 0.005)
        if op == "ontop" and b in self.rooms and b.startswith(("floor.", "lawn.")):
            mask, categories = room_mask(self.scene_id)
            row, col = (pa[:2][::-1] / 0.1 + np.asarray(mask.shape) / 2).astype(int)
            if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
                return False
            sem = int(mask[row, col])
            if sem <= 0 or categories[sem - 1] != self.rooms[b]:
                return False
        if op == "ontop":
            return (
                np.all(abs(local[:2]) <= hb[:2] + 0.01)
                and abs(local[2] - hb[2] - extent[2]) <= 0.025
            )
        if op == "under":
            return np.all(gaps[:2] <= 0) and local[2] + extent[2] <= -hb[2] + 0.01
        if op == "nextto":
            return np.linalg.norm(np.maximum(gaps, 0)) <= 0.12
        if op == "touching":
            if b.startswith("floor."):
                return self.atom("ontop", a, b)
            ids = {self.model.body(a).id, self.model.body(b).id}
            return any(
                set(self.model.geom_bodyid[c.geom]) == ids and c.dist <= 0.001
                for c in self.data.contact
            )
        raise ValueError(op)

    def outcome(self):
        ok = quantified(self.goal, self.items, self.atom)
        return (
            self.observe(),
            float(ok),
            ok,
            self.steps >= self.horizon,
            {
                "success": ok,
                "reduced_scene": True,
                "omitted": self.omitted,
                "source_state": self.paths[self.episode].name,
            },
        )


def make(task, **kwargs):
    return (Behavior if task == TASK else SpatialBehavior)(task, **kwargs)
