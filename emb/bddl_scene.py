"""Independent R1Pro test scenes built only from public BDDL and robot assets."""

import csv
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import cache
from xml.etree.ElementTree import SubElement as add

import mujoco as mj
import numpy as np

from . import (
    bddl_cloth,
    bddl_fixture,
    bddl_kitchen,
    bddl_layout,
    bddl_process,
    bddl_products,
    cleaning,
)
from .behavior import BDDL, Behavior, problem, robot_scene
from .control import validate
from .formula import RELATIONS, STATES, atoms, evaluate, objects, referenced
from .x5 import vec

# Independent envelopes, in metres, for freestanding furniture, vehicles and
# slabs. Do not use a generic tabletop thickness for the entire object.
FREESTANDING = {
    "pickup": (5.0, 1.86, 0.91),
    "kayak": (3.25, 0.78, 0.34),
    "pool_table": (2.54, 1.4, 0.79),
    "console_table": (1.2, 0.42, 0.78),
    "booth": (1.5, 0.75, 0.85),
    "bench": (1.55, 0.52, 0.46),
    "serving_cart": (0.78, 0.45, 0.82),
    "paving_stone": (0.45, 0.45, 0.05),
}
REFERENCE_KG = {
    "can__of__soda": (0.013, "empty can assumption"),
    "chair": (5.0, "Habitat Jerry chair analogue"),
    "paving_stone": (23.0, "Marshalls 450 x 450 x 50 mm concrete flag analogue"),
}

GROUND = {"floor", "driveway", "lawn", "sidewalk", "street", "ground"}
SIZES = {
    "rag": (0.135, 0.09, 0.014),
    "towel": (0.23, 0.16, 0.02),
    "dishtowel": (0.2, 0.14, 0.018),
    "scrub_brush": (0.11, 0.052, 0.044),
    "sponge": (0.115, 0.072, 0.035),
    "can__of__soda": (0.066, 0.066, 0.122),
    "apple": (0.078, 0.078, 0.078),
    "banana": (0.175, 0.045, 0.042),
    "plate": (0.24, 0.24, 0.02),
    "bowl": (0.17, 0.17, 0.08),
    "cup": (0.085, 0.085, 0.11),
    "mug": (0.096, 0.096, 0.105),
    "ashcan": (0.38, 0.38, 0.52),
    "sink": (0.62, 0.46, 0.43),
    "bed": (1.6, 2.0, 0.55),
    "sofa": (1.8, 0.83, 0.78),
    "chair": (0.45, 0.48, 0.47),
    "desk": (1.14, 0.72, 0.74),
    "chopping_board": (0.4, 0.26, 0.025),
    "laptop": (0.32, 0.23, 0.025),
    "knife": (0.26, 0.035, 0.015),
    "fork": (0.18, 0.023, 0.012),
    "electric_refrigerator": (0.76, 0.72, 1.75),
    "cabinet": (0.84, 0.56, 0.9),
    "shelf": (1.0, 0.42, 1.2),
    "basket": (0.38, 0.32, 0.25),
    "carton__of__milk": (0.08, 0.08, 0.235),
    "trash_can": (0.38, 0.38, 0.52),
}


@cache
def names():
    return sorted(
        p.parent.name for p in (BDDL / "activity_definitions").glob("*/problem0.bddl")
    )


@cache
def weights():
    result = defaultdict(list)
    with (BDDL / "generated_data/category_mapping.csv").open() as file:
        for row in csv.DictReader(file):
            try:
                m = float(row["mass (auto)"].replace(",", ""))
            except ValueError:
                continue
            if np.isfinite(m) and m > 0:
                result[row["synset"]].append(m)
    return {k: float(np.median(v)) for k, v in result.items()}


def compile_task(task, *, extra_tools=False):
    if task not in names():
        raise KeyError(task)
    desc = problem(task)
    scope = objects(desc)
    goal = desc[":goal"][0]
    init = list(desc[":init"])
    if extra_tools:
        # Add only missing tools. Keep problem0 and quantified domains intact
        # for the default benchmark; supplemental trials are explicitly marked.
        tools = {
            "cook_beef_and_onions": "carving_knife.n.01",
            "make_beef_and_broccoli": "carving_knife.n.01",
            "make_fried_rice": "carving_knife.n.01",
            "make_stewed_fruit": "stove.n.01",
            "set_up_a_buffet": "stove.n.01",
        }
        if task in tools:
            syn = tools[task]
            n = syn + "_extra"
            room = next(x[2] for x in init if x[0] == "inroom" and "floor." in x[1])
            scope[n] = syn
            if syn == "stove.n.01":
                init.append(["inroom", n, room])
            else:
                surface = next(
                    (s for s, v in scope.items() if v == "countertop.n.01"), None
                )
                if not surface:
                    surface = "countertop.n.01_extra"
                    scope[surface] = "countertop.n.01"
                    init.append(["inroom", surface, room])
                init.append(["ontop", n, surface])
    facts = list(atoms(goal))
    positive = [x for x in init if x[0] != "not"]
    unknown = {a[0] for a in facts} - (RELATIONS | STATES)
    initial_issues = {x[0] for i in init for x in atoms(i)} - {
        "inside",
        "ontop",
        "under",
        "inroom",
        "open",
        "toggled_on",
    }
    excluded = {a[1] for a in positive if a[0] == "future"} | {
        a[2] for a in positive if a[0] in ("filled", "covered", "saturated", "insource")
    }

    substances = bddl_process.materials(scope)
    excluded.update(substances)

    def targets(op):
        return {
            n for a in facts + positive if a[0] == op for n in referenced(a[-1], scope)
        }

    lids = targets("open")
    buttons = targets("toggled_on") | {
        x[1][1] for x in init if x[0] == "not" and x[1][0] == "toggled_on"
    }
    containers = targets("inside") | lids
    tops = targets("ontop")
    rooms = {a[1]: a[2] for a in positive if a[0] == "inroom"}
    specs = {}
    for n, syn in scope.items():
        k = syn.split(".")[0]
        if k == "agent" or n in excluded:
            continue
        fixed = n in rooms
        m = weights().get(syn, 1.0 if fixed else 0.18)
        floor = k in GROUND
        table = (
            k.endswith("table")
            or k in ("countertop", "desk", "checkout", "breakfast_bar")
        ) and fixed
        box = n in containers and not floor
        default = float(np.clip((m / 500) ** (1 / 3), 0.025, 0.65))
        size = np.array(
            SIZES.get(
                k,
                (1.24, 0.72, 0.76)
                if table
                else (0.6, 0.48, 0.72)
                if fixed
                else (0.32, 0.28, 0.21)
                if box
                else (0.3, 0.22, 0.05)
                if n in tops
                else (default, default, default),
            ),
            float,
        )
        if not fixed and not box and k in FREESTANDING:
            size = np.array(FREESTANDING[k])
            table = k in {
                "pool_table",
                "console_table",
                "bench",
                "booth",
                "serving_cart",
            }
        if box:
            size = np.maximum(size, [0.18, 0.16, 0.075])
        if floor:
            size = np.array([2.0, 2.0, 0.01])
        specs[n] = {
            "size": size,
            "mass": m,
            "fixed": fixed or floor,
            "ground": floor,
            "table": table and not box,
            "box": box,
            "button": n in buttons,
            "lid": n in lids,
            "kind": k,
        }
    bddl_fixture.prepare(specs, scope, facts, positive, unknown, initial_issues)
    bddl_layout.prepare(specs, scope, facts, positive, unknown, initial_issues)
    bddl_process.prepare(specs, scope, facts, positive, unknown, initial_issues)

    parent = bddl_layout.supports(specs, positive, initial_issues)
    children = defaultdict(list)
    for a, (_, b) in parent.items():
        children[b].append(a)
    # Group fixtures with the floor in the same symbolic room.
    floors = {rooms[n]: n for n in rooms if n in specs and specs[n]["ground"]}
    for n, r in rooms.items():
        if n not in specs or n in parent or specs[n]["ground"] or r not in floors:
            continue
        parent[n] = ("ontop", floors[r])
        children[floors[r]].append(n)

    for n, d in specs.items():
        d["round"] = (
            d["kind"] in {"kettle", "stockpot", "saucepot", "saucepan", "mug", "cup"}
            and d["box"]
            and not children[n]
            and not d["lid"]
            and d["size"][0] == d["size"][1]
        )
        d["top_support"] = d["box"] and any(
            parent[c][0] == "ontop" for c in children[n]
        )

    def removal(expr, negative=False):
        if expr[0] == "covered":
            return negative
        return all(
            removal(c, (not negative if expr[0] == "not" else negative))
            for c in expr[1:]
            if isinstance(c, list) and c
        )

    dry_only = not any(
        x[0] in ("filled", "insource", "saturated", "future") for x in positive
    )
    patches = (
        cleaning.patches(specs, scope, facts, positive)
        if dry_only and removal(goal)
        else []
    )
    if patches:
        unknown.discard("covered")
        initial_issues.discard("covered")
    missing = [
        n
        for a in facts
        for arg in a[1:]
        for n in referenced(arg, scope)
        if n not in specs
        and not any(n in d.get("outputs", {}) for d in specs.values())
        and not (
            n in substances
            and a[0] in ("real", "covered", "saturated", "filled", "contains")
        )
    ]
    if missing:
        unknown.add("absent entity")
    return (
        specs,
        goal,
        scope,
        parent,
        children,
        positive,
        sorted(unknown),
        sorted(initial_issues),
        patches,
    )


def layout(specs, parent, children, seed):
    rng = np.random.default_rng(seed)
    result = {}

    def arrange(ns, pad):
        if not ns:
            return np.zeros(2), {}
        ns = list(ns)
        if seed:
            rng.shuffle(ns)
        cols = int(np.ceil(np.sqrt(len(ns))))
        rows = (len(ns) + cols - 1) // cols
        widths = np.zeros(cols)
        depths = np.zeros(rows)
        for j, n in enumerate(ns):
            y, x = divmod(j, cols)
            w, h = specs[n]["size"][:2]
            if specs[n].get("reserve"):
                w += 2 * specs[n]["reserve"]
            widths[x] = max(widths[x], w + pad)
            depths[y] = max(depths[y], h + pad)
        xs = widths.cumsum() - 0.5 * (widths + widths.sum())
        ys = depths.cumsum() - 0.5 * (depths + depths.sum())
        return np.array([widths.sum(), depths.sum()]), {
            n: np.array([xs[j % cols], ys[j // cols]]) for j, n in enumerate(ns)
        }

    offsets = {}

    def size(n):
        obj = specs[n]
        s = obj["size"]
        for c in children[n]:
            size(c)
        for op in ("inside", "under", "ontop", "attached", "draped", "overlaid"):
            group = [c for c in children[n] if parent[c][0] == op]
            if op == "ontop":
                for c in group:
                    if specs[c].get("bridge"):
                        x, height = bddl_layout.bridge(specs[c], obj)
                        obj["reserve"] = x + specs[c]["size"][0] / 2
                        offsets[c] = np.array([x, 0])
                        specs[c]["bridge_z"] = height
                group = [c for c in group if not specs[c].get("bridge")]
            if not group:
                continue
            if (
                op == "ontop"
                and len(group) == 1
                and obj["kind"] == "paving_stone"
                and specs[group[0]]["kind"] == "paving_stone"
            ):
                offsets[group[0]] = np.zeros(2)
                continue
            if op == "draped":
                widths = np.array([specs[c]["size"][1] + 0.04 for c in group])
                centers = widths.cumsum() - 0.5 * (widths + widths.sum())
                for c, y in zip(group, centers, strict=True):
                    offsets[c] = np.array([0, y])
                s[1] = max(s[1], widths.sum())
                continue
            if op == "overlaid":
                # A wrap and food can share a tray. Keep the larger side for cloth.
                for c in group:
                    others = [k for k in children[n] if parent[k][0] == "ontop"]
                    if others:
                        old = s[0]
                        s[0] /= 0.43
                        for k in others:
                            offsets[k][0] += (s[0] - old) / 2
                        offsets[c] = np.array([-old / 2, 0])
                        specs[c]["size"][:2] = [s[0] - old - 0.01, s[1]]
                    else:
                        offsets[c] = np.zeros(2)
                continue
            limit, xy = arrange(group, 0.95 if obj["ground"] else 0.04)
            if op == "attached" and len(group) == 1:
                offsets.update(xy)
                continue
            s[:2] = np.maximum(s[:2], limit + 0.035)
            offsets.update(xy)
            if op == "inside":
                s[2] = max(s[2], max(specs[c]["size"][2] for c in group) + 0.035)

    def place(n, xy, z):
        s = specs[n]["size"]
        if specs[n]["ground"]:
            z = -s[2]
        result[n] = np.r_[xy, z + s[2] / 2]
        for c in children[n]:
            op = parent[c][0]
            base = z + (0.009 if op == "inside" else 0 if op == "under" else s[2])
            if specs[c].get("bridge"):
                base = z + specs[c]["bridge_z"] - specs[c]["size"][2] / 2
            place(c, xy + offsets[c], base + 0.0002)

    roots = [n for n in specs if n not in parent]
    for n in roots:
        size(n)
    _, xy = arrange(roots, 1.1)
    for n in roots:
        place(n, xy[n], 0.0)
    if len(result) != len(specs):
        raise ValueError("cyclic supports")
    return result


def assemble(
    specs,
    positions,
    reference,
    patches,
    fingers,
    *,
    objects_only=False,
    flex=False,
    appearance="hardware",
    edit_scene=None,
):
    if objects_only:
        root = ET.Element("mujoco", model="public-bddl-geometry")
        add(root, "compiler", angle="radian")
        add(root, "option", integrator="implicitfast", timestep=".002", cone="elliptic")
        w = add(root, "worldbody")
        mu = ".30" if reference else "1"
        add(
            w,
            "geom",
            type="plane",
            size="0 0 .1",
            rgba=".37 .41 .45 1",
            friction=mu + " .005 .0001",
            group="1",
        )
    else:
        root, w, mu = robot_scene(reference, appearance)
    if flex:
        root.find("option").attrib.update(integrator="discrete", timestep=".0005")
    # Planar velocity joints represent the wheel drives. The three rigid
    # wheel meshes cannot rotate, so they must not drag on the ground plane.
    w.find("geom[@type='plane']").set("contype", "4")
    for g in w.iter("geom"):
        if g.get("contype") == "2" and not g.get("mesh", "").startswith(
            "wheel_motor_link"
        ):
            g.set("conaffinity", "5")
    if fingers == "split":
        from .r1_contact import split

        split(root)
    elif fingers != "hull":
        raise ValueError(fingers)
    add(
        w,
        "light",
        type="directional",
        dir=".3 -.5 -1",
        diffuse=".68 .68 .66",
        ambient=".32 .32 .32",
        castshadow="false",
    )
    changes = []
    for j, (n, d) in enumerate(specs.items()):
        if flex and d.get("cloth"):
            bddl_cloth.build(w, n, positions[n], d, mu)
            continue
        b = add(w, "body", name=n, pos=vec(positions[n]))
        if d.get("pitch"):
            b.set("euler", vec([0, d["pitch"], 0]))
        x, y, z = d["size"] / 2
        mass = d["mass"]
        if reference and d["kind"] in REFERENCE_KG and not d["fixed"]:
            new_mass, basis = REFERENCE_KG[d["kind"]]
            changes.append(
                {
                    "body": n,
                    "baseline_g": mass * 1000,
                    "reference_g": new_mass * 1000,
                    "basis": basis,
                }
            )
            mass = new_mass
        if not d["fixed"]:
            add(b, "freejoint", name=n)
        color = (".86 .40 .11 1", ".16 .55 .74 1", ".60 .71 .25 1", ".63 .25 .45 1")[
            j % 4
        ]
        if d["fixed"]:
            color = ".52 .39 .28 1"

        def panel(s, p, f, b=b, m=mass, c=color):
            add(
                b,
                "geom",
                type="box",
                size=vec(s),
                pos=vec(p),
                rgba=c,
                mass=str(f * m),
                group="1",
                friction=mu + " .005 .0001",
                solref=".006 1",
            )

        if d["ground"]:
            add(
                b,
                "geom",
                type="box",
                size=vec([x, y, z * 1.025]),
                rgba=".68 .62 .53 1" if j % 2 else ".45 .52 .55 1",
                group="1",
                contype="0",
                conaffinity="0",
            )
            continue
        if d.get("repair"):
            bddl_fixture.assemble(root, b, d, panel)
        elif d.get("cloth"):
            bddl_layout.textile(b, d, panel)
        elif bddl_kitchen.shape(b, d, panel, mu) or bddl_layout.furniture(
            b, d, panel, mu, round_bar=flex
        ):
            pass
        elif (
            d["kind"]
            in {
                "can__of__soda",
                "water_glass",
                "water_bottle",
                "mason_jar",
                "salt__shaker",
                "cup",
                "plate",
            }
            and not d["box"]
            and x == y
        ):
            add(
                b,
                "geom",
                type="cylinder",
                size=vec([x, z]),
                rgba=color,
                group="1",
                mass=str(mass),
                friction=mu + " .005 .0001",
                solref=".006 1",
            )
        elif d["kind"] == "pickup" and not d["fixed"]:
            # Locked wheels with the load bed as top support. No driving model.
            radius = 0.32
            panel([x, y, 0.23], [0, 0, z - 0.23], 0.84)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    add(
                        b,
                        "geom",
                        type="cylinder",
                        size=vec([radius, 0.105]),
                        pos=vec([sx * 1.54, sy * (y - 0.105), radius - z]),
                        euler="1.57079632679 0 0",
                        mass=str(0.04 * mass),
                        rgba=".11 .12 .13 1",
                        group="1",
                        friction=mu + " .005 .0001",
                        solref=".006 1",
                    )
        elif d["table"] or (d["kind"] == "chair" and not d["fixed"]):
            panel([x, y, 0.024], [0, 0, z - 0.024], 0.6)
            for sx in [-1, 1]:
                for sy in [-1, 1]:
                    panel(
                        [0.025, 0.025, z - 0.024],
                        [sx * (x - 0.04), sy * (y - 0.04), -0.024],
                        0.1,
                    )
        elif d["box"]:
            t = 0.0045
            panel([x, y, t], [0, 0, -z + t], 0.28)
            for s in [-1, 1]:
                panel([x, t, z - t], [0, s * (y - t), t], 0.18)
                if d["top_support"] and s == -1:
                    panel([x - 2 * t, y - 2 * t, t], [0, 0, z - t], 0.18)
                else:
                    panel([t, y - 2 * t, z - t], [s * (x - t), 0, t], 0.18)
            if d["kind"] == "wine_bottle" and not d["top_support"]:
                # A narrow collar gives the cork a physical rim to seat against.
                hole = 0.009
                for sign in (-1, 1):
                    panel(
                        [(x - hole) / 2, y, t], [sign * (x + hole) / 2, 0, z - t], 0.0
                    )
                    panel(
                        [hole, (y - hole) / 2, t],
                        [0, sign * (y + hole) / 2, z - t],
                        0.0,
                    )
            if d["lid"]:
                lid = add(b, "body", name=n + "_cover", pos=vec([0, y, z + 0.006]))
                add(
                    lid,
                    "joint",
                    name=n + "_lid",
                    axis="-1 0 0",
                    range="0 1.75",
                    frictionloss=str(min(4.0, mass * y * 0.9)),
                    damping=".06",
                )
                panel([x, y, 0.005], [0, -y, 0], 0.08, b=lid, c=".25 .44 .50 1")
        else:
            panel([x, y, z], [0, 0, 0], 1.0)
        bddl_kitchen.detail(b, d)
        if d["button"]:
            key = add(b, "body", name=n + "_key", pos=vec([-x - 0.008, 0, 0]))
            add(
                key,
                "joint",
                name=n + "_switch",
                type="slide",
                axis="1 0 0",
                range="0 .006",
                stiffness="250",
                damping="2",
            )
            panel(
                [0.007, min(0.018, y), min(0.018, z)],
                [0, 0, 0],
                1,
                b=key,
                m=0.015,
                c=".94 .08 .05 1",
            )
    bddl_products.decorate(w, specs)
    bddl_layout.welds(root, specs)
    cleaning.draw(w, patches, specs, positions)
    if edit_scene is not None:
        edit_scene(root)
    if objects_only:
        return root, changes
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), changes


class BDDLScene(Behavior):
    """A public task definition in a generated scene. Unmodelled goals stay unscored."""

    edit_scene = None

    def __init__(
        self,
        task,
        *,
        physics="baseline",
        control=None,
        r1_fingers="hull",
        r1_appearance="hardware",
        cloth="auto",
        extra_tools=False,
        repair_dishwasher=False,
        hardware_control=False,
        benchmark=False,
    ):
        if repair_dishwasher and task != "clean_a_stainless_steel_dishwasher":
            raise ValueError(
                "Local goal repair applies only to the dishwasher cleaning task"
            )
        self.benchmark = benchmark
        if benchmark and task != "picking_up_trash":
            raise ValueError("Strict scoring currently covers picking_up_trash only")
        self.repair_dishwasher = repair_dishwasher
        self.extra_tools = extra_tools
        self.fingers = r1_fingers
        self.appearance = r1_appearance
        self.cloth_selection = cloth
        self.task = task
        self.physics = validate(physics)
        self.control = validate(physics if control is None else control)
        self.hardware_control = hardware_control
        if hardware_control:
            self.control = "hardware"
        self.instruction = task.replace("_", " ")
        self.episode = None

    def render(self, camera="overview", size=256, *, renderer="mujoco", samples=16):
        """Return the current RGB image without advancing the simulation."""
        if renderer == "blender":
            from .blender import render_views

            frames, _ = render_views(
                self, {"view": camera}, size, size, samples=samples
            )
            return frames["view"]
        if renderer != "mujoco":
            raise ValueError(f"Unknown BDDL renderer {renderer}")
        v = self.model.vis.global_
        if size > min(v.offwidth, v.offheight):
            self.close_renderer()
            v.offwidth = max(size, v.offwidth)
            v.offheight = max(size, v.offheight)
        return super().render(camera, size)

    def reset(self, episode=0):
        if episode != self.episode:
            self.close_renderer()
            (
                self.specs,
                self.goal,
                self.scope,
                parent,
                children,
                self.positive,
                self.unsupported,
                self.init_gaps,
                self.patches,
            ) = compile_task(self.task, extra_tools=self.extra_tools)
            self.cloth = bddl_cloth.mode(self.task, self.cloth_selection, self.specs)
            if self.repair_dishwasher:
                if self.goal != [
                    "and",
                    ["not", ["covered", "?rag.n.01_1", "?stain.n.01_1"]],
                ]:
                    raise ValueError(
                        "Unexpected upstream goal, review before using the local repair"
                    )
                self.goal = [
                    "and",
                    ["not", ["covered", "?dishwasher.n.01_1", "?stain.n.01_1"]],
                ]
            positions = layout(self.specs, parent, children, episode)
            bddl_products.reserve(self, positions)
            self.model, self.changes = assemble(
                self.specs,
                positions,
                self.physics == "reference",
                self.patches,
                self.fingers,
                appearance=self.appearance,
                flex=self.cloth == "flex",
                edit_scene=self.edit_scene,
            )
            self.data = mj.MjData(self.model)
            self.set_speed()
            # Start on a clear approach to the nearest task fixture.
            candidates = [
                n
                for n in self.specs
                if not self.specs[n]["ground"]
                and not self.specs[n].get("reserved")
                and (
                    parent.get(n, (None, None))[1] is None
                    or self.specs[parent[n][1]]["ground"]
                )
            ]
            if candidates:
                near = min(
                    candidates,
                    key=lambda n: positions[n][0] - self.specs[n]["size"][0] / 2,
                )
                self.start = positions[near][:2] - [
                    self.specs[near]["size"][0] / 2 + 0.76,
                    0,
                ]
            else:
                self.start = np.array([-0.8, 0])
            points = np.vstack([self.start, *[p[:2] for p in positions.values()]])
            self.model.camera("overview").pos[:] = [
                *((points.min(0) + points.max(0)) / 2),
                max(4.0, np.ptp(points, axis=0).max() * 1.22 + 2),
            ]
            self.episode = episode
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:2] = self.start
        self.switches = {n: False for n, v in self.specs.items() if v["button"]}
        self.pressed = set()
        bddl_fixture.reset(self)
        bddl_layout.reset(self)
        cleaning.reset(self)
        bddl_process.reset(self)
        for a in self.positive:
            if a[0] == "open" and a[1] in self.specs:
                d.joint(a[1] + "_lid").qpos[0] = 1.55
            if a[0] == "toggled_on" and a[1] in self.switches:
                self.switches[a[1]] = True
        self.steps = 0
        if self.benchmark:
            from .trash_goal import TrashGoal

            self.trash_goal = TrashGoal(self)
        mj.mj_forward(m, d)
        if (
            not self.unsupported
            and not self.init_gaps
            and evaluate(self.goal, self.scope, self.test)
        ):
            self.init_gaps = [*self.init_gaps, "goal true on reset"]
        return self.observe()

    def test(self, op, a, b=None):
        if op in {"broken", "on_fire"}:
            return bddl_fixture.test(self, op, a)
        if (
            self.process is not None
            and op not in ("real", "future")
            and (a in self.process.inactive or b in self.process.inactive)
        ):
            return False
        if self.model.nflex and op in bddl_cloth.RELATIONS:
            i = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, a)
            j = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, b) if b else -1
            if i >= 0 or j >= 0:
                return bddl_cloth.relation(self, op, a, b, i, j)
        if op in bddl_layout.SPATIAL:
            return bddl_layout.test(self, op, a, b)
        if self.process is not None and op in self.process.predicates:
            return self.process.test(op, a, b)
        if op == "covered":
            return bool(self.residue.get((a, b)))
        if op == "open":
            return self.data.joint(a + "_lid").qpos[0] > 0.7
        if op == "toggled_on":
            return self.switches[a]
        A, B = self.data.body(a), self.data.body(b)
        h = self.specs[b]["size"] / 2
        rb = B.xmat.reshape(3, 3).T
        delta = rb @ (A.xpos - B.xpos)
        extent = np.abs(rb @ A.xmat.reshape(3, 3)) @ (self.specs[a]["size"] / 2)
        gap = abs(delta) - h - extent
        if op == "inside":
            if self.specs[a].get("cloth"):
                return bddl_layout.inside(self, a, B, h)
            return np.all(abs(delta) + extent <= h + 0.003)
        if op == "ontop":
            if self.specs[a].get("bridge") and not self.specs[b]["ground"]:
                return bddl_layout.rests_on(self, A, B, h)
            return (
                np.all(abs(delta[:2]) <= h[:2] + 0.003)
                and abs(delta[2] - h[2] - extent[2]) < 0.005
            )
        if op == "nextto":
            return np.linalg.norm(np.maximum(gap, 0)) <= 0.12
        if op == "under":
            bottom = h[2] - 0.048 if self.specs[b]["table"] else -h[2]
            return np.all(gap[:2] <= 0) and delta[2] + extent[2] < bottom + 0.003
        if op == "touching":
            if self.specs[b]["ground"]:
                return self.test("ontop", a, b)
            if self.specs[a]["ground"]:
                return self.test("ontop", b, a)
            return any(
                c.dist <= 0.001
                and min(c.geom) >= 0
                and set(self.model.geom_bodyid[c.geom]) == {A.id, B.id}
                for c in self.data.contact
            )
        raise ValueError(op)

    def outcome(self):
        bddl_layout.update(self)
        if self.patches:
            cleaning.wipe(self)
        for n in self.switches:
            q = self.data.joint(n + "_switch").qpos[0]
            if q > 0.0035 and n not in self.pressed:
                self.switches[n] = not self.switches[n]
                self.pressed.add(n)
            if q < 0.001:
                self.pressed.discard(n)
        bddl_fixture.update(self)
        if self.process is not None:
            self.process.update()
        scored = not self.unsupported and not self.init_gaps
        ok = evaluate(self.goal, self.scope, self.test) if scored else None
        extra = {}
        if self.benchmark:
            if not scored:
                raise ValueError("Cannot strictly score incomplete task")
            extra = self.trash_goal.update(self)
            extra["legacy_success"] = bool(ok)
            extra["judge"] = "cylinder-release-v1"
            ok = extra["released_inside"]
        info = {
            **extra,
            "generated_scene": True,
            "goal_source": "local_dishwasher" if self.repair_dishwasher else "problem0",
            "added_tools": [n for n in self.specs if n.endswith("_extra")],
            "process": self.process.summary() if self.process else None,
            "r1_fingers": self.fingers,
            "r1_appearance": self.appearance,
            "cloth": self.cloth,
            "seed": self.episode,
            "scored": scored,
            "residue_marks": sum(map(len, self.residue.values())),
            "success": ok,
            "unsupported_goal": self.unsupported,
            "unsupported_initial": self.init_gaps,
            "switches": dict(self.switches),
            "burning": sorted(self.burning),
        }
        return (
            self.observe(),
            float(bool(ok)),
            bool(ok),
            self.steps >= self.horizon,
            info,
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .behavior import link_source, prepare_robot

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    src = p.parse_args().source.resolve()
    if (
        not (src / "bddl3/bddl/activity_definitions").is_dir()
        or not (src / "datasets/omnigibson-robot-assets/models/r1pro").is_dir()
    ):
        raise FileNotFoundError(src)
    link_source(src)
    prepare_robot()
    print(len(names()), "public task definitions")
