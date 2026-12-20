"""Compile the pinned ARX X5 URDF and a RoboDojo layout into one MJCF."""

import xml.etree.ElementTree as ET
from xml.etree.ElementTree import SubElement as add

import numpy as np

from emb.adult import SIZED

from .assets import ROBOT

COLORS = {
    1: ("blue", ".08 .25 .95"),
    2: ("green", ".13 .75 .25"),
    3: ("red", ".92 .09 .08"),
    7: ("yellow", ".96 .78 .04"),
    8: ("orange", ".98 .34 .03"),
    9: ("cyan", ".05 .8 .9"),
}


def vec(v):
    return " ".join(map(str, v))


def arms(root, world):
    urdf = ET.parse(ROBOT / "X5A.urdf")
    asset = add(root, "asset")
    actuators = add(root, "actuator")
    contact = add(root, "contact")
    links = ["base_link"] + [f"link{i}" for i in range(1, 9)]
    for name in links:
        file = urdf.find(f"link[@name='{name}']/collision/geometry/mesh").get(
            "filename"
        )
        add(asset, "mesh", name=name, file=str(ROBOT / file))
    for side, x in [("left", -0.3), ("right", 0.3)]:
        base = add(
            world, "body", name=side + "_base", pos=f"{x} -.45 .765", quat="1 0 0 1"
        )
        add(contact, "exclude", body1=side + "_base", body2=side + "_link1")
        add(base, "geom", type="mesh", mesh="base_link", rgba=".15 .16 .18 1")
        bodies = {"base_link": base}
        for i, name in enumerate(links[1:], 1):
            j = urdf.find(f"joint[@name='joint{i}']")
            origin = j.find("origin")
            parent = bodies[j.find("parent").get("link")]
            body = bodies[name] = add(
                parent,
                "body",
                name=f"{side}_{name}",
                pos=origin.get("xyz"),
                euler=origin.get("rpy"),
                gravcomp="1",
            )
            inertial = urdf.find(f"link[@name='{name}']/inertial")
            inertia = inertial.find("inertia")
            add(
                body,
                "inertial",
                pos=inertial.find("origin").get("xyz"),
                mass=inertial.find("mass").get("value"),
                fullinertia=vec(
                    inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
                ),
            )
            joint = f"{side}_joint{i}"
            limits = vec(j.find("limit").get(k) for k in ("lower", "upper"))
            grip = i >= 7
            add(
                body,
                "joint",
                name=joint,
                type="slide" if grip else "hinge",
                axis=j.find("axis").get("xyz"),
                range=limits,
                armature=".001" if grip else ".01",
            )
            visual = add(
                body,
                "geom",
                type="mesh",
                mesh=name,
                rgba=".19 .22 .26 1" if i % 2 else ".30 .34 .38 1",
                friction="1.6 .01 .001" if grip else "1 .005 .0001",
            )
            if grip:
                visual.set("contype", "0")
                visual.set("conaffinity", "0")
                sign = 1 if i == 7 else -1
                add(
                    body,
                    "geom",
                    type="box",
                    pos=vec([0.051, -sign * 0.021, 0]),
                    size=".020 .0035 .009",
                    rgba="0 0 0 0",
                    friction="1.6 .01 .001",
                    solref=".01 1",
                    priority="1",
                    condim="4",
                )
                add(
                    body,
                    "geom",
                    type="box",
                    pos=vec([0.013, -sign * 0.007, 0]),
                    size=".018 .010 .018",
                    rgba="0 0 0 0",
                )
            add(
                actuators,
                "position",
                name=joint,
                joint=joint,
                kp="2300" if grip else "4400",
                kv="100" if grip else "40",
                ctrlrange=limits,
                forcerange="-100 100",
            )
            if i == 6:
                add(
                    body,
                    "camera",
                    name=f"cam_{side}_wrist",
                    pos=".085 0 .05",
                    xyaxes="0 -1 0 .45 0 .89",
                    fovy="95",
                )


def t_shape(body, color, mass=None):
    # Local dimensions measured in the official t/00000 collision mesh.
    for x, hx, hy in [(-0.03, 0.01, 0.03), (0.01, 0.03, 0.01)]:
        props = (
            {"mass": str(mass / 2)} if mass else {"contype": "0", "conaffinity": "0"}
        )
        add(
            body,
            "geom",
            type="box",
            size=vec([hx, hy, 0.0075 if mass else 0.0002]),
            pos=f"{x} 0 0",
            rgba=color + " 1",
            **props,
        )


def published_contacts(root, targets):
    """Map the upstream dynamic table/rigid average to explicit contact pairs."""
    world = root.find("worldbody")
    world.find(".//geom[@name='table']").set("friction", ".8 .005 .0001")
    contact = add(root, "contact")
    for body in world.findall("body"):
        label = body.get("name")
        if label not in targets:
            continue
        props = targets[label]["physics"]
        if props.get("friction_combine_mode", "average") != "average":
            raise ValueError("unsupported combine mode")
        mu = float(props.get("dynamic_friction", 0.5))
        mixed = (mu + 0.8) / 2
        for i, g in enumerate(body.findall("geom")):
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                continue
            name = g.get("name", f"contact_{label}_{i}")
            g.set("name", name)
            g.set("friction", f"{mu} .005 .0001")
            add(
                contact,
                "pair",
                geom1="table",
                geom2=name,
                condim="3",
                friction=f"{mixed} {mixed} .005 .0001 .0001",
            )


def scene(
    layout,
    *,
    published=False,
    reference=False,
    parcel_radius=0.006,
    peer_fingers="box",
    cloth="flex",
):
    root = ET.Element("mujoco", model="RoboDojo")
    add(root, "compiler", angle="radian", eulerseq="XYZ", balanceinertia="true")
    add(
        root,
        "option",
        timestep=".001",
        integrator="discrete" if "Garment" in layout else "implicitfast",
        cone="elliptic",
        impratio="5",
    )
    add(add(root, "visual"), "global", offwidth="640", offheight="640")
    world = add(root, "worldbody")
    add(world, "light", pos="0 -.2 2", dir="0 0 -1", diffuse=".75 .75 .75")
    add(
        world,
        "camera",
        name="agentview",
        pos="0 -1.15 1.8",
        xyaxes="1 0 0 0 .72 .69",
        fovy="52",
    )
    add(
        world,
        "camera",
        name="cam_head",
        pos="0 -.41 1.308",
        euler=".523599 0 0",
        fovy="90",
    )
    if "Table" in layout:
        table = layout["Table"]
        add(
            world,
            "geom",
            type="box",
            name="table",
            pos=vec(table["default_pos"]),
            size=vec(np.array(table["scale"]) / 2),
            rgba=".66 .57 .45 1",
            quat=vec(table["default_ori"]),
        )
    add(world, "geom", type="plane", size="3 3 .1", rgba=".34 .39 .43 1")
    arms(root, world)
    from .adult import ADULT, workspace

    if cloth in ADULT:
        workspace(world)
    labels = {o.get("label") for l in layout.get("Rigid", {}).values() for o in l}
    if labels.intersection({"aim0", "player_piece0", "mahjong0_0"}):
        from .peer import build

        build(root, world, peer_fingers=peer_fingers)
    if "Dynamic" in layout:
        from .belt import conveyor

        conveyor(root, world, layout)
    from .buttons import scene as add_buttons
    from .dojo_assets import asset_geometry

    add_buttons(world, layout)
    from .appliances import toaster

    for item in layout.get("Articulation", {}).get("toaster", []):
        toaster(world, item)
    for item in layout.get("Articulation", {}).get("egg_holder", []):
        egg_carton(world, item)
    for item in layout.get("Articulation", {}).get("laptop", []):
        from .devices import laptop

        laptop(world, item)
    targets = {}
    for group, items in layout.get("Rigid", {}).items():
        for obj in items:
            pos = obj["default_pos"]
            idx = obj["category_idx"]
            if obj.get("type") == "cluttered":
                # Proxy prop at the official xy location, constrained to fit the surface.
                h = max(0.004, min(0.045, pos[2] - 0.765))
                w = min(h, 0.018)
                add(
                    world,
                    "geom",
                    type="box",
                    pos=vec([*pos[:2], 0.765 + h]),
                    size=vec([w, w, h]),
                    rgba=list(COLORS.values())[idx % 6][1] + " 1",
                )
                continue
            label = obj["label"]
            targets[label] = obj
            body = add(
                world, "body", name=label, pos=vec(pos), quat=vec(obj["default_ori"])
            )
            add(body, "freejoint", name=label)
            mass = obj["physics"]["mass"]
            if group == "t":
                t_shape(body, ".85 .16 .07" if idx == 0 else ".12 .43 .9", mass)
            elif group == "block" and not obj.get("group"):
                asset_geometry(root, body, obj, mass)
            elif group in ("block", "cube"):
                half = (
                    obj["physics"]["size"][0] / 2
                    if group == "cube"
                    else (0.015, 0.0175, 0.02)[int(obj["group"][-1])]
                )
                color = (
                    COLORS.get(
                        {"red": 3, "green": 2, "blue": 1}.get(label, idx),
                        ("gray", ".65 .74 .83"),
                    )[1]
                    if group == "cube"
                    else COLORS[(1, 3, 7)[int(label[-1])]][1]
                )
                add(
                    body,
                    "geom",
                    type="box",
                    size=vec([half] * 3),
                    mass=str(mass),
                    rgba=color + " 1",
                )
            else:
                asset_geometry(root, body, obj, mass)
    for k in (
        "checkerboard",
        "factory_bolt",
        "headset_stand",
        "laptop_stand",
        "vertical_laptop_storage_rack",
        "bread_shelf",
        "drawer",
        "monitor",
        "mousemat",
        "frame",
        "egg_basket",
        "toolbox",
        "xylophone",
        "cup_holder",
        "basket",
        "stack_base",
        "vase",
        "key_slot",
        "test_tube_slot",
        "vertical_coin_stand",
        "piggy_bank",
    ):
        for o in layout["Geometry"].get(k, []):
            b = add(
                world,
                "body",
                name=o["label"],
                pos=vec(o["default_pos"]),
                quat=vec(o["default_ori"]),
            )
            asset_geometry(root, b, o)
    for pad in layout["Geometry"].get("cube_cushion", []):
        b = add(
            world,
            "body",
            name=pad["label"],
            pos=vec(pad["default_pos"]),
            quat=vec(pad["default_ori"]),
        )
        add(
            b,
            "geom",
            type="box",
            size=vec(
                np.array(pad["physics"].get("size", [0.05, 0.05, 0.0001]))
                * pad["scale"]
                / 2
            ),
            rgba=".15 .35 .63 1",
        )
    for bin_obj in layout["Geometry"].get("dustbin", []):
        b = add(
            world,
            "body",
            name=bin_obj["label"],
            pos=vec(bin_obj["default_pos"]),
            quat=vec(bin_obj["default_ori"]),
        )
        asset_geometry(root, b, bin_obj)
    for pad in layout["Geometry"].get("t_cushion", []):
        b = add(
            world,
            "body",
            name="target_t",
            pos=vec(pad["default_pos"]),
            quat=vec(pad["default_ori"]),
        )
        t_shape(b, ".42 .43 .44")
    if "Fluid" in layout:
        from .pour import particles

        particles(world, layout, targets, reference, parcel_radius)
    if "Garment" in layout:
        from .cloth import garment

        garment(world, layout, cloth)
        if cloth in (
            "flex",
            "cotton",
            "sewn",
            "sewn_contact",
            "sewn_guard",
            "sewn_recovery",
            "sewn_strain",
            "sewn_panel",
            *SIZED,
        ):
            root.find("option").set("timestep", ".0005")
    if published:
        published_contacts(root, targets)
    return ET.tostring(root, encoding="unicode"), targets


def egg_carton(world, item):
    """Four-compartment proxy with the source's free base and X hinge limits."""
    base = add(
        world,
        "body",
        name="egg_holder",
        pos=vec(item["default_pos"]),
        quat=vec(item["default_ori"]),
    )
    add(base, "freejoint", name="egg_holder")

    def wall(body, size, pos, mass):
        add(
            body,
            "geom",
            type="box",
            size=vec(size),
            pos=vec(pos),
            mass=str(mass),
            rgba=".56 .74 .65 1",
        )

    wall(base, [0.06, 0.06, 0.002], [0, 0, 0.002], 0.03)
    for axis in range(2):
        for s in (-1, 1):
            wall(
                base,
                [0.002, 0.06, 0.018] if axis == 0 else [0.06, 0.002, 0.018],
                [s * 0.058, 0, 0.022] if axis == 0 else [0, s * 0.058, 0.022],
                0.007,
            )
        wall(
            base,
            [0.002, 0.055, 0.009] if axis == 0 else [0.055, 0.002, 0.009],
            [0, 0, 0.013],
            0.006,
        )
    lid = add(base, "body", name="carton_lid", pos="0 .0601165 .046341")
    add(
        lid,
        "joint",
        name="lid",
        type="hinge",
        axis="1 0 0",
        range="-1.57079633 0",
        damping=".003",
        frictionloss=".001",
    )
    wall(lid, [0.06, 0.059, 0.002], [0, -0.059, 0.026], 0.03)
