"""Prescribed belt velocity with frictional transport, no scripted object motion."""

from xml.etree.ElementTree import SubElement as add

from .dojo_assets import dimensions, folder
from .x5 import vec

SPEED = 0.11  # m/s, provisional. Source layout does not specify surface velocity.


def drive(data):
    j = data.joint("belt")
    j.qpos[0] = 0
    j.qvel[0] = SPEED


def photo(layout):
    return folder("Geometry", layout["Geometry"]["photo"][0]) / "resource/img/photo.png"


def conveyor(root, world, layout):
    b = add(world, "body", name="conveyor", pos="-.10 .02 .714")
    add(b, "joint", name="belt", type="slide", axis="1 0 0")
    add(
        b,
        "geom",
        name="table",
        type="box",
        size="1.98 .27 .051",
        mass="100",
        rgba=".31 .37 .38 1",
    )
    if "photo" in layout["Geometry"]:
        o = layout["Geometry"]["photo"][0]
        asset = root.find("asset")
        add(asset, "texture", name="photo", type="2d", file=str(photo(layout)))
        add(
            asset,
            "material",
            name="card",
            texture="photo",
            specular="0",
            emission=".35",
        )
        add(
            world,
            "geom",
            type="box",
            pos=vec(o["default_pos"]),
            euler=".785398 0 0",
            size=".05 .056 .001",
            material="card",
            contype="0",
            conaffinity="0",
        )


def basket(b, m):
    def box(p, s, w):
        add(
            b,
            "geom",
            type="box",
            mass=str(w * m),
            pos=vec(p),
            size=vec(s),
            rgba="0 0 0 0",
        )

    box([0, 0, -0.105], [0.18, 0.12, 0.0043], 0.32)
    for i in [-1, 1]:
        box([i * 0.176, 0, -0.06], [0.004, 0.12, 0.041], 0.10)
        box([0, i * 0.116, -0.06], [0.172, 0.004, 0.041], 0.14)
        box([0, i * 0.116, 0.04], [0.01, 0.004, 0.06], 0.05)
    box([0, 0, 0.104], [0.009, 0.12, 0.005], 0.10)


def success(e):
    def height(n):
        return e.data.body(n).xpos[2] - e.initial[n][2]

    if e.task.startswith("match"):
        return height("target1") > 0.1 and all(
            height(n) < 0.05 for n in e.targets if n != "target1"
        )
    if min(height("basket"), height("target")) < 0.08:
        return False
    b = e.data.body("basket")
    r = b.xmat.reshape(3, 3).T
    t = e.data.body("target")
    pos = r @ (t.xpos - b.xpos)
    ext = (
        abs(r @ t.xmat.reshape(3, 3))
        @ dimensions(folder("Rigid", e.targets["target"]))
        / 2
    )
    return (
        max(abs(pos[:2]) + ext[:2] - [0.176, 0.116]) <= 0
        and -0.011 < pos[2] - ext[2] + 0.101 < 0.04
    )
