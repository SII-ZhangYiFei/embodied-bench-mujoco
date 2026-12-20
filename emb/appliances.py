"""Reduced two-slot toaster and desk contact checks."""

from xml.etree.ElementTree import SubElement as add

import numpy as np

from .x5 import vec


def toaster(world, o):
    p = o["default_pos"]
    b = add(world, "body", name="toaster", pos=vec(p), quat=vec(o["default_ori"]))

    def panel(pos, sz):
        add(b, "geom", type="box", size=vec(sz), pos=vec(pos), rgba=".54 .60 .65 1")

    # Local slot floors (m) from the two toast_slot frames in the pinned release.
    level = {0: -0.051, 1: -0.02, 2: -0.058, 4: -0.033}[o["category_idx"]]
    panel([0, 0, (level - 0.08) / 2], [0.113, 0.062, (level + 0.08) / 2])
    mid = 0.5 * (0.063 + level)
    h = 0.5 * (0.063 - level)
    for sign in (-1, 1):
        panel([sign * 0.092, 0, mid], [0.021, 0.062, h])
        panel([0, sign * 0.055, mid], [0.071, 0.007, h])
    panel([0, 0, mid], [0.071, 0.002, h])
    lever = add(b, "body", name="lever", pos=".129 0 .035", gravcomp="1")
    add(
        lever,
        "joint",
        type="slide",
        name="lever",
        axis="0 0 -1",
        range="0 .0432",
        frictionloss=".35",
        damping=".15",
    )
    add(
        lever,
        "geom",
        type="box",
        size=".016 .022 .006",
        rgba=".19 .26 .28 1",
        mass=".015",
    )


def toasted(e):
    def local(n, b):
        base = e.data.body(b)
        return base.xmat.reshape(3, 3).T @ (e.data.body(n).xpos - base.xpos)

    if e.data.joint("lever").qpos[0] < 0.85 * 0.0432:
        return False
    slots = set()
    shelf = 0
    for i in range(4):
        n = f"bread_{i}"
        if np.max(np.abs(e.data.body(n).xmat.reshape(3, 3)[2, :2])) < np.cos(np.pi / 6):
            return False
        x, y, z = local(n, "toaster")
        if (
            abs(x) < 0.071
            and 0.002 < abs(y) < 0.048
            and 0.03 < z - e.slot_floor < 0.065
        ):
            slots.add(y > 0)
        x, y, z = local(n, "bread_shelf")
        shelf += int(abs(x) < 0.08 and abs(y) < 0.042 and 0.025 < z < 0.11)
    return len(slots) == 2 and shelf == 2 and e.home()


def desk(e):
    m, d = e.model, e.data

    def pos(n):
        return d.body(n).xpos

    def R(n):
        return d.body(n).xmat.reshape(3, 3)

    def local(n, b):
        return R(b).T @ (pos(n) - pos(b))

    required = {
        "mouse": "mousemat",
        "alarm": "drawer",
        "garage": "cube_cushion",
        "keyboard": "world",
    }
    supports = set()
    for c in d.contact:
        if c.efc_address < 0:
            continue
        a, b = [m.body(g).name for g in m.geom_bodyid[c.geom]]
        if a not in required:
            a, b = b, a
        if a in required:
            if required[a] == b:
                supports.add(a)
            if b.startswith(("left_", "right_")):
                return False
    if len(supports) != 4 or not e.home():
        return False
    if any(np.linalg.norm(pos(n) - e.previous[n]) > 0.002 for n in required):
        return False
    if (
        abs(local("mouse", "mousemat")[0]) > 0.12
        or abs(local("mouse", "mousemat")[1]) > 0.096
        or R("mouse")[0, 1] < 2**-0.5
    ):
        return False
    if R("keyboard")[1, 1] < 2**-0.5 or any(
        R(b)[2, 2] < np.cos(np.pi / 12) for b in ("keyboard", "alarm", "garage")
    ):
        return False
    from .dojo_assets import dimensions, folder

    half = dimensions(folder("Rigid", e.targets["keyboard"]))[:2] / 2
    for x in (0.0, 0.2):
        for y in (-0.03, 0.03):
            if np.any(
                abs(R("keyboard")[:2, :2].T @ (np.array([x, y]) - pos("keyboard")[:2]))
                > half
            ):
                return False
    lim = {5: 0.045, 6: 0.025, 7: 0.045, 8: 0.02, 11: 0.032}[
        e.targets["garage"]["category_idx"]
    ]
    delta = local("garage", "cube_cushion")
    a, b, z = local("alarm", "drawer")
    return (
        np.linalg.norm(delta[:2]) <= lim
        and 0.005 < delta[2] < 0.1
        and -0.0563 < a < 0.18726
        and -0.18695 < b < 0.16357
        and 0.225 < z < 0.3
    )
