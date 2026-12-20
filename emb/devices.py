"""Open contact geometry for X5 hardware tasks. Threads are not modeled."""

from xml.etree.ElementTree import SubElement as add

import numpy as np

from .dojo_assets import dimensions, folder, functional, rotation
from .x5 import vec


def hull(c, k, mass, path):
    if k == "factory_nut":
        # Six flats leave an open 20.3 mm socket, as measured on the mesh.
        for angle in np.arange(6) * np.pi / 3:
            c(
                "box",
                [0.0037, 0.008, 0.00955],
                [0.01385 * np.cos(angle), 0.01385 * np.sin(angle), 0.00095],
                mass / 6,
                euler=vec([0, 0, angle]),
            )
    elif k == "factory_bolt":
        c("cylinder", [0.018, 0.00625], [0, 0, 0.00625], 0)
        c("cylinder", [0.0098, 0.020], [0, 0, 0.0325], 0)
    elif k == "headset":
        w, d, h = dimensions(path) / 2
        z = functional(path, "active", "headband_bridge")[0][2]
        for s in [-1, 1]:
            c(
                "ellipsoid",
                [0.021, d * 0.88, h * 0.43],
                [s * (w - 0.021), 0, -0.52 * h],
                mass * 0.32,
            )
            c(
                "box",
                [0.005, 0.01, h * 0.45],
                [s * (w - 0.012), 0, h * 0.28],
                mass * 0.09,
            )
            a = np.arctan2(s * (w - 0.012 - 0.042), 0.23 * h)
            c(
                "box",
                [0.005, 0.01, 0.5 * np.hypot(w - 0.012 - 0.042, 0.23 * h)],
                [s * (w - 0.012 + 0.042) / 2, 0, z - 0.115 * h],
                mass * 0.05,
                euler=vec([0, -a, 0]),
            )
        c("box", [0.042, 0.011, 0.004], [0, 0, z], mass * 0.08)
    elif k == "headset_stand":
        c("box", [0.089, 0.052, 0.006], [0, 0, -0.1315], 0)
        c("box", [0.008, 0.008, 0.125], [0, -0.035, -0.005], 0)
        c("box", [0.025, 0.04, 0.004], [0, 0, 0.118], 0)
    elif k == "laptop_stand":
        c("box", [0.153, 0.061, 0.039], [0, 0, 0], 0)
    else:
        c("box", [0.0685, 0.0265, 0.004], [0, 0, -0.0204], 0)
        for s in (-1, 1):
            c("box", [0.0685, 0.004, 0.02], [0, s * 0.0225, 0.004], 0)


def laptop(world, o):
    b = add(
        world,
        "body",
        name="laptop",
        pos=vec(o["default_pos"]),
        quat=vec(o["default_ori"]),
    )
    add(b, "freejoint", name="laptop")
    m = o["physics"]["mass"]
    add(
        b,
        "geom",
        type="box",
        size=".0897 .0618 .005",
        pos="0 .0618 .005",
        mass=str(0.65 * m),
        rgba=".56 .58 .61 1",
    )
    lid = add(b, "body", name="display", pos="0 .12356 .013")
    add(
        lid,
        "joint",
        name="screen",
        axis="1 0 0",
        range="-1.919862 0",
        frictionloss=".028",
        damping=".006",
    )
    add(
        lid,
        "geom",
        type="box",
        size=".0897 .058 .003",
        pos="0 -.058 0",
        mass=str(0.35 * m),
        rgba=".22 .24 .28 1",
    )


def intersects(center, direction, half):
    # Intersect a finite segment with the rack's axis-aligned box in its own frame.
    lo, hi = -1.0, 1.0
    for x, v, r in zip(center, direction, half, strict=True):
        if abs(v) < 1e-10:
            if abs(x) > r:
                return False
        else:
            a, b = sorted(((-r - x) / v, (r - x) / v))
            lo, hi = max(a, lo), min(b, hi)
    return lo <= hi


def stored(e, pt, rot):
    if e.data.joint("screen").qpos[0] < np.deg2rad(-16.5) or rot("laptop")[
        2, 1
    ] < np.cos(np.deg2rad(10)):
        return False
    rack = "vertical_laptop_storage_rack"
    bottom = pt("laptop") + rot("laptop") @ [0, 0.001, -0.001]
    if not intersects(
        rot(rack).T @ (bottom - pt(rack)),
        rot(rack).T @ rot("laptop")[:, 0] * (0.4 * 0.1794),
        [0.0685, 0.0265, 0.0244],
    ):
        return False
    f = functional(folder("Rigid", e.targets["headset"]), "active", "headband_bridge")[
        0
    ]
    delta = (
        pt("headset")
        + rot("headset") @ f[:3]
        - pt("stand")
        - rot("stand") @ [0, 0.007, 0.122]
    )
    return np.linalg.norm(delta) < 0.05 and np.trace(
        rot("stand").T @ rot("headset") @ rotation(f[3:])
    ) > 1 + 2 * np.cos(np.deg2rad(30))
