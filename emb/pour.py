"""Open vessels with low-friction mass parcels. This is a granular surrogate."""

import json
from functools import lru_cache
from xml.etree.ElementTree import SubElement as add

import numpy as np

from .dojo_assets import dimensions, folder
from .x5 import vec

BOTTLES = ["red", "turquoise", "violet"]
BOWLS = ["black", "white", "brown"]
FILL_ML = [
    159.28732,
    49.556065,
]  # Integrated from pinned wuliangye fill mesh triangles.


def instruction(task, targets):
    if task.startswith("pour_liquid"):
        return "Pour the liquid from the bottle into the cup, then leave both upright."
    pairs = [
        BOTTLES[targets[f"bottle_{i}"]["category_idx"]]
        + " bottle into "
        + BOWLS[targets[f"bowl_{i}"]["category_idx"]]
        + " bowl"
        for i in range(3)
    ]
    return "Pour in order: " + ", then ".join(pairs) + ". Return home."


@lru_cache(maxsize=32)
def cavity(path):
    if path.parent.name == "wine_bowl":
        return 0.0, -0.015, 0.020, 0.048
    f = json.loads((path / "metadata.json").read_text())["passive"]["functional"][
        "fluid_cavity"
    ]["sections"]
    p = np.asarray(f[-1]["polygon"])
    return p[:, 0].mean(), f[0]["z"], f[-1]["z"], np.ptp(p[:, 1]) / 2


def vessel(b, o, props, mass):
    k = o["category"]
    path = folder("Rigid", o)
    idx = o["category_idx"]
    if k == "wine_bottle":
        props["rgba"] = [".88 .12 .1 1", ".05 .76 .74 1", ".5 .13 .75 1"][idx]
    if k == "wine_bowl":
        props["rgba"] = [".1 .1 .1 1", ".95 .95 .95 1", ".49 .23 .08 1"][idx]
    add(b, "geom", mass="0", contype="0", conaffinity="0", **props)

    def geom(typ, p, s, w, **kw):
        add(
            b,
            "geom",
            type=typ,
            pos=vec(p),
            size=vec(s),
            mass=str(mass * w),
            rgba="0 0 0 0",
            **kw,
        )

    def ring(cx, r, z0, z1, weight, slope=0):
        for a in np.arange(12) * np.pi / 6:
            u = np.array([np.cos(a), np.sin(a)])
            p = [*((r + 0.002) * u + [cx, 0]), (z0 + z1) / 2]
            # Local z tilts radially. Tangential segments leave the cavity open.
            angle = np.arctan2(slope, z1 - z0)
            geom(
                "box",
                p,
                [
                    0.002,
                    (r + abs(slope) / 2 + 0.003) * 0.27,
                    np.hypot(z1 - z0, slope) / 2,
                ],
                weight / 12,
                xyaxes=vec([*(u * np.cos(angle)), -np.sin(angle), -u[1], u[0], 0]),
            )

    if k in ("wine_bottle", "wuliangye"):
        geom("cylinder", [0, 0, -0.055], [0.037, 0.0047], 0.23)
        ring(0, 0.033, -0.051, 0.047, 0.47)
        ring(0, 0.023, 0.047, 0.078, 0.15, -0.020)
        ring(0, 0.013, 0.078, 0.158, 0.15)
        return
    x, z0, z1, r = cavity(path)
    half = dimensions(path) / 2
    bottom = 0.0013 if k == "goblet" else -half[2]
    geom("cylinder", [x, 0, (z0 + bottom) / 2], [r + 0.003, (z0 - bottom) / 2], 0.30)
    handle = k == "mug" and x < -0.006
    ring(x, r, z0, z1, 0.6 if handle else 0.7)
    if handle:
        edge = x + r + 0.002
        for s in [-1, 1]:
            geom(
                "box",
                [(edge + half[0]) / 2, 0, s * 0.019],
                [(half[0] - edge) / 2, 0.004, 0.003],
                0.025,
            )
        geom("box", [half[0] - 0.003, 0, 0], [0.003, 0.004, 0.019], 0.05)


def particles(world, layout, targets, reference, parcel_radius):
    for obj in layout["Fluid"]["wuliangye"]:
        name = obj["relative_plane"]
        p = np.array(targets[name]["default_pos"])
        small = int(name != "bottle")
        radius = [0.007, 0.005][small]
        height = [5, 4][small]
        count = height * 7
        total = FILL_ML[small] * 0.001 if reference else float(obj["physics"]["mass"])
        for i in range(count):
            layer, j = divmod(i, 7)
            angle = (j + 0.5 * layer) * np.pi / 3
            xy = np.array([np.cos(angle), np.sin(angle)]) * (2.05 * radius if j else 0)
            body = add(
                world,
                "body",
                name=f"parcel_{name}_{i}",
                pos=vec(p + [*xy, -0.049 + radius + 2.02 * layer * radius]),
            )
            for axis in np.eye(3):
                add(body, "joint", type="slide", axis=vec(axis))
            add(
                body,
                "geom",
                type="sphere",
                priority="3",
                mass=str(total / count),
                size=str(radius if small else parcel_radius),
                solref=".003 1",
                friction=".04 .001 .0001",
                rgba=".12 .6 .94 1",
            )


def init(e):
    e.pours = []
    for i in range(3 if e.task == "pour_by_language" else 1):
        suffix = f"_{i}" if e.task == "pour_by_language" else ""
        bottle = "bottle" + suffix
        target = "bowl" + suffix if suffix else "cup"
        ids = [
            b
            for b in range(e.model.nbody)
            if e.model.body(b).name.startswith("parcel_" + bottle + "_")
        ]
        x, z0, z1, r = cavity(folder("Rigid", e.targets[target]))
        e.pours.append(
            {
                "bottle": bottle,
                "target": target,
                "ids": ids,
                "x": x,
                "z0": z0,
                "z1": z1,
                "r": r,
                "crossed": np.zeros(len(ids), bool),
                "stable": 0,
                "previous": None,
                "ratio": 0.0,
            }
        )


def transferred(e, s):
    cup = e.data.body(s["target"])
    points = (e.data.xpos[s["ids"]] - cup.xpos) @ cup.xmat.reshape(3, 3)
    points[:, 0] -= s["x"]
    inside = np.linalg.norm(points[:, :2], axis=1) < s["r"]
    below = points[:, 2] < s["z1"]
    previous = s["previous"]
    s["previous"] = points
    if previous is None:
        return False
    s["crossed"] |= inside & below & (previous[:, 2] >= s["z1"])
    contained = inside & below & (points[:, 2] > s["z0"]) & s["crossed"]
    s["ratio"] = float(contained.mean())
    settled = np.linalg.norm(points - previous, axis=1) < 0.002
    threshold = 0.95 if e.task == "pour_by_language" else 0.97
    s["stable"] = s["stable"] + 1 if (settled & contained).mean() >= threshold else 0
    return s["stable"] >= 10


def success(e):
    passed = [transferred(e, s) for s in e.pours]
    if any(passed[e.stage + 1 :]):
        e.violation = True

    def upright(n, degree):
        return e.data.body(n).xmat[-1] > np.cos(np.deg2rad(degree))

    if (
        e.stage < len(passed)
        and passed[e.stage]
        and upright(e.pours[e.stage]["bottle"], 30)
    ):
        e.stage += 1
    return (
        not e.violation
        and all(passed)
        and e.stage == len(passed)
        and (
            e.home()
            if len(passed) > 1
            else upright("cup", 15) and upright("bottle", 30)
        )
    )
